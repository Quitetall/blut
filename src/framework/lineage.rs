// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Lineage + cache observability (E3).
//!
//! The executor already records everything needed to answer "what ran,
//! what did it produce, and what was served from cache" — per-stage
//! `output.metadata.json` sidecars (kind, schema, content_hash,
//! producing stage) and the `status.jsonl` `StageEvent` stream
//! (Begin/End/Skipped with input/output hashes + elapsed). This module
//! surfaces it; the CLI (`blut lineage` / `blut cache stats` /
//! `blut artifact`) renders it. Read-only, no new on-disk state.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use crate::error::Result;
use crate::framework::artifact::{ArtifactContentId, ArtifactMetadata, ContentHash};
use crate::framework::status::StageEvent;
use crate::jobs;

/// One stage's lineage row, folded from its Begin/End/Skipped events.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LineageNode {
    pub node_idx: u32,
    pub stage: String,
    pub input_hash: Option<ContentHash>,
    /// Portable predecessor identities. Multi-input stages retain every edge.
    pub input_content_ids: Vec<ArtifactContentId>,
    pub output_content_id: Option<ArtifactContentId>,
    /// Preserved pre-A09 logical hash; never promoted into content identity.
    pub legacy_output_hash: Option<ContentHash>,
    /// `true` if the stage was served from cache (a `StageSkipped`).
    pub cached: bool,
    pub elapsed: Option<Duration>,
}

/// Replay a job's `status.jsonl` `StageEvent`s into a per-node lineage
/// (ordered by `node_idx`). Tolerant: non-`StageEvent` lines (a legacy
/// bare-spawn job's `StatusUpdate` stream) are skipped. `StagePruned` is
/// intentionally omitted: an unselected stage did not consume or produce an
/// artifact, so manufacturing a lineage row for it would be misleading. Its
/// control outcome remains visible through the graph and console status views.
pub fn job_lineage(job_id: &str) -> Result<Vec<LineageNode>> {
    let id = jobs::resolve_job_id(job_id)?;
    let mut by_idx: BTreeMap<u32, LineageNode> = BTreeMap::new();
    for line in jobs::read_status_lines(&id)? {
        let Ok(ev) = serde_json::from_str::<StageEvent>(&line) else {
            continue;
        };
        match ev {
            StageEvent::StageBegin {
                node_idx,
                stage_name,
                input_hash,
                input_content_ids,
            } => {
                let node = ensure_node(&mut by_idx, node_idx, &stage_name);
                node.input_hash = Some(input_hash);
                node.input_content_ids = input_content_ids;
            }
            StageEvent::StageEnd {
                node_idx,
                stage_name,
                content_id,
                legacy_output_hash,
                elapsed,
            } => {
                let n = ensure_node(&mut by_idx, node_idx, &stage_name);
                n.output_content_id = content_id;
                n.legacy_output_hash = legacy_output_hash;
                n.elapsed = Some(elapsed);
            }
            StageEvent::StageSkipped {
                node_idx,
                stage_name,
                invocation_key: _,
                content_id,
                tier: _,
            } => {
                let n = ensure_node(&mut by_idx, node_idx, &stage_name);
                n.cached = true;
                if let Some(content_id) = content_id {
                    n.output_content_id = Some(content_id);
                }
            }
            _ => {}
        }
    }
    Ok(by_idx.into_values().collect())
}

/// One job's TERMINAL failure — replayed from `status.jsonl`'s
/// `StageFailed` events, the same source [`job_lineage`] replays. A stage
/// that fails and still has retries left emits `StageRetrying`, not
/// `StageFailed` (executor.rs); only an exhausted-retries or non-retried
/// failure reaches this stream, and it halts the plan — so the LAST
/// `StageFailed` line in the file is the terminal one. `blut results --errors`
/// (ADR 0072 A4) is the sole consumer.
#[derive(Clone, Debug, serde::Serialize)]
pub struct JobFailure {
    pub node_idx: u32,
    pub stage: String,
    /// The `Display` form of the `StageError` (always present).
    pub error: String,
    /// Structured origin/course/recipe/ingredient breakdown, when the
    /// failing stage's error chain carried a `StageFailure`. `None` for a
    /// legacy status.jsonl predating ADR 0072, or a `StageError` variant
    /// that never wraps one — the raw `error` string is still shown.
    pub failure: Option<crate::framework::error_domain::FailureSummary>,
}

/// Result of scanning a job's `status.jsonl` for its terminal failure.
///
/// `failure.is_none() && parse_errors == 0` is the only case that means
/// "genuinely no failure" (succeeded, still running, or hasn't started).
/// `failure.is_none() && parse_errors > 0` means the scan hit one or more
/// lines it could not parse as a `StageEvent` — e.g. a torn/truncated
/// write from a disk-full condition or the orchestrator dying mid-flush.
/// Any of those unparseable lines COULD have been the terminal
/// `StageFailed` event; there is no way to tell from a line that failed
/// to parse. Callers must not report a clean "no failure" in that case.
#[derive(Clone, Debug, serde::Serialize)]
pub struct JobFailureLookup {
    pub failure: Option<JobFailure>,
    /// Count of `status.jsonl` lines that failed to parse as a
    /// `StageEvent` during the scan.
    pub parse_errors: u32,
}

/// `failure: None, parse_errors: 0` when the job has no `StageFailed`
/// event at all and every line parsed cleanly — it succeeded, is still
/// running, or hasn't started. `parse_errors > 0` means the record may be
/// incomplete (see [`JobFailureLookup`]); never silently treat that as
/// "no failure".
pub fn job_failure(job_id: &str) -> Result<JobFailureLookup> {
    let id = jobs::resolve_job_id(job_id)?;
    let mut last: Option<JobFailure> = None;
    let mut parse_errors: u32 = 0;
    for line in jobs::read_status_lines(&id)? {
        let ev = match serde_json::from_str::<StageEvent>(&line) {
            Ok(ev) => ev,
            Err(_) => {
                parse_errors += 1;
                continue;
            }
        };
        match ev {
            StageEvent::StageFailed {
                node_idx,
                stage_name,
                error,
                failure,
            } => {
                last = Some(JobFailure {
                    node_idx,
                    stage: stage_name,
                    error,
                    failure,
                });
            }
            // `plan resume` appends a new attempt to the same log. A failure
            // whose node later completes (re-run or cache hit) was recovered
            // from, so it is not the job's terminal failure.
            StageEvent::StageEnd { node_idx, .. } | StageEvent::StageSkipped { node_idx, .. }
                if last.as_ref().is_some_and(|f| f.node_idx == node_idx) =>
            {
                last = None;
            }
            _ => {}
        }
    }
    Ok(JobFailureLookup {
        failure: last,
        parse_errors,
    })
}

/// Nodes whose artifact this job served from cache without producing it: a
/// `stage_skipped` and no `stage_end` for the node anywhere in the job's log
/// (a node that ran in an earlier attempt of the same job and was a cache hit
/// on `plan resume` was still produced by this job).
pub(crate) fn reused_nodes(job_id: &str) -> Result<std::collections::BTreeSet<u32>> {
    let id = jobs::resolve_job_id(job_id)?;
    let mut skipped = std::collections::BTreeSet::new();
    let mut ended = std::collections::BTreeSet::new();
    for line in jobs::read_status_lines(&id)? {
        match serde_json::from_str::<StageEvent>(&line) {
            Ok(StageEvent::StageSkipped { node_idx, .. }) => {
                skipped.insert(node_idx);
            }
            Ok(StageEvent::StageEnd { node_idx, .. }) => {
                ended.insert(node_idx);
            }
            _ => {}
        }
    }
    Ok(skipped.difference(&ended).copied().collect())
}

/// Keys of a step update that say where it is and not how it went. They are
/// never metrics.
const COORDINATES: &[&str] = &["step", "epoch", "total"];

/// Where a step update belongs on the x axis: its `step`, else its `epoch`,
/// else the next number of `counter`, which counts the node's updates that have
/// neither.
pub(crate) fn step_coordinate(
    update: &serde_json::Map<String, serde_json::Value>,
    counter: &mut i64,
) -> i64 {
    ["step", "epoch"]
        .into_iter()
        .find_map(|key| update.get(key)?.as_i64())
        .unwrap_or_else(|| {
            *counter += 1;
            *counter
        })
}

/// Fold a job's `status.jsonl` `StageStep` events into metric rows for the
/// queryable metric store (E1) — the sibling of [`job_lineage`], NO new writer.
/// Each finite numeric leaf of a step's `update` payload (`val_r`, `train_loss`,
/// `lr`, `grad_norm`, …) becomes a [`crate::lineage_db::MetricRow`] at the step's coordinate
/// (`step`/`epoch`, else a per-node counter); the coordinate keys themselves,
/// and `total`, are not recorded as metrics. The LATEST value per (node,
/// metric) is also emitted at `step = -1` (the run's headline, what
/// `final_metric` reads).
///
/// Every row says whether it was drawn from a line marked restricted
/// (`MetricRow::restricted`, docs/EXPORT_BOUNDARY.md §9): a status line by its
/// own `data_class`, a track point by its record's mark, which a record
/// written before the engine kept it lacks, and so reads as restricted. A
/// final row carries the mark of the value it repeats. Local views read
/// every row; an export reads only unrestricted ones
/// (`LineageDb::open_final_metrics`).
pub fn fold_metrics(job_id: &str) -> Result<Vec<crate::lineage_db::MetricRow>> {
    let id = jobs::resolve_job_id(job_id)?;
    fold_metrics_at(&crate::paths::jobs_dir()?.join(id))
}

/// [`fold_metrics`] of the job directory `job_dir`, whose name is the job id.
/// It never creates the directory; one that is not there has no metrics.
///
/// A node with points in the job's track file (`track/metrics.jsonl`,
/// EX-track-store) is folded from there, and its `StageStep`s in
/// `status.jsonl` are not read; every other node is folded from
/// `status.jsonl` as before. See `fold_track_points` for the track file's
/// axis.
pub fn fold_metrics_at(job_dir: &std::path::Path) -> Result<Vec<crate::lineage_db::MetricRow>> {
    use crate::lineage_db::MetricRow;
    let id = job_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut rows: Vec<MetricRow> = Vec::new();
    let mut last: BTreeMap<(u32, String), (f64, bool)> = BTreeMap::new();
    let tracked = fold_track_points(job_dir, &id, &mut rows, &mut last);
    let mut counter: BTreeMap<u32, i64> = BTreeMap::new();
    for line in jobs::read_status_lines_at(job_dir)? {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        // The line, or the trainer update it forwards, says whether it
        // carries restricted data (§9).
        let restricted = blut_types::trust::line_marked_restricted(&value);
        let Ok(StageEvent::StageStep {
            node_idx, update, ..
        }) = serde_json::from_value::<StageEvent>(value)
        else {
            continue;
        };
        if tracked.contains(&node_idx) {
            continue;
        }
        let Some(obj) = update.as_object() else {
            continue;
        };
        // E2: gauge / sentinel events ride the SAME StageStep channel but
        // are NOT training metrics — route them out so their numeric
        // fields (gpu_util, …) don't pollute the metrics table. They are
        // folded separately by `fold_gauges`.
        if let Some(kind) = obj.get("kind").and_then(|k| k.as_str())
            && (kind == "gpu_gauge" || kind == "gpu_starved")
        {
            continue;
        }
        let step = step_coordinate(obj, counter.entry(node_idx).or_insert(0));
        for (k, v) in obj {
            if COORDINATES.contains(&k.as_str()) {
                continue;
            }
            if let Some(x) = v.as_f64()
                && x.is_finite()
            {
                rows.push(MetricRow {
                    job_id: id.clone(),
                    node_idx: node_idx as i64,
                    step,
                    metric: k.clone(),
                    value: x,
                    wall_unix: None,
                    restricted,
                });
                last.insert((node_idx, k.clone()), (x, restricted));
            }
        }
    }
    for ((node_idx, metric), (value, restricted)) in last {
        rows.push(MetricRow {
            job_id: id.clone(),
            node_idx: node_idx as i64,
            step: -1,
            metric,
            value,
            wall_unix: None,
            restricted,
        });
    }
    Ok(rows)
}

/// The metric name an epoch is kept under in the metric store.
pub const EPOCH_METRIC: &str = "epoch";

/// Fold the metric points of `job_dir`'s track file into `rows`, and the last
/// finite value of each (node, metric) into `last`. Returns the nodes that had
/// points.
///
/// The x axis is the point's `step`. A point without one (an epoch's
/// validation, or a value with no coordinate) goes at the node's latest step,
/// so epoch 3 never lands on step 3 of the step axis; before any step it goes
/// at its epoch, else at the next number of a per-node counter. A point's
/// `epoch` is kept under its own key, [`EPOCH_METRIC`]. `wall_unix` is the
/// point's `at_ms / 1000`. Values that are not finite are left out. Each row,
/// and each last value, carries the point's `restricted` mark.
fn fold_track_points(
    job_dir: &std::path::Path,
    id: &str,
    rows: &mut Vec<crate::lineage_db::MetricRow>,
    last: &mut BTreeMap<(u32, String), (f64, bool)>,
) -> std::collections::BTreeSet<u32> {
    use crate::lineage_db::MetricRow;
    use blut_types::track::TrackLine;
    let mut tracked = std::collections::BTreeSet::new();
    let mut latest_step: BTreeMap<u32, i64> = BTreeMap::new();
    let mut counter: BTreeMap<u32, i64> = BTreeMap::new();
    for record in crate::framework::track::read_records(job_dir) {
        let TrackLine::Metric(point) = record else {
            continue;
        };
        let node = point.node_idx;
        tracked.insert(node);
        let step = match point.step {
            Some(step) => {
                latest_step.insert(node, step);
                step
            }
            None => match (latest_step.get(&node), point.epoch) {
                (Some(step), _) => *step,
                (None, Some(epoch)) => epoch,
                (None, None) => {
                    let n = counter.entry(node).or_insert(0);
                    *n += 1;
                    *n
                }
            },
        };
        let wall_unix = i64::try_from(point.at_ms / 1000).ok();
        let restricted = point.restricted;
        let mut push = |metric: &str, value: f64| {
            rows.push(MetricRow {
                job_id: id.to_string(),
                node_idx: i64::from(node),
                step,
                metric: metric.to_string(),
                value,
                wall_unix,
                restricted,
            });
        };
        if let Some(epoch) = point.epoch {
            push(EPOCH_METRIC, epoch as f64);
        }
        for (metric, value) in point.values {
            if COORDINATES.contains(&metric.as_str()) {
                continue;
            }
            if let Some(x) = value.finite() {
                push(&metric, x);
                last.insert((node, metric), (x, restricted));
            }
        }
    }
    tracked
}

/// The parameters recorded in `job_dir`'s track file, as rows of the lineage
/// index's params table, in file order (a later row for the same node, key
/// and origin replaces an earlier one). A job-wide record has node `-1`.
pub fn fold_params_at(job_dir: &std::path::Path) -> Vec<crate::lineage_db::ParamRow> {
    use blut_types::track::{ParamOrigin, TrackLine};
    let id = job_dir
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut rows = Vec::new();
    for record in crate::framework::track::read_records(job_dir) {
        let TrackLine::Params(record) = record else {
            continue;
        };
        let origin = match record.origin {
            ParamOrigin::Engine => "engine",
            ParamOrigin::Trainer => "trainer",
            ParamOrigin::Sdk => "sdk",
            _ => "other",
        };
        let node_idx = record.node_idx.map_or(-1, i64::from);
        for (key, value) in record.params {
            rows.push(
                crate::lineage_db::ParamRow::new(&id, node_idx, key, value.to_string(), origin)
                    .with_stage(record.stage.clone()),
            );
        }
    }
    rows
}

/// The stage of each node of `job_dir`'s track file that printed a metric or
/// a parameter.
pub(crate) fn track_node_stages(job_dir: &std::path::Path) -> BTreeMap<u32, String> {
    use blut_types::track::TrackLine;
    let mut stages = BTreeMap::new();
    for record in crate::framework::track::read_records(job_dir) {
        match record {
            TrackLine::Metric(p) => {
                stages.insert(p.node_idx, p.stage);
            }
            TrackLine::Params(p) => {
                if let (Some(node), Some(stage)) = (p.node_idx, p.stage) {
                    stages.insert(node, stage);
                }
            }
            _ => {}
        }
    }
    stages
}

/// Fold a job's `gpu_gauge` StageStep samples (E2) out of `status.jsonl`
/// into [`GaugeRow`](crate::lineage_db::GaugeRow)s for the `gauges`
/// table. Sibling of [`fold_metrics`]: the live GPU sampler
/// (`gpu_sampler`) emits one `StageStep{kind:"gpu_gauge", wall_unix,
/// gpu_util, gpu_mem_mib, gpu_temp_c, gpu_power_w}` per sample; this
/// reconstructs them so `gpu_saturation` / `gpu_wasted` can be derived
/// from the queryable store (the lineage DB stays rebuildable from
/// status.jsonl, never a second source of truth).
///
/// `gpu_starved` sentinels are skipped here — they carry no time-series
/// gauge value (they are a Log-pane signal, surfaced from status.jsonl
/// directly). A sample missing `wall_unix` is dropped (the table keys on
/// it).
pub fn fold_gauges(job_id: &str) -> Result<Vec<crate::lineage_db::GaugeRow>> {
    use crate::lineage_db::GaugeRow;
    let id = jobs::resolve_job_id(job_id)?;
    let mut rows: Vec<GaugeRow> = Vec::new();
    for line in jobs::read_status_lines(&id)? {
        let Ok(StageEvent::StageStep {
            node_idx, update, ..
        }) = serde_json::from_str::<StageEvent>(&line)
        else {
            continue;
        };
        let Some(obj) = update.as_object() else {
            continue;
        };
        if obj.get("kind").and_then(|k| k.as_str()) != Some("gpu_gauge") {
            continue;
        }
        let Some(wall_unix) = obj.get("wall_unix").and_then(|v| v.as_i64()) else {
            continue;
        };
        let f = |k: &str| obj.get(k).and_then(|v| v.as_f64());
        rows.push(GaugeRow {
            job_id: id.clone(),
            node_idx: node_idx as i64,
            wall_unix,
            gpu_util: f("gpu_util"),
            gpu_mem_mib: f("gpu_mem_mib"),
            gpu_temp_c: f("gpu_temp_c"),
            gpu_power_w: f("gpu_power_w"),
            host_ram_mib: f("host_ram_mib"),
            host_disk_free_mib: f("host_disk_free_mib"),
        });
    }
    Ok(rows)
}

fn ensure_node<'a>(
    m: &'a mut BTreeMap<u32, LineageNode>,
    idx: u32,
    name: &str,
) -> &'a mut LineageNode {
    m.entry(idx).or_insert_with(|| LineageNode {
        node_idx: idx,
        stage: name.to_string(),
        input_hash: None,
        input_content_ids: Vec::new(),
        output_content_id: None,
        legacy_output_hash: None,
        cached: false,
        elapsed: None,
    })
}

/// Per-stage cache hit/miss tallies for a job (a `StageSkipped` is a
/// hit; a `StageEnd` is a miss-that-ran).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CacheStats {
    /// stage name → (hits, misses).
    pub per_stage: BTreeMap<String, (u64, u64)>,
}

impl CacheStats {
    pub fn totals(&self) -> (u64, u64) {
        self.per_stage
            .values()
            .fold((0, 0), |(h, m), (sh, sm)| (h + sh, m + sm))
    }
}

pub fn cache_stats(job_id: &str) -> Result<CacheStats> {
    let id = jobs::resolve_job_id(job_id)?;
    let mut stats = CacheStats::default();
    for line in jobs::read_status_lines(&id)? {
        let Ok(ev) = serde_json::from_str::<StageEvent>(&line) else {
            continue;
        };
        match ev {
            StageEvent::StageSkipped { stage_name, .. } => {
                stats.per_stage.entry(stage_name).or_default().0 += 1;
            }
            StageEvent::StageEnd { stage_name, .. } => {
                stats.per_stage.entry(stage_name).or_default().1 += 1;
            }
            _ => {}
        }
    }
    Ok(stats)
}

/// A materialized artifact located on disk via its sidecar.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ArtifactRecord {
    pub meta: ArtifactMetadata,
    pub sidecar_path: PathBuf,
    pub job_id: String,
}

/// The folder of a job directory that holds its stage directories.
const STAGES_DIR: &str = "stages";

/// The sidecar of a stage directory's output.
const STAGE_SIDECAR: &str = "output.metadata.json";

/// Scan one job's `stages/*/output.metadata.json` sidecars.
pub fn scan_artifacts(job_id: &str) -> Result<Vec<ArtifactRecord>> {
    let id = jobs::resolve_job_id(job_id)?;
    let stages = jobs::job_dir_path(&id)?.join(STAGES_DIR);
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&stages) {
        for e in rd.flatten() {
            let sidecar = e.path().join(STAGE_SIDECAR);
            if let Ok(meta) = ArtifactMetadata::read_from(&sidecar) {
                out.push(ArtifactRecord {
                    meta,
                    sidecar_path: sidecar,
                    job_id: id.clone(),
                });
            }
        }
    }
    // Stable order by stage dir name (idx-name).
    out.sort_by(|a, b| a.sidecar_path.cmp(&b.sidecar_path));
    Ok(out)
}

/// The fewest hex digits of a content hash that name it by prefix. The
/// launch judge reads a hex run this long or longer as a read of each hash
/// it begins (docs/EXPORT_BOUNDARY.md §3.3 item 3), so nothing shorter may
/// resolve.
pub const HASH_PREFIX_MIN: usize = 12;

/// Find artifacts whose content hash starts with `prefix` across ALL
/// jobs (single-box scale — a directory scan is cheap). A prefix shorter
/// than [`HASH_PREFIX_MIN`] hex digits, or not hex, is refused.
pub fn find_by_hash_prefix(prefix: &str) -> Result<Vec<ArtifactRecord>> {
    if prefix.len() < HASH_PREFIX_MIN || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(crate::error::TrainError::other(format!(
            "a content hash prefix is {HASH_PREFIX_MIN} hex digits or more"
        )));
    }
    // `to_hex()` is lowercase; normalize the query so an uppercase prefix
    // still matches.
    let prefix = prefix.to_lowercase();
    let jobs_root = crate::paths::jobs_dir()?;
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&jobs_root) {
        for e in rd.flatten() {
            let Some(job_id) = e.file_name().to_str().map(String::from) else {
                continue;
            };
            for rec in scan_artifacts(&job_id).unwrap_or_default() {
                if rec
                    .meta
                    .display_hash()
                    .is_some_and(|hash| hash.to_hex().starts_with(&prefix))
                {
                    out.push(rec);
                }
            }
        }
    }
    Ok(out)
}

/// Why [`sidecar_hashes_under`] could not list every hash.
#[derive(Debug)]
pub(crate) enum SidecarScanError {
    /// More than the bound of directory entries.
    Bound,
    /// A directory that exists could not be read.
    Io(PathBuf, std::io::Error),
}

impl std::fmt::Display for SidecarScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bound => f.write_str("the job directories hold too many stage directories"),
            Self::Io(path, error) => write!(f, "read {}: {error}", path.display()),
        }
    }
}

/// The hash (lowercase hex) of every artifact sidecar under the jobs root
/// `jobs_root` that [`find_by_hash_prefix`] could resolve: each
/// `<dir>/stages/*/output.metadata.json`, for every directory in it, a
/// running job's included (`blut artifact inspect` reads the sidecars, not
/// the lineage index). The launch judge asks it which hashes a hex run may
/// name (docs/EXPORT_BOUNDARY.md §3.3 item 3). It reads at most `bound`
/// directory entries, and fails past them, and on any directory or sidecar
/// that exists but cannot be read or parsed (one being written, or
/// unreadable now and readable when a stage resolves it), rather than
/// leave a hash out. Only what is absent is skipped.
pub(crate) fn sidecar_hashes_under(
    jobs_root: &std::path::Path,
    bound: usize,
) -> std::result::Result<Vec<String>, SidecarScanError> {
    fn absent(error: &std::io::Error) -> bool {
        matches!(
            error.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
        )
    }
    fn entries(
        dir: &std::path::Path,
        seen: &mut usize,
        bound: usize,
    ) -> std::result::Result<Vec<std::fs::DirEntry>, SidecarScanError> {
        let read = match std::fs::read_dir(dir) {
            Ok(read) => read,
            Err(error) if absent(&error) => return Ok(Vec::new()),
            Err(error) => return Err(SidecarScanError::Io(dir.to_path_buf(), error)),
        };
        let mut out = Vec::new();
        for entry in read {
            *seen += 1;
            if *seen > bound {
                return Err(SidecarScanError::Bound);
            }
            out.push(entry.map_err(|error| SidecarScanError::Io(dir.to_path_buf(), error))?);
        }
        Ok(out)
    }
    let mut seen = 0usize;
    let mut out = Vec::new();
    for job in entries(jobs_root, &mut seen, bound)? {
        for stage in entries(&job.path().join(STAGES_DIR), &mut seen, bound)? {
            let sidecar = stage.path().join(STAGE_SIDECAR);
            match ArtifactMetadata::read_from(&sidecar) {
                Ok(meta) => out.extend(meta.display_hash().map(ContentHash::to_hex)),
                Err(error) if absent(&error) => {}
                Err(error) => return Err(SidecarScanError::Io(sidecar, error)),
            }
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sidecar scan the launch judge asks (G9) lists the hash of every
    /// stage sidecar under every directory of the jobs root, and skips only
    /// what is absent: an entry that is no directory, a stage without a
    /// sidecar yet. It fails past its bound, and on a `stages` folder or a
    /// sidecar it cannot read or parse (a sidecar being written, or one
    /// unreadable now that a stage may read later), rather than leave a
    /// hash out.
    #[test]
    fn the_sidecar_scan_lists_every_stage_hash_and_fails_closed() {
        let td = tempfile::tempdir().unwrap();
        for (job, byte) in [("a", 1u8), ("b", 2)] {
            let stage = td.path().join(job).join("stages/0-s");
            std::fs::create_dir_all(&stage).unwrap();
            ArtifactMetadata::new("k", 1, ArtifactContentId::from_bytes([byte; 32]))
                .write_to(&stage.join(STAGE_SIDECAR))
                .unwrap();
        }
        std::fs::create_dir_all(td.path().join("b/stages/1-running")).unwrap();
        std::fs::write(td.path().join("b/stages/notes.txt"), b"x").unwrap();
        std::fs::write(td.path().join("a-file"), b"x").unwrap();
        assert_eq!(
            sidecar_hashes_under(td.path(), 100).unwrap(),
            vec!["01".repeat(32), "02".repeat(32)]
        );
        // Three entries in the root, one in `a/stages`, three in
        // `b/stages`: seven.
        assert!(sidecar_hashes_under(td.path(), 7).is_ok());
        assert!(matches!(
            sidecar_hashes_under(td.path(), 6),
            Err(SidecarScanError::Bound)
        ));
        assert!(
            sidecar_hashes_under(&td.path().join("missing"), 1)
                .unwrap()
                .is_empty()
        );

        // A sidecar cut short as it is written, and one that is no JSON.
        let writing = td.path().join("b/stages/1-running").join(STAGE_SIDECAR);
        let whole = serde_json::to_vec(&ArtifactMetadata::new(
            "k",
            1,
            ArtifactContentId::from_bytes([3; 32]),
        ))
        .unwrap();
        let bodies: [&[u8]; 3] = [&whole[..whole.len() / 2], b"", b"not json"];
        for body in bodies {
            std::fs::write(&writing, body).unwrap();
            match sidecar_hashes_under(td.path(), 100) {
                Err(SidecarScanError::Io(path, _)) => assert_eq!(path, writing),
                other => panic!("{:?}: {other:?}", String::from_utf8_lossy(body)),
            }
        }
        std::fs::write(&writing, &whole).unwrap();
        assert_eq!(sidecar_hashes_under(td.path(), 100).unwrap().len(), 3);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = |path: &std::path::Path, mode: u32| {
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
            };
            // Root reads them anyway; anyone else cannot.
            mode(&writing, 0o000);
            if std::fs::read(&writing).is_err() {
                assert!(matches!(
                    sidecar_hashes_under(td.path(), 100),
                    Err(SidecarScanError::Io(path, _)) if path == writing
                ));
            }
            mode(&writing, 0o644);
            let stages = td.path().join("b/stages");
            mode(&stages, 0o000);
            if std::fs::read_dir(&stages).is_err() {
                assert!(matches!(
                    sidecar_hashes_under(td.path(), 100),
                    Err(SidecarScanError::Io(..))
                ));
            }
            mode(&stages, 0o755);
        }
    }

    /// A sidecar is replaced whole, never rewritten in place (G9): a reader
    /// that opened the old one keeps reading all of it (a link to it still
    /// holds it), a reader after finds all of the new one, and no
    /// temporary file is left beside it.
    #[test]
    fn a_sidecar_is_written_whole() {
        let td = tempfile::tempdir().unwrap();
        let sidecar = td.path().join("stage").join(STAGE_SIDECAR);
        let old = ArtifactMetadata::new("k", 1, ArtifactContentId::from_bytes([4; 32]));
        old.write_to(&sidecar).unwrap();
        let held = td.path().join("held.json");
        std::fs::hard_link(&sidecar, &held).unwrap();
        let new = ArtifactMetadata::new("k", 1, ArtifactContentId::from_bytes([5; 32]));
        new.write_to(&sidecar).unwrap();
        assert_eq!(
            ArtifactMetadata::read_from(&sidecar)
                .unwrap()
                .display_hash(),
            new.display_hash()
        );
        assert_eq!(
            ArtifactMetadata::read_from(&held).unwrap().display_hash(),
            old.display_hash(),
            "the old sidecar was rewritten in place"
        );
        let names: Vec<_> = std::fs::read_dir(sidecar.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from(STAGE_SIDECAR)]);
    }

    #[test]
    fn cache_stats_tallies_hits_and_misses() {
        let mut s = CacheStats::default();
        s.per_stage.insert("a".into(), (2, 1));
        s.per_stage.insert("b".into(), (0, 3));
        assert_eq!(s.totals(), (2, 4));
    }

    #[test]
    fn legacy_status_hashes_do_not_become_content_lineage() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }

        let job = "20260812-000000-legacy-lineage";
        let jdir = td.path().join(job);
        std::fs::create_dir_all(&jdir).unwrap();
        let logical_input = "1".repeat(64);
        let invocation_key = "2".repeat(64);
        let lines = [
            format!(
                r#"{{"kind":"stage_begin","node_idx":1,"stage_name":"legacy","input_hash":"{logical_input}"}}"#
            ),
            format!(
                r#"{{"kind":"stage_skipped","node_idx":1,"stage_name":"legacy","cache_key":"{invocation_key}"}}"#
            ),
        ];
        std::fs::write(jdir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();

        let nodes = job_lineage(job).unwrap();
        assert_eq!(nodes.len(), 1);
        assert_eq!(
            nodes[0].input_hash.map(ContentHash::to_hex).as_deref(),
            Some(logical_input.as_str())
        );
        assert!(nodes[0].input_content_ids.is_empty());
        assert!(nodes[0].output_content_id.is_none());
        assert!(nodes[0].cached);

        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
    }

    /// E2 round-trip: a `status.jsonl` mixing a real training metric, two
    /// `gpu_gauge` samples, and a `gpu_starved` sentinel must fold so the
    /// gauges land in `fold_gauges` (sentinel skipped) and NONE of the
    /// gauge/sentinel fields leak into `fold_metrics` (the guard), while
    /// the genuine training metric still does.
    #[test]
    fn fold_gauges_routes_gpu_samples_and_metrics_guard_excludes_them() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }

        let job = "20260616-000000-e2gauge";
        let jdir = td.path().join(job);
        std::fs::create_dir_all(&jdir).unwrap();
        // Outer `"kind":"stage_step"` is the StageEvent tag; the INNER
        // `update.kind` ("gpu_gauge"/"gpu_starved") is the E2 routing key.
        let lines = [
            r#"{"kind":"stage_step","node_idx":1,"stage_name":"train","update":{"step":10,"val_r":0.42}}"#,
            r#"{"kind":"stage_step","node_idx":1,"stage_name":"train","update":{"kind":"gpu_gauge","wall_unix":1000,"gpu_util":95.0,"gpu_mem_mib":18000.0,"gpu_temp_c":70.0,"gpu_power_w":300.0}}"#,
            r#"{"kind":"stage_step","node_idx":1,"stage_name":"train","update":{"kind":"gpu_gauge","wall_unix":1002,"gpu_util":12.0,"gpu_mem_mib":17000.0,"gpu_temp_c":65.0,"gpu_power_w":120.0}}"#,
            r#"{"kind":"stage_step","node_idx":1,"stage_name":"train","update":{"kind":"gpu_starved","wall_unix":1010,"gpu_util":5.0,"samples_below":5,"floor_pct":25.0}}"#,
        ];
        std::fs::write(jdir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();

        let gauges = fold_gauges(job).unwrap();
        assert_eq!(
            gauges.len(),
            2,
            "two gpu_gauge samples (starved sentinel skipped)"
        );
        assert_eq!(gauges[0].wall_unix, 1000);
        assert_eq!(gauges[0].gpu_util, Some(95.0));
        assert_eq!(gauges[0].gpu_mem_mib, Some(18000.0));
        assert_eq!(gauges[1].gpu_util, Some(12.0));

        let metrics = fold_metrics(job).unwrap();
        assert!(
            metrics.iter().all(|m| m.metric != "gpu_util"
                && m.metric != "floor_pct"
                && m.metric != "samples_below"),
            "gauge/sentinel fields must NOT pollute the metrics table"
        );
        assert!(
            metrics.iter().any(|m| m.metric == "val_r"),
            "the real training metric still folds"
        );

        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
    }

    /// EMIT-S1: every metric row carries the mark of what it was drawn
    /// from: a status line's own `data_class`, or the update's it forwards;
    /// a track point's `restricted`, which a record without the field reads
    /// as set. A final row carries the mark of the value it repeats.
    #[test]
    fn each_metric_row_carries_its_lines_mark() {
        let td = tempfile::tempdir().unwrap();
        let job = td.path().join("20261225-000000-000000001");
        std::fs::create_dir_all(job.join("track")).unwrap();
        let status = [
            r#"{"kind":"stage_step","node_idx":1,"stage_name":"a","update":{"step":1,"open":0.5}}"#,
            r#"{"kind":"stage_step","node_idx":1,"stage_name":"a","update":{"step":2,"open":0.25,"data_class":"restricted"}}"#,
            r#"{"kind":"stage_step","node_idx":1,"stage_name":"a","data_class":"phi","update":{"step":3,"marked":1.0}}"#,
            r#"{"kind":"stage_step","node_idx":1,"stage_name":"a","update":{"step":4,"plain":2.0,"data_class":"internal"}}"#,
        ];
        std::fs::write(job.join("status.jsonl"), status.join("\n") + "\n").unwrap();
        let track = [
            r#"{"kind":"metric","v":1,"seq":0,"at_ms":1000,"node_idx":2,"stage":"b","step":1,"source":"metric","values":{"loss":1.0,"acc":0.5},"restricted":false}"#,
            r#"{"kind":"metric","v":1,"seq":1,"at_ms":2000,"node_idx":2,"stage":"b","step":2,"source":"metric","values":{"loss":0.5},"restricted":true}"#,
            r#"{"kind":"metric","v":1,"seq":2,"at_ms":3000,"node_idx":2,"stage":"b","step":3,"source":"metric","values":{"older":0.75}}"#,
        ];
        std::fs::write(job.join("track/metrics.jsonl"), track.join("\n") + "\n").unwrap();
        let rows = fold_metrics_at(&job).unwrap();
        let mark = |node: i64, step: i64, metric: &str| {
            rows.iter()
                .find(|r| r.node_idx == node && r.step == step && r.metric == metric)
                .unwrap_or_else(|| panic!("{node} {step} {metric}: {rows:?}"))
                .restricted
        };
        assert!(!mark(1, 1, "open"));
        assert!(mark(1, 2, "open"), "a mark on the update");
        assert!(mark(1, 3, "marked"), "a mark on the line");
        assert!(!mark(1, 4, "plain"));
        assert!(mark(1, -1, "open"), "the final value is the marked one");
        assert!(mark(1, -1, "marked"));
        assert!(!mark(1, -1, "plain"));
        assert!(!mark(2, 1, "loss"));
        assert!(mark(2, 2, "loss"));
        assert!(mark(2, 3, "older"), "a record without the field");
        assert!(mark(2, -1, "loss"));
        assert!(!mark(2, -1, "acc"));
        assert!(mark(2, -1, "older"));
    }

    /// The index tells a job that produced an artifact from one that served
    /// it from cache; a node produced in an earlier attempt of the same job
    /// and skipped on resume was still produced by this job.
    #[test]
    fn reused_nodes_are_skipped_and_never_ended_in_the_job() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }
        let job = "20261030-000000-000000001";
        let jdir = td.path().join(job);
        std::fs::create_dir_all(&jdir).unwrap();
        let lines = [
            // node 0: a cache hit; node 1: produced, then a cache hit on resume
            r#"{"kind":"stage_skipped","node_idx":0,"stage_name":"a","invocation_key":"HASH"}"#,
            r#"{"kind":"stage_end","node_idx":1,"stage_name":"b","content_id":"HASH","elapsed":{"secs":1,"nanos":0}}"#,
            r#"{"kind":"stage_skipped","node_idx":1,"stage_name":"b","invocation_key":"HASH"}"#,
            r#"{"kind":"stage_end","node_idx":2,"stage_name":"c","content_id":"HASH","elapsed":{"secs":1,"nanos":0}}"#,
        ]
        .map(|l| l.replace("HASH", "abababababababababababababababababababababababababababababababab"));
        std::fs::write(jdir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();
        let reused = reused_nodes(job);
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
        assert_eq!(reused.unwrap().into_iter().collect::<Vec<_>>(), [0]);
    }

    /// `blut results --errors` on a job that failed and was then resumed to
    /// completion reported the first attempt's failure as the terminal one,
    /// next to `outcome : done`.
    #[test]
    fn a_failure_recovered_by_a_resume_is_not_terminal() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }
        let write = |job: &str, lines: &[&str]| {
            let jdir = td.path().join(job);
            std::fs::create_dir_all(&jdir).unwrap();
            std::fs::write(jdir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();
        };
        let failed = r#"{"kind":"stage_failed","node_idx":1,"stage_name":"b","error":"boom"}"#;
        write(
            "20261023-000000-000000001",
            &[
                failed,
                r#"{"kind":"stage_begin","node_idx":1,"stage_name":"b","input_hash":"abababababababababababababababababababababababababababababababab"}"#,
                r#"{"kind":"stage_end","node_idx":1,"stage_name":"b","content_id":"abababababababababababababababababababababababababababababababab","elapsed":{"secs":1,"nanos":0}}"#,
            ],
        );
        write(
            "20261023-000000-000000002",
            &[
                failed,
                r#"{"kind":"stage_skipped","node_idx":1,"stage_name":"b","invocation_key":"abababababababababababababababababababababababababababababababab"}"#,
            ],
        );
        // A different node completing does not clear the failure.
        write(
            "20261023-000000-000000003",
            &[
                failed,
                r#"{"kind":"stage_skipped","node_idx":0,"stage_name":"a","invocation_key":"abababababababababababababababababababababababababababababababab"}"#,
            ],
        );
        let recovered = job_failure("20261023-000000-000000001").unwrap();
        let cached = job_failure("20261023-000000-000000002").unwrap();
        let still_failed = job_failure("20261023-000000-000000003").unwrap();
        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
        assert_eq!(recovered.parse_errors + cached.parse_errors, 0);
        assert!(recovered.failure.is_none());
        assert!(cached.failure.is_none());
        assert_eq!(still_failed.failure.map(|f| f.node_idx), Some(1));
    }

    /// `blut results --errors` (ADR 0072 A4) reads exactly this: a terminal
    /// `StageFailed` carrying a full `FailureSummary` must surface all 5
    /// breakdown fields (origin/course/recipe/stage/ingredient), and a
    /// preceding `StageRetrying` on the same node must NOT be mistaken
    /// for the terminal failure.
    #[test]
    fn job_failure_surfaces_full_structured_breakdown() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }

        let job = "20260702-000000-errshow";
        let jdir = td.path().join(job);
        std::fs::create_dir_all(&jdir).unwrap();
        let lines = [
            r#"{"kind":"stage_retrying","node_idx":2,"stage_name":"train_joint","attempt":1,"max_attempts":3,"error":"transient OOM","backoff_ms":500}"#,
            r#"{"kind":"stage_failed","node_idx":2,"stage_name":"train_joint","error":"stage failed: OOM killed at epoch 3","failure":{"code":"E_OOM","domain":"lamquant","stage":"train_joint","severity":"critical","origin":"external","course":"train","recipe":"train_joint","ingredient":"trainer","context":[["ram_gib","64"]],"message":"OOM killed at epoch 3"}}"#,
        ];
        std::fs::write(jdir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();

        let lookup = job_failure(job).unwrap();
        assert_eq!(lookup.parse_errors, 0, "every line here parses cleanly");
        let jf = lookup.failure.expect("a StageFailed event exists");
        assert_eq!(jf.node_idx, 2);
        assert_eq!(jf.stage, "train_joint");
        assert!(jf.error.contains("OOM killed"));
        let f = jf
            .failure
            .expect("a structured FailureSummary was attached");
        assert_eq!(
            f.origin,
            crate::framework::error_domain::FaultOrigin::External
        );
        assert_eq!(f.course.as_deref(), Some("train"));
        assert_eq!(f.recipe.as_deref(), Some("train_joint"));
        assert_eq!(f.stage.as_deref(), Some("train_joint"));
        assert_eq!(f.ingredient.as_deref(), Some("trainer"));
        assert_eq!(f.code, "E_OOM");
        assert_eq!(f.domain, "lamquant");
        assert_eq!(
            f.severity,
            crate::framework::error_domain::Severity::Critical
        );

        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
    }

    /// A job that succeeded (or hasn't run yet) has no `StageFailed`
    /// event at all and every line parses cleanly — `job_failure` must
    /// return `failure: None, parse_errors: 0`, never panic or synthesize
    /// a failure. `blut results --errors` reads this as "no failure recorded".
    #[test]
    fn job_failure_none_when_no_failed_event_recorded() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }

        let job = "20260702-000001-errshowok";
        let jdir = td.path().join(job);
        std::fs::create_dir_all(&jdir).unwrap();
        let zeros = "0".repeat(64);
        let ones = "1".repeat(64);
        let lines = [
            format!(
                r#"{{"kind":"stage_begin","node_idx":0,"stage_name":"prep","input_hash":"{zeros}"}}"#
            ),
            format!(
                r#"{{"kind":"stage_end","node_idx":0,"stage_name":"prep","output_hash":"{ones}","elapsed":{{"secs":1,"nanos":0}}}}"#
            ),
        ];
        std::fs::write(jdir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();

        let lookup = job_failure(job).unwrap();
        assert!(lookup.failure.is_none());
        assert_eq!(
            lookup.parse_errors, 0,
            "every line parses cleanly, so the clean 'no failure' reading is trustworthy"
        );

        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
    }

    /// The auditor's empirical repro (CONFIRMED finding, feat/error-domains
    /// hardening pass): a torn/truncated write (disk-full, or the
    /// orchestrator dying mid-flush) can corrupt exactly the terminal
    /// `StageFailed` line. Before this fix, `job_failure` silently
    /// `continue`d past the unparseable line and returned `None` —
    /// indistinguishable from a job that actually succeeded. It must now
    /// surface `parse_errors > 0` so `blut results --errors` can tell the
    /// operator the record may be incomplete instead of flatly asserting
    /// "no failure recorded".
    #[test]
    fn job_failure_surfaces_parse_errors_instead_of_false_clean_none() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let td = tempfile::tempdir().unwrap();
        let prev = std::env::var("LAMU_TRAIN_JOBS_DIR").ok();
        unsafe {
            std::env::set_var("LAMU_TRAIN_JOBS_DIR", td.path());
        }

        let job = "20260702-000002-tornwrite";
        let jdir = td.path().join(job);
        std::fs::create_dir_all(&jdir).unwrap();
        let zeros = "0".repeat(64);
        // A clean StageBegin, then a StageFailed line torn mid-write (the
        // process died / disk filled up after flushing only a prefix of
        // the JSON object) — invalid JSON, not a legitimate non-StageEvent
        // line.
        let lines = [
            format!(
                r#"{{"kind":"stage_begin","node_idx":3,"stage_name":"train_joint","input_hash":"{zeros}"}}"#
            ),
            r#"{"kind":"stage_failed","node_idx":3,"stage_name":"train_joint","error":"stage fail"#
                .to_string(),
        ];
        std::fs::write(jdir.join("status.jsonl"), lines.join("\n") + "\n").unwrap();

        let lookup = job_failure(job).unwrap();
        assert!(
            lookup.failure.is_none(),
            "the torn line can't be parsed as the terminal failure"
        );
        assert_eq!(
            lookup.parse_errors, 1,
            "the torn StageFailed line must be counted, not silently skipped"
        );

        unsafe {
            match prev {
                Some(v) => std::env::set_var("LAMU_TRAIN_JOBS_DIR", v),
                None => std::env::remove_var("LAMU_TRAIN_JOBS_DIR"),
            }
        }
    }
}
