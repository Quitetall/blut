// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Turns an eval job into a scorecard and records it.
//! Written by package EX-score.
//!
//! [`from_eval_job`] reads what one eval job measured (docs/SCORECARD.md):
//!
//! - the subject from the job's `trial.json`. An eval job scores one
//!   checkpoint (D4);
//! - the scorecard block of every `eval.report` output of the job, merged.
//!   A metric name two reports share is prefixed with `<evaluator>.`, the
//!   stage that wrote it; a name that is still taken is refused. The
//!   comparability maps are joined, and a key with two values is refused;
//! - `blut.eval_code`, the code identity of the eval job itself, added to the
//!   comparability map;
//! - the per-item scores, checked and copied into the
//!   [items store](crate::exp::items_store);
//! - without any block, the job's final metric values, each over one item
//!   and opaque.
//!
//! [`record`] appends it unless a measurement of the same checkpoint on the
//! same suite under the same comparability map is there already (D13): the
//! first one counts, so a judge with noise in it cannot be rerun into a better
//! score.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, anyhow, bail};
use blut_stats::ItemTable;
use blut_types::experiment::{
    Aggregate, BlockItems, BlockMetric, EVAL_CODE_KEY, ExpRecord, ITEMS_FORMAT, ItemLine,
    ItemScoresRef, MetricScore, ScoreProvenance, ScoreStatus, Scorecard, ScorecardBlock,
    ScorecardRecorded, TrialMarker, TrialRole,
};

use crate::artifacts::EvalReport;
use crate::exp::ids::{self, ScorecardKey};
use crate::exp::items_store;
use crate::exp::ledger::ExpLedger;
use crate::exp::marker::read_trial_marker;
use crate::framework::artifact::{Artifact, ArtifactMetadata, ContentHash};
use crate::framework::cache::CacheHandle;

/// The sidecar of a node's output in its stage directory.
const OUTPUT_SIDECAR: &str = "output.metadata.json";
/// Where a cache hit restores its output inside the stage directory.
const IMPORT_DIR: &str = ".artifact-import";
/// Files in a stage directory that are never a report.
const NOT_REPORTS: &[&str] = &["cache-proof.json", "blut-node.json"];

/// How far the value of a `mean` or `weighted_mean` metric may be from the
/// mean of its items, relative above 1: enough for sums in 32-bit floats.
pub const ITEM_TOLERANCE: f64 = 1e-6;

/// What [`record`] did.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordResult {
    /// The scorecard was appended.
    Recorded {
        /// Its id.
        id: String,
    },
    /// The same measurement was there already. Nothing was appended.
    Existing {
        /// Its id.
        id: String,
    },
    /// Another measurement of the same checkpoint, suite and comparability
    /// map was there already. It counts, and nothing was appended.
    Conflict {
        /// The id of the one that counts.
        existing_id: String,
    },
}

impl RecordResult {
    /// The scorecard that counts for this measurement: the one an eval job's
    /// `TrialEnded.scorecard_id` names, in every case.
    pub fn scorecard_id(&self) -> &str {
        match self {
            RecordResult::Recorded { id } | RecordResult::Existing { id } => id,
            RecordResult::Conflict { existing_id } => existing_id,
        }
    }
}

/// The scorecard of eval job `job_id`, in this host's jobs directory. Its
/// item files are checked and copied into the items store first.
pub fn from_eval_job(job_id: &str) -> anyhow::Result<Scorecard> {
    let plain =
        !job_id.is_empty() && job_id != "." && job_id != ".." && !job_id.contains(['/', '\\']);
    let job_dir = crate::paths::jobs_dir()?.join(job_id);
    if !plain || !job_dir.is_dir() {
        bail!("no job '{job_id}'");
    }
    let ledger = ExpLedger::at(crate::paths::exp_ledger_path()?);
    from_eval_job_at(&job_dir, &ledger, &crate::paths::exp_state_dir()?)
}

/// [`from_eval_job`] of the job at `job_dir`, whose suite is found in
/// `ledger`, keeping item files under `state_dir`.
pub fn from_eval_job_at(
    job_dir: &Path,
    ledger: &ExpLedger,
    state_dir: &Path,
) -> anyhow::Result<Scorecard> {
    let job_id = job_dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow!("{} is not a job directory", job_dir.display()))?;
    let marker = read_trial_marker(job_dir)?.ok_or_else(|| {
        anyhow!("job {job_id} has no trial.json: it belongs to no trial, so it scores nothing")
    })?;
    if !matches!(marker.role, TrialRole::Eval | TrialRole::ChampionEval) {
        bail!(
            "job {job_id} is a {} job of trial {}; only eval jobs are scored",
            role_name(marker.role),
            marker.trial_id
        );
    }
    let subject = marker.subject.clone().ok_or_else(|| {
        anyhow!("trial.json of eval job {job_id} names no subject, so what it scored is unknown")
    })?;
    let suite_hash = suite_of(ledger, &marker, job_id)?;
    let eval_code = eval_code(job_dir, job_id)?;

    let reports = reports(job_dir)?;
    // Whether the evaluation touched restricted data is the eval job's own
    // lines' word, whichever path the values come from (a block's reports,
    // or the final values its lines report): the scorecard is open only
    // when every status line and track record of the job is read, parses
    // and is positively unmarked ([`job_lines_open`], §9).
    let open = job_lines_open(job_dir);
    let ((metrics, mut comparability, hashes), restricted) = if reports.is_empty() {
        let (metrics, restricted) = final_metrics(job_dir, job_id)?;
        ((metrics, BTreeMap::new(), Vec::new()), restricted || !open)
    } else {
        (merge(&reports, &marker.tenant, state_dir)?, !open)
    };
    if let Some(theirs) = comparability.get(EVAL_CODE_KEY)
        && *theirs != eval_code
    {
        bail!(
            "comparability key {EVAL_CODE_KEY} is '{theirs}' in a report of job {job_id}, but the \
             job's code identity is {eval_code}"
        );
    }
    comparability.insert(EVAL_CODE_KEY.to_string(), eval_code);
    Ok(Scorecard::new(
        &marker.exp,
        &marker.tenant,
        subject,
        suite_hash,
        metrics,
        ScoreProvenance::new(job_id, hashes).with_restricted(restricted),
    )
    .with_comparability(comparability))
}

fn role_name(role: TrialRole) -> String {
    serde_json::to_value(role)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_else(|| format!("{role:?}"))
}

/// The suite the eval job scored on: that of its trial's newest
/// `TrialQueued` before the job started, else of the experiment's newest
/// declaration.
fn suite_of(ledger: &ExpLedger, marker: &TrialMarker, job_id: &str) -> anyhow::Result<String> {
    let read = ledger
        .read()
        .with_context(|| format!("read {}", ledger.path().display()))?;
    let mine = |r: &ExpRecord| r.tenant() == marker.tenant && r.experiment() == Some(&marker.exp);
    let started = read.records.iter().position(|r| {
        mine(r)
            && matches!(r, ExpRecord::TrialStarted(s)
                if s.job_id == job_id && s.trial_id == marker.trial_id)
    });
    let before = &read.records[..started.unwrap_or(read.records.len())];
    let queued = before.iter().rev().find_map(|r| match r {
        ExpRecord::TrialQueued(q) if mine(r) && q.trial_id == marker.trial_id => {
            Some(q.suite_hash.clone())
        }
        _ => None,
    });
    let declared = || {
        before.iter().rev().find_map(|r| match r {
            ExpRecord::ExperimentDeclared(d) if mine(r) && !d.suite_hash.is_empty() => {
                Some(d.suite_hash.clone())
            }
            _ => None,
        })
    };
    queued.flatten().or_else(declared).ok_or_else(|| {
        anyhow!(
            "experiment '{}' of tenant '{}' has no declared suite for trial {}",
            marker.exp,
            marker.tenant,
            marker.trial_id
        )
    })
}

/// The code identity of the eval job: the digest of the engine and every
/// cookbook that ran it, from its `provenance.json`.
fn eval_code(job_dir: &Path, job_id: &str) -> anyhow::Result<String> {
    let provenance = crate::jobs::read_provenance_at(job_dir)?.ok_or_else(|| {
        anyhow!("eval job {job_id} has no provenance.json, so the code that scored it is unknown")
    })?;
    let identity = provenance
        .code_identity
        .ok_or_else(|| anyhow!("provenance.json of eval job {job_id} has no code identity"))?;
    Ok(faster_hex::hex_string(&identity.digest()))
}

// ── the reports ─────────────────────────────────────────────────────

/// One `eval.report` output with a scorecard block.
struct Report {
    /// The stage that wrote it.
    evaluator: String,
    /// The folder `items.path` is relative to.
    dir: PathBuf,
    block: ScorecardBlock,
    /// SHA-256 of the report file.
    hash: String,
}

/// Every `eval.report` output of the job that holds a scorecard block, in
/// node order.
fn reports(job_dir: &Path) -> anyhow::Result<Vec<Report>> {
    let stages = job_dir.join("stages");
    let entries = match std::fs::read_dir(&stages) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", stages.display())),
    };
    let mut found: Vec<(u32, String, PathBuf, ArtifactMetadata)> = Vec::new();
    for entry in entries {
        let entry = entry.with_context(|| format!("read {}", stages.display()))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        // `.tmp-…` attempt directories are not outputs.
        let Some((idx, stage)) = name
            .split_once('-')
            .filter(|_| !name.starts_with('.'))
            .and_then(|(idx, stage)| Some((idx.parse::<u32>().ok()?, stage.to_string())))
        else {
            continue;
        };
        let sidecar = entry.path().join(OUTPUT_SIDECAR);
        let Ok(meta) = ArtifactMetadata::read_from(&sidecar) else {
            continue;
        };
        if meta.kind == EvalReport::KIND {
            found.push((idx, stage, entry.path(), meta));
        }
    }
    found.sort_by_key(|(idx, ..)| *idx);
    let mut out = Vec::new();
    for (idx, stage, stage_dir, meta) in found {
        let evaluator = meta.produced_by_stage.clone().unwrap_or(stage);
        let restored = meta
            .content_id()
            .map(|id| stage_dir.join(IMPORT_DIR).join(id.to_hex()))
            .filter(|dir| dir.is_dir());
        let dir = restored.unwrap_or(stage_dir);
        let mut blocks = Vec::new();
        for (file, bytes) in json_files(&dir)? {
            let Ok(metrics) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
                continue;
            };
            let report = EvalReport::new(&file, &evaluator, metrics, ContentHash::of_bytes(&bytes));
            let block = report
                .scorecard_block()
                .with_context(|| format!("{} (node {idx}, {evaluator})", file.display()))?;
            if let Some(block) = block {
                blocks.push((file, report.content_hash.to_hex(), block));
            }
        }
        match blocks.len() {
            0 => {}
            1 => {
                let (_, hash, block) = blocks.remove(0);
                out.push(Report {
                    evaluator,
                    dir,
                    block,
                    hash,
                });
            }
            n => bail!(
                "node {idx} ({evaluator}) left {n} reports with a scorecard block in {}; an \
                 eval.report output has one",
                dir.display()
            ),
        }
    }
    Ok(out)
}

/// The JSON files directly in `dir` that may be a report, by name.
fn json_files(dir: &Path) -> anyhow::Result<Vec<(PathBuf, Vec<u8>)>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let path = entry
            .with_context(|| format!("read {}", dir.display()))?
            .path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".json")
            || name.ends_with(".metadata.json")
            || NOT_REPORTS.contains(&name)
            || !path.is_file()
        {
            continue;
        }
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        out.push((path, bytes));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// The merged metrics, the joined comparability map and the report hashes.
type Merged = (
    BTreeMap<String, MetricScore>,
    BTreeMap<String, String>,
    Vec<String>,
);

fn merge(reports: &[Report], tenant: &str, state_dir: &Path) -> anyhow::Result<Merged> {
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    for report in reports {
        for name in report.block.metrics.keys() {
            *seen.entry(name.as_str()).or_default() += 1;
        }
    }
    let mut metrics: BTreeMap<String, MetricScore> = BTreeMap::new();
    let mut owner: BTreeMap<String, &str> = BTreeMap::new();
    let mut comparability: BTreeMap<String, String> = BTreeMap::new();
    let mut hashes = Vec::new();
    for report in reports {
        let mut names = BTreeMap::new();
        for (raw, metric) in &report.block.metrics {
            if metric.status == ScoreStatus::Measured
                && !metric.value.is_some_and(|v| v.is_finite())
            {
                bail!(
                    "metric '{raw}' of {} is measured but has no finite value",
                    report.evaluator
                );
            }
            let name = if seen[raw.as_str()] > 1 {
                format!("{}.{raw}", report.evaluator)
            } else {
                raw.clone()
            };
            if let Some(other) = owner.insert(name.clone(), report.evaluator.as_str()) {
                bail!(
                    "metric '{name}' is reported twice, by {other} and by {}; give the \
                     evaluators distinct names",
                    report.evaluator
                );
            }
            names.insert(raw.clone(), name);
        }
        let items = match &report.block.items {
            Some(items) => Some(check_items(report, items, &names, tenant, state_dir)?),
            None => None,
        };
        for (raw, metric) in &report.block.metrics {
            let refs = items
                .as_ref()
                .filter(|(_, columns)| columns.contains(raw))
                .filter(|_| {
                    metric.status == ScoreStatus::Measured
                        && matches!(metric.aggregate, Aggregate::Mean | Aggregate::WeightedMean)
                })
                .map(|(refs, _)| refs.clone());
            metrics.insert(names[raw].clone(), score(metric).with_items(refs));
        }
        for (key, value) in &report.block.comparability {
            match comparability.get(key) {
                Some(held) if held != value => bail!(
                    "comparability key '{key}' is '{held}' in one report and '{value}' in the \
                     report of {}",
                    report.evaluator
                ),
                _ => {
                    comparability.insert(key.clone(), value.clone());
                }
            }
        }
        hashes.push(report.hash.clone());
    }
    Ok((metrics, comparability, hashes))
}

/// The scorecard's metric for a block's. A value goes only with `measured`,
/// which [`merge`] has checked has one.
fn score(metric: &BlockMetric) -> MetricScore {
    let base = match (&metric.status, metric.value) {
        (ScoreStatus::Measured, Some(value)) => {
            MetricScore::measured(value, metric.n, metric.aggregate)
        }
        (status, _) => MetricScore::without_value(status.clone(), metric.n, metric.aggregate),
    };
    base.with_stderr(metric.stderr)
}

/// Check the items file of `report` and keep it. Returns its reference and
/// the metrics it has scores of, by their name in the report.
fn check_items(
    report: &Report,
    items: &BlockItems,
    names: &BTreeMap<String, String>,
    tenant: &str,
    state_dir: &Path,
) -> anyhow::Result<(ItemScoresRef, BTreeSet<String>)> {
    let who = &report.evaluator;
    if items.format != ITEMS_FORMAT {
        bail!(
            "the items file of {who} is '{}', not {ITEMS_FORMAT}",
            items.format
        );
    }
    let relative = Path::new(&items.path);
    if relative.as_os_str().is_empty()
        || !relative
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        bail!(
            "the items file of {who}, '{}', is not a path inside its report's folder",
            items.path
        );
    }
    let file = report.dir.join(relative);
    let bytes = match std::fs::read(&file) {
        Ok(bytes) => bytes,
        // A cache hit restores the files its artifact names, which may be
        // the report alone. An earlier scoring of the same output kept the
        // items, and the store checks their digest.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            items_store::read(state_dir, tenant, &items.sha256).with_context(|| {
                format!(
                    "{} is missing, and the items store does not hold it either",
                    file.display()
                )
            })?
        }
        Err(e) => return Err(e).with_context(|| format!("read {}", file.display())),
    };
    let sha = items_store::sha256_hex(&bytes);
    if sha != items.sha256 {
        bail!(
            "{} has SHA-256 {sha}, but the report of {who} says {}",
            file.display(),
            items.sha256
        );
    }
    let table = ItemTable::parse_jsonl(&bytes).map_err(|e| anyhow!("{}: {e}", file.display()))?;
    if table.len() as u64 != items.n_items {
        bail!(
            "{} has {} items, but the report of {who} says {}",
            file.display(),
            table.len(),
            items.n_items
        );
    }
    let ids: String = table.ids().iter().map(|id| format!("{id}\n")).collect();
    let ids_sha = items_store::sha256_hex(ids.as_bytes());
    if ids_sha != items.ids_sha256 {
        bail!(
            "the item ids of {} have SHA-256 {ids_sha}, but the report of {who} says {}",
            file.display(),
            items.ids_sha256
        );
    }
    let mut columns = BTreeSet::new();
    for (name, metric) in &report.block.metrics {
        let Some(column) = table.scores(name) else {
            continue;
        };
        columns.insert(name.clone());
        match metric.aggregate {
            Aggregate::Mean | Aggregate::WeightedMean => {
                if metric.status == ScoreStatus::Measured {
                    check_value(&table, column, name, metric)
                        .with_context(|| format!("metric '{name}' of {who}"))?;
                }
            }
            _ => bail!(
                "metric '{name}' of {who} is opaque, so it has no item scores, but {} holds \
                 some",
                file.display()
            ),
        }
    }
    // A metric that was renamed is renamed in its items too, so a table's
    // column always has the metric's name in the scorecard.
    let renamed: BTreeMap<&str, &str> = names
        .iter()
        .filter(|(raw, name)| raw != name && columns.contains(*raw))
        .map(|(raw, name)| (raw.as_str(), name.as_str()))
        .collect();
    let (bytes, sha) = if renamed.is_empty() {
        (bytes, sha)
    } else {
        let rewritten = rename_columns(&bytes, &renamed)?;
        let sha = items_store::sha256_hex(&rewritten);
        (rewritten, sha)
    };
    items_store::store(state_dir, tenant, &sha, &bytes)?;
    let refs = ItemScoresRef::new(sha, items.n_items, ids_sha)
        .with_cluster_field(items.cluster_field.clone());
    Ok((refs, columns))
}

/// Refuse a `mean` or `weighted_mean` whose value is not the mean of its
/// items.
fn check_value(
    table: &ItemTable,
    column: &[Option<f64>],
    name: &str,
    metric: &BlockMetric,
) -> anyhow::Result<()> {
    let value = metric
        .value
        .filter(|v| v.is_finite())
        .ok_or_else(|| anyhow!("it is measured but has no finite value"))?;
    let (mut sum, mut total) = (0.0f64, 0.0f64);
    for (i, score) in column.iter().enumerate() {
        let Some(score) = score else { continue };
        let weight = match metric.aggregate {
            Aggregate::WeightedMean => table.weights()[i].ok_or_else(|| {
                anyhow!(
                    "item {} has no weight, and {name} is a weighted mean",
                    table.ids()[i]
                )
            })?,
            _ => 1.0,
        };
        sum += weight * score;
        total += weight;
    }
    if total.is_nan() || total <= 0.0 {
        bail!("no item has a score of {name} to take the mean of");
    }
    let mean = sum / total;
    let off = (mean - value).abs();
    if off.is_nan() || off > ITEM_TOLERANCE * value.abs().max(1.0) {
        bail!(
            "its value is {value}, but the mean of its items is {mean}: a mean must be computed \
             from the items it reports"
        );
    }
    Ok(())
}

/// The items file `bytes` with the score columns of `renamed` renamed, one
/// canonical line per item.
fn rename_columns(bytes: &[u8], renamed: &BTreeMap<&str, &str>) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(bytes.len());
    for line in bytes.split(|&b| b == b'\n').filter(|line| !line.is_empty()) {
        let mut item: ItemLine = serde_json::from_slice(line)?;
        item.scores = std::mem::take(&mut item.scores)
            .into_iter()
            .map(|(name, score)| {
                let name = renamed.get(name.as_str()).map_or(name, |n| n.to_string());
                (name, score)
            })
            .collect();
        out.extend(CacheHandle::canonical_json_bytes(&serde_json::to_value(
            &item,
        )?));
        out.push(b'\n');
    }
    Ok(out)
}

/// Whether every record of the eval job at `job_dir` a scorecard may rest
/// on is positively open (an allowlist, docs/EXPORT_BOUNDARY.md §9): each
/// line of `status.jsonl` (and its rotated `.1`) is a JSON object that
/// parses as a stage event or a trainer status update, is not a `StepGap`
/// (lines not recorded, whose marks are not known), and is not marked
/// restricted, on the line or on the update it forwards; each line of the
/// track files is a metric point, parameters, summary or identity record
/// whose `restricted` is `false` (a record without it reads as marked), and
/// not a gap, a kind this build does not know or a line that does not
/// parse. A file that is there but cannot be read is not open. A job with
/// no lines is open.
fn job_lines_open(job_dir: &Path) -> bool {
    use crate::framework::status::StageEvent;
    use crate::framework::track::{METRICS_FILE, PARAMS_FILE, TRACK_DIR};
    use blut_types::track::TrackLine;
    let Ok(lines) = crate::jobs::read_status_lines_at(job_dir) else {
        return false;
    };
    for line in &lines {
        let Ok(value) = serde_json::from_str::<serde_json::Value>(line) else {
            return false;
        };
        if !value.is_object() || blut_types::trust::line_marked_restricted(&value) {
            return false;
        }
        let read = match serde_json::from_value::<StageEvent>(value.clone()) {
            Ok(StageEvent::StepGap { .. }) => false,
            Ok(_) => true,
            Err(_) => serde_json::from_value::<crate::protocol::StatusUpdate>(value).is_ok(),
        };
        if !read {
            return false;
        }
    }
    let track = job_dir.join(TRACK_DIR);
    for name in [METRICS_FILE, PARAMS_FILE] {
        let body = match std::fs::read(track.join(name)) {
            Ok(body) => body,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return false,
        };
        for line in body.split(|b| *b == b'\n') {
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let open = match serde_json::from_slice::<TrackLine>(line) {
                Ok(TrackLine::Metric(point)) => !point.restricted,
                Ok(TrackLine::Params(params)) => !params.restricted,
                Ok(TrackLine::Summary(summary)) => !summary.restricted,
                Ok(TrackLine::Identity(identity)) => !identity.restricted,
                _ => false,
            };
            if !open {
                return false;
            }
        }
    }
    true
}

/// The final value of each metric the job's nodes reported: for an eval job
/// without a scorecard block. Each is one opaque number. And whether any
/// point folded was drawn from a line or track record marked restricted, or
/// whose mark is not known (`MetricRow::restricted`, docs/EXPORT_BOUNDARY.md
/// §9): then the scorecard is marked, and no export shows it.
fn final_metrics(
    job_dir: &Path,
    job_id: &str,
) -> anyhow::Result<(BTreeMap<String, MetricScore>, bool)> {
    let rows = crate::framework::lineage::fold_metrics_at(job_dir)?;
    let restricted = rows.iter().any(|row| row.restricted);
    let mut finals: BTreeMap<String, (f64, i64)> = BTreeMap::new();
    for row in rows.into_iter().filter(|row| row.step == -1) {
        match finals.get(&row.metric) {
            Some((value, node)) if value.to_bits() != row.value.to_bits() => bail!(
                "eval job {job_id} has no scorecard block, and nodes {node} and {} report \
                 different final values of '{}'",
                row.node_idx,
                row.metric
            ),
            _ => {
                finals.insert(row.metric, (row.value, row.node_idx));
            }
        }
    }
    if finals.is_empty() {
        bail!("eval job {job_id} has no scorecard block and reported no metric");
    }
    let metrics = finals
        .into_iter()
        .map(|(name, (value, _))| (name, MetricScore::measured(value, 1, Aggregate::Opaque)))
        .collect();
    Ok((metrics, restricted))
}

// ── recording ───────────────────────────────────────────────────────

/// The first scorecard recorded under `key` in `records`, with its id.
pub fn find_by_key<'a>(
    records: &'a [ExpRecord],
    key: &ScorecardKey,
) -> Option<&'a ScorecardRecorded> {
    records.iter().find_map(|record| match record {
        ExpRecord::ScorecardRecorded(s)
            if s.tenant == key.tenant
                && s.experiment == key.experiment
                && ids::scorecard_key(&s.scorecard) == *key =>
        {
            Some(s)
        }
        _ => None,
    })
}

/// Append `card` to `ledger`, now, unless its key holds a scorecard already
/// (D13). See [`RecordResult`].
pub fn record(ledger: &ExpLedger, card: &Scorecard) -> anyhow::Result<RecordResult> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| {
            i64::try_from(since.as_secs()).unwrap_or(i64::MAX)
        });
    record_at(ledger, card, now)
}

/// [`record`] at `at_unix`.
pub fn record_at(
    ledger: &ExpLedger,
    card: &Scorecard,
    at_unix: i64,
) -> anyhow::Result<RecordResult> {
    if card.experiment.is_empty() || card.tenant.is_empty() {
        bail!("a scorecard names its experiment and tenant");
    }
    let id = ids::scorecard_id(card);
    let key = ids::scorecard_key(card);
    let result = ledger.update(|read| {
        Ok(match find_by_key(&read.records, &key) {
            Some(held) if held.scorecard_id == id => (Vec::new(), RecordResult::Existing { id }),
            Some(held) => (
                Vec::new(),
                RecordResult::Conflict {
                    existing_id: held.scorecard_id.clone(),
                },
            ),
            None => (
                vec![ScorecardRecorded::new(at_unix, &id, card.clone()).into()],
                RecordResult::Recorded { id },
            ),
        })
    })?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block_metric(value: f64, aggregate: Aggregate) -> BlockMetric {
        BlockMetric::measured(value, 3, aggregate)
    }

    fn table(lines: &str) -> ItemTable {
        ItemTable::parse_jsonl(lines.as_bytes()).unwrap()
    }

    #[test]
    fn a_mean_is_checked_against_its_items_with_a_float32_tolerance() {
        let t = table(
            "{\"id\":\"a\",\"scores\":{\"m\":0.1},\"weight\":1.0}\n\
             {\"id\":\"b\",\"scores\":{\"m\":0.2},\"weight\":3.0}\n\
             {\"id\":\"c\",\"scores\":{\"m\":null},\"weight\":2.0}\n",
        );
        let column = t.scores("m").unwrap();
        let mean = (0.1 + 0.2) / 2.0;
        check_value(&t, column, "m", &block_metric(mean, Aggregate::Mean)).unwrap();
        let as_f32 = f64::from(mean as f32);
        assert_ne!(as_f32, mean);
        check_value(&t, column, "m", &block_metric(as_f32, Aggregate::Mean)).unwrap();
        let err =
            check_value(&t, column, "m", &block_metric(mean + 2e-6, Aggregate::Mean)).unwrap_err();
        assert!(err.to_string().contains("mean of its items"), "{err}");

        let weighted = (0.1 + 0.2 * 3.0) / 4.0;
        check_value(
            &t,
            column,
            "m",
            &block_metric(weighted, Aggregate::WeightedMean),
        )
        .unwrap();
        assert!(
            check_value(
                &t,
                column,
                "m",
                &block_metric(mean, Aggregate::WeightedMean)
            )
            .is_err()
        );
    }

    #[test]
    fn renamed_columns_are_written_canonically() {
        let bytes = b"{\"cluster\":\"x\",\"id\":\"a\",\"scores\":{\"acc\":1.0,\"nll\":0.5},\"weight\":2.0}\n";
        let renamed = BTreeMap::from([("acc", "eval_a.acc")]);
        let out = rename_columns(bytes, &renamed).unwrap();
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "{\"cluster\":\"x\",\"id\":\"a\",\"scores\":{\"eval_a.acc\":1.0,\"nll\":0.5},\"weight\":2.0}\n"
        );
    }
}
