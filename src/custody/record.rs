// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A job's custody files (docs/EXPORT_BOUNDARY.md §5): the only writer of
//! `custody.json`, `custody-inputs.json`, the `tenant` marker and the
//! `custody` word ([`record_launch`]), the runtime inputs, the log, and
//! their readers.
//!
//! The record and the inputs are created once (`O_EXCL`), mode 0400, in a
//! job directory and a `custody-inputs.d` of mode 0700; a second write is
//! refused. The inputs are content-addressed: the record holds their
//! digest, and a reader refuses inputs whose bytes do not hash to it. An
//! environment value is never stored, only its digest and what the judge
//! found in it (§5.2). The log is append-only.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::{
    CUSTODY_INPUTS, CUSTODY_INPUTS_DIR, CUSTODY_INPUTS_SCHEMA_V2, CUSTODY_LOG, CUSTODY_RECORD,
    CUSTODY_SCHEMA_V2, CUSTODY_WORD_V2, CustodyReceipt, CustodyRecordV2, JUDGE_VERSION, Judgement,
    LaunchBase, LaunchInputs, LeafClass, LogEntry, Origin, RESOLVER_VERSION, Read, Verdict,
    VerdictWord,
};
use crate::error::{Result, TrainError};
use crate::lineage_db::LineageDb;
use crate::tenant::Tenant;

/// One launch, judged, as [`record_launch`] records it.
#[derive(Clone, Copy, Debug)]
pub struct Launch<'a> {
    pub job_id: &'a str,
    pub tenant: &'a Tenant,
    pub base: &'a LaunchBase,
    pub inputs: &'a LaunchInputs,
    pub judgement: &'a Judgement,
    /// The restriction epoch the judgement read: the dataset and model
    /// registries' summed (§5.5).
    pub restriction_epoch: u64,
    pub minted_unix: i64,
}

/// One value of a stored argument set, with its origin.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputEntry {
    pub origin: Origin,
    /// The value judged; `null` for an environment value, which is never
    /// stored.
    pub value: serde_json::Value,
    /// For an environment value (`Origin::Env`), the SHA-256 of its
    /// canonical JSON: what a node-start gate compares a value against.
    /// What the judge found in it is its leaves' classes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// The registered stage whose args the value is, when the engine knew
    /// it (`LaunchInputs::stages`): a rejudge reads the value as the
    /// launch did (§3.3, "Engine-owned fields").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
}

/// `custody-inputs.json`, or one runtime addition under
/// `custody-inputs.d/` (§5.2): the values judged, and each leaf's class by
/// `/<entry index><JSON pointer into its value>`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputsFile {
    pub schema: String,
    pub job_id: String,
    pub inputs: Vec<InputEntry>,
    pub leaves: BTreeMap<String, LeafClass>,
}

/// Which runtime addition a file under `custody-inputs.d/` is (§4.2, §4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum RuntimeInputs {
    Spawn,
    Delta,
    Resume,
}

impl RuntimeInputs {
    const ALL: [Self; 3] = [Self::Spawn, Self::Delta, Self::Resume];

    fn stem(self) -> &'static str {
        match self {
            Self::Spawn => "spawn",
            Self::Delta => "delta",
            Self::Resume => "resume",
        }
    }
}

/// Record a judged launch in its job directory `job_dir`, whose name must
/// be the job id, before anything of it runs (§4.1). In order:
///
/// 1. the job directory, mode 0700;
/// 2. `custody-inputs.json`, canonical JSON, created once, mode 0400;
/// 3. `custody.json`, holding the inputs' digest, created once, mode 0400;
/// 4. the `tenant` marker, atomically, so a sweep that finds the job in the
///    index finds its tenant too (G17);
/// 5. the record's rows in the lineage index `index` (§5.6), so the sweep
///    sees the job while it runs; a record that is not Open is left
///    pending there, and the validation in the index's folder is made
///    stale (§9: an Open job reading around the jobs root reads it);
/// 6. the `custody` word `v2`, atomically.
///
/// An environment value (`Origin::Env`) is stored as its digest, and a URL
/// it names as `sha256:<hex>` of the URL's text, in its leaf's class and
/// among the record's reads.
///
/// Any failure refuses the launch: a record already there, a directory that
/// is not the job's, a Restricted verdict without reasons, an index that
/// cannot be written.
pub fn record_launch(
    job_dir: &Path,
    launch: &Launch<'_>,
    index: &LineageDb,
) -> Result<CustodyReceipt> {
    if job_dir.file_name().and_then(|name| name.to_str()) != Some(launch.job_id) {
        return Err(TrainError::other(format!(
            "custody: {} is not the directory of job {}",
            job_dir.display(),
            launch.job_id
        )));
    }
    let judgement = launch.judgement;
    if matches!(&judgement.verdict, Verdict::Restricted(reasons) if reasons.is_empty()) {
        return Err(TrainError::other(
            "custody: a Restricted verdict must give its reasons",
        ));
    }
    private_dir(job_dir)?;
    let stored = stored_inputs(launch.inputs, &judgement.leaves, &judgement.reads)?;
    let inputs = InputsFile {
        schema: CUSTODY_INPUTS_SCHEMA_V2.to_string(),
        job_id: launch.job_id.to_string(),
        inputs: stored.entries,
        leaves: stored.leaves,
    };
    let inputs_bytes = canonical_bytes(&inputs)?;
    create_once(&job_dir.join(CUSTODY_INPUTS), &inputs_bytes)?;
    let record = CustodyRecordV2 {
        schema: CUSTODY_SCHEMA_V2.to_string(),
        judge: JUDGE_VERSION,
        resolver: RESOLVER_VERSION,
        job_id: launch.job_id.to_string(),
        tenant: launch.tenant.to_string(),
        minted_unix: launch.minted_unix,
        verdict: judgement.verdict.word(),
        reasons: judgement.verdict.reasons().to_vec(),
        base: launch.base.clone(),
        inputs_digest: sha256_hex(&inputs_bytes),
        grants: judgement.grants.clone(),
        reads: stored.reads,
        restriction_epoch: launch.restriction_epoch,
    };
    let record_bytes = canonical_bytes(&record)?;
    create_once(&job_dir.join(CUSTODY_RECORD), &record_bytes)?;
    let record_digest = sha256_hex(&record_bytes);
    // The tenant marker before the mirror (G17): once the record is in the
    // index a sweep may judge the job, and one that found no marker would
    // revoke it for its `tenant`, a reason no owner act loosens.
    replace(
        &job_dir.join(blut_types::trust::TENANT_MARKER),
        launch.tenant.to_string().as_bytes(),
    )?;
    index.mirror_custody(&record, &record_digest, record.verdict)?;
    // A job directory that is not Open is new under the jobs root: the
    // predicate withholds an Open job whose reads lie at or around the root
    // from now on (§6.2 item 5), and no store file changed to tell the
    // sidecars. The mirror left it pending for the next sweep; the
    // validation is made stale, so every sidecar holds until that sweep
    // has re-judged what reads around it (STATE-5). Before anything of the
    // job runs: a validation that cannot be made stale refuses the launch.
    if record.verdict != VerdictWord::Open
        && let Some(data) = index.data_dir()
    {
        super::sweep::mark_stale_in(&data)?;
    }
    replace(
        &job_dir.join(blut_types::trust::CUSTODY_MARKER),
        CUSTODY_WORD_V2.as_bytes(),
    )?;
    Ok(CustodyReceipt {
        job_id: launch.job_id.to_string(),
        record_digest,
        verdict: record.verdict,
    })
}

/// What [`stored_inputs`] keeps of a launch's inputs.
struct Stored {
    entries: Vec<InputEntry>,
    leaves: BTreeMap<String, LeafClass>,
    reads: Vec<Read>,
}

/// What the custody files keep of `inputs`, judged into `leaves` and
/// `reads` (§3.2, §5.2). An environment value is a secret as often as not
/// (an API token handed to a stage by `env_pass`), so none is stored:
///
/// - its entry holds `null` and the SHA-256 of the value's canonical JSON;
/// - its leaves keep their class (`token`, `text`, or the reads they name:
///   paths, records, runs, hashes and models are not secrets);
/// - a URL one of its leaves names, which may carry a credential, is kept
///   as `sha256:<hex>` of its text, there and among `reads`. It never
///   matches an open URL prefix again, so a rejudge keeps the stricter
///   verdict for it.
fn stored_inputs(
    inputs: &LaunchInputs,
    leaves: &BTreeMap<String, LeafClass>,
    reads: &[Read],
) -> Result<Stored> {
    let mut entries = Vec::with_capacity(inputs.values.len());
    let mut env_entries = Vec::new();
    for (index, (origin, value)) in inputs.values.iter().enumerate() {
        let env = match origin {
            Origin::Env { .. } => true,
            Origin::RecipeArgs
            | Origin::Node { .. }
            | Origin::Template { .. }
            | Origin::Marker { .. }
            | Origin::PlanSpec
            | Origin::HpoTrial { .. }
            | Origin::HpoChoice { .. }
            | Origin::HpoSpace
            | Origin::Overlay { .. }
            | Origin::LaunchOptions
            | Origin::Cluster
            | Origin::Config { .. }
            | Origin::Spawn { .. }
            | Origin::Delta { .. }
            | Origin::Resume { .. } => false,
        };
        entries.push(if env {
            env_entries.push(format!("/{index}"));
            InputEntry {
                origin: origin.clone(),
                value: serde_json::Value::Null,
                digest: Some(env_digest(value)?),
                stage: None,
            }
        } else {
            InputEntry {
                origin: origin.clone(),
                value: value.clone(),
                digest: None,
                stage: inputs.stage(index).map(str::to_string),
            }
        });
    }
    let of_env = |key: &str| {
        env_entries.iter().any(|entry| {
            key.strip_prefix(entry.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        })
    };
    let mut env_urls = std::collections::BTreeSet::new();
    let hidden = |url: &str| format!("sha256:{}", sha256_hex(url.as_bytes()));
    let leaves = leaves
        .iter()
        .map(|(key, class)| {
            let class = match class {
                LeafClass::Reads { reads } if of_env(key) => LeafClass::Reads {
                    reads: reads
                        .iter()
                        .map(|read| match read {
                            Read::Url { value } => {
                                env_urls.insert(value.clone());
                                Read::Url {
                                    value: hidden(value),
                                }
                            }
                            other => other.clone(),
                        })
                        .collect(),
                },
                other => other.clone(),
            };
            (key.clone(), class)
        })
        .collect();
    let reads = reads
        .iter()
        .map(|read| match read {
            Read::Url { value } if env_urls.contains(value) => Read::Url {
                value: hidden(value),
            },
            other => other.clone(),
        })
        .collect();
    Ok(Stored {
        entries,
        leaves,
        reads,
    })
}

/// The v2 record of the job in `job_dir`: `None` when it has none (a
/// legacy job). An error when it cannot be trusted: unreadable, an unknown
/// schema or field, another job's, or inputs that do not hash to its
/// `inputs_digest`.
pub fn read_record(job_dir: &Path) -> Result<Option<CustodyRecordV2>> {
    let path = job_dir.join(CUSTODY_RECORD);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(io(&path, source)),
    };
    let record = CustodyRecordV2::parse(&text)
        .map_err(|error| TrainError::other(format!("custody: {}: {error}", path.display())))?;
    if job_dir.file_name().and_then(|name| name.to_str()) != Some(record.job_id.as_str()) {
        return Err(TrainError::other(format!(
            "custody: {} records another job",
            path.display()
        )));
    }
    read_inputs(job_dir, &record)?;
    Ok(Some(record))
}

/// The inputs `record` was judged on, refused unless their bytes hash to
/// its `inputs_digest` and they are its job's.
pub fn read_inputs(job_dir: &Path, record: &CustodyRecordV2) -> Result<InputsFile> {
    let path = job_dir.join(CUSTODY_INPUTS);
    let bytes = std::fs::read(&path).map_err(|source| io(&path, source))?;
    if sha256_hex(&bytes) != record.inputs_digest {
        return Err(TrainError::other(format!(
            "custody: {} does not match its record's digest",
            path.display()
        )));
    }
    let inputs = parse_inputs(&path, &bytes)?;
    if inputs.job_id != record.job_id {
        return Err(TrainError::other(format!(
            "custody: {} holds another job's inputs",
            path.display()
        )));
    }
    Ok(inputs)
}

/// Record a runtime addition to the inputs (`custody-inputs.d/<kind>-N.json`,
/// N from 1, the first free): created once, mode 0444. Returns N.
pub fn write_runtime_inputs(
    job_dir: &Path,
    kind: RuntimeInputs,
    inputs: &LaunchInputs,
    leaves: &BTreeMap<String, LeafClass>,
) -> Result<u32> {
    let job_id = job_dir
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| TrainError::other(format!("custody: {} names no job", job_dir.display())))?;
    let stored = stored_inputs(inputs, leaves, &[])?;
    let file = InputsFile {
        schema: CUSTODY_INPUTS_SCHEMA_V2.to_string(),
        job_id: job_id.to_string(),
        inputs: stored.entries,
        leaves: stored.leaves,
    };
    let bytes = canonical_bytes(&file)?;
    let dir = job_dir.join(CUSTODY_INPUTS_DIR);
    private_dir(&dir)?;
    for seq in 1..=u32::MAX {
        let path = dir.join(format!("{}-{seq}.json", kind.stem()));
        match create_once(&path, &bytes) {
            Ok(()) => return Ok(seq),
            Err(TrainError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(TrainError::other("custody: no free runtime inputs number"))
}

/// Every runtime addition of the job in `job_dir`, by kind and N. A file
/// under `custody-inputs.d/` that is not one, or another job's, is an
/// error.
pub fn read_runtime_inputs(job_dir: &Path) -> Result<Vec<(RuntimeInputs, u32, InputsFile)>> {
    let dir = job_dir.join(CUSTODY_INPUTS_DIR);
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => return Err(io(&dir, source)),
    };
    let job_id = job_dir.file_name().and_then(|name| name.to_str());
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|source| io(&dir, source))?;
        let path = entry.path();
        let name = entry.file_name();
        let parsed = name.to_str().and_then(|name| {
            let stem = name.strip_suffix(".json")?;
            let (kind, seq) = stem.rsplit_once('-')?;
            let kind = RuntimeInputs::ALL.into_iter().find(|k| k.stem() == kind)?;
            let seq: u32 = seq
                .parse()
                .ok()
                .filter(|n| *n > 0 && !seq.starts_with('0'))?;
            Some((kind, seq))
        });
        let Some((kind, seq)) = parsed else {
            return Err(TrainError::other(format!(
                "custody: {} is not a runtime inputs file",
                path.display()
            )));
        };
        let bytes = std::fs::read(&path).map_err(|source| io(&path, source))?;
        let file = parse_inputs(&path, &bytes)?;
        if Some(file.job_id.as_str()) != job_id {
            return Err(TrainError::other(format!(
                "custody: {} holds another job's inputs",
                path.display()
            )));
        }
        found.push((kind, seq, file));
    }
    found.sort_by_key(|(kind, seq, _)| (*kind, *seq));
    Ok(found)
}

/// Append `entry` to the job's custody log, one line, with `O_APPEND`.
pub fn append_log(job_dir: &Path, entry: &LogEntry) -> Result<()> {
    let path = job_dir.join(CUSTODY_LOG);
    let mut line = serde_json::to_vec(entry)?;
    line.push(b'\n');
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(&path)
        .map_err(|source| io(&path, source))?;
    file.write_all(&line)
        .and_then(|()| file.sync_data())
        .map_err(|source| io(&path, source))
}

/// The job's custody log; empty when it has none. Any line that does not
/// parse is an error (the reader fails closed).
pub fn read_log(job_dir: &Path) -> Result<Vec<LogEntry>> {
    let path = job_dir.join(CUSTODY_LOG);
    match std::fs::read_to_string(&path) {
        Ok(text) => blut_types::trust::parse_log(&text)
            .map_err(|error| TrainError::other(format!("custody: {}: {error}", path.display()))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(source) => Err(io(&path, source)),
    }
}

/// The job's effective custody (§5.3) from its record and its log.
pub fn effective_in(job_dir: &Path) -> Result<blut_types::trust::VerdictWord> {
    let record = read_record(job_dir)?;
    let log = read_log(job_dir)?;
    Ok(super::effective(record.as_ref(), &log))
}

/// Whether the status lines the job in `job_dir` writes now are
/// restricted data (G16, docs/EXPORT_BOUNDARY.md §5.4): unless its record
/// and log say it is Open ([`effective_in`]), they are. A record or log
/// that cannot be read, and a directory with no record, say it is not.
pub(crate) fn lines_restricted(job_dir: &Path) -> bool {
    !matches!(effective_in(job_dir), Ok(super::VerdictWord::Open))
}

/// How a prune meets a job directory (G13): whole, or part-removed by an
/// earlier run, whose marker says whether that run mirrored the custody
/// before it began removing and nothing ran in the directory since
/// (`job_retention` checks the `state` file against the marker).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PruneStart {
    Whole,
    Resumed { mirrored: bool },
}

/// Before the job directory `dir` is pruned (G13): leave `boundary`'s index
/// mirroring the custody the directory holds, for once the directory is
/// gone the mirror is the only custody authority left (§5.6, §6.2).
///
/// A whole directory is mirrored ([`mirror_before_prune`]). A part-removed
/// one is never mirrored again: what is left of its custody files may say
/// less than the whole did, and mirroring it would shrink the mirror. The
/// mirror a run wrote before it began removing stands, unless what is left
/// of the record and the log says the job is not Open
/// ([`left_says_restricted`]); a removal no run mirrored first (an older
/// binary's), or one the job ran again since, leaves the mirror restricted.
///
/// Before the mirror stops holding the job Open, the validation is made
/// stale ([`super::sweep::mark_stale`]): the signal that what rests on the
/// job needs a sweep is on disk before the mirror changes, so a prune that
/// stops between the two leaves every sidecar holding. True when the mirror
/// held the job Open and holds it restricted now. An error when the index
/// cannot be written or the predicate cannot judge: the directory must
/// then be kept.
pub(crate) fn custody_before_prune(
    stores: &crate::export::Stores,
    boundary: &crate::export::ExportBoundary<'_>,
    dir: &Path,
    start: PruneStart,
) -> Result<bool> {
    let Some(job) = dir.file_name().and_then(|name| name.to_str()) else {
        return Err(TrainError::other(format!(
            "custody: {} is not a job directory",
            dir.display()
        )));
    };
    match start {
        PruneStart::Whole => mirror_before_prune(stores, boundary, dir, job),
        PruneStart::Resumed { mirrored: true } if !left_says_restricted(dir) => Ok(false),
        PruneStart::Resumed { mirrored: true } => hold_restricted(stores, boundary, dir, job),
        PruneStart::Resumed { mirrored: false } => hold_restricted(stores, boundary, dir, job),
    }
}

/// Mirror the whole job directory `dir`: the record, with its effective
/// custody, and the custody inputs (strings and runtime reads). The
/// effective custody is Open only when the predicate allows the job now,
/// with its directory, and its inputs read; anything it withholds the job
/// for, the mirror holds restricted from then on. It never loosens: the
/// predicate withholds a job whose mirror is not Open. A record that cannot
/// be read, a directory without one, or a record the index holds another
/// of, leaves the mirror restricted.
fn mirror_before_prune(
    stores: &crate::export::Stores,
    boundary: &crate::export::ExportBoundary<'_>,
    dir: &Path,
    job: &str,
) -> Result<bool> {
    let index = boundary.lineage();
    let was_open = index
        .custody_row(job)?
        .is_some_and(|row| row.effective == VerdictWord::Open);
    let restrict = || -> Result<bool> {
        if was_open {
            super::sweep::mark_stale(stores)?;
        }
        index.set_custody_effective(job, VerdictWord::Restricted)?;
        Ok(was_open)
    };
    let record = match read_record(dir) {
        Ok(Some(record)) if record.job_id == job => record,
        // No record (a legacy job), or one that cannot be trusted: nothing
        // to mirror, and a mirror that says otherwise is wrong.
        Ok(_) | Err(_) => return restrict(),
    };
    let digest = match std::fs::read(dir.join(CUSTODY_RECORD)) {
        Ok(bytes) => sha256_hex(&bytes),
        Err(_) => return restrict(),
    };
    let inputs = super::sweep::input_strings(dir).and_then(|texts| {
        Ok((
            texts,
            super::sweep::runtime_reads(dir)?,
            super::sweep::env_names(dir)?,
        ))
    });
    let allowed = boundary.job_reasons(job)?.is_empty();
    let effective = if allowed && inputs.is_ok() {
        VerdictWord::Open
    } else {
        VerdictWord::Restricted
    };
    if was_open && effective == VerdictWord::Restricted {
        super::sweep::mark_stale(stores)?;
    }
    if index.mirror_custody(&record, &digest, effective).is_err() {
        // The index mirrors another record for this job.
        return restrict();
    }
    if let Ok((texts, reads, env)) = inputs {
        index.mirror_custody_inputs(job, &texts, &reads, &env)?;
    }
    Ok(was_open && effective == VerdictWord::Restricted)
}

/// Whether what is left of a part-removed job directory's custody says the
/// job is not Open, failing closed: a record left beside its log, by their
/// effective custody; a log alone, by its last word (a tightening, a
/// revocation, a restricted resume or rejudge restrict, and only a
/// rejudge to Open opens again); a record or log that cannot be read says
/// so.
fn left_says_restricted(dir: &Path) -> bool {
    let Ok(log) = read_log(dir) else {
        return true;
    };
    match read_record(dir) {
        Ok(Some(record)) => super::effective(Some(&record), &log) != super::VerdictWord::Open,
        Ok(None) => log.iter().fold(false, |restricted, entry| match entry {
            LogEntry::Rejudged { verdict, .. } => *verdict != super::VerdictWord::Open,
            entry if entry.tightens() => true,
            _ => restricted,
        }),
        Err(_) => true,
    }
}

/// A removal no run mirrored first: the mirror is held restricted, as is
/// the job. A record left in the directory, when the index mirrors none,
/// is mirrored restricted, with no inputs: what the job read is not known.
fn hold_restricted(
    stores: &crate::export::Stores,
    boundary: &crate::export::ExportBoundary<'_>,
    dir: &Path,
    job: &str,
) -> Result<bool> {
    let index = boundary.lineage();
    let row = index.custody_row(job)?;
    let was_open = row
        .as_ref()
        .is_some_and(|row| row.effective == VerdictWord::Open);
    if was_open {
        super::sweep::mark_stale(stores)?;
    }
    if row.is_none()
        && let Ok(Some(record)) = read_record(dir)
        && record.job_id == job
        && let Ok(bytes) = std::fs::read(dir.join(CUSTODY_RECORD))
    {
        // A mismatch leaves the index's own record, restricted below.
        let _ = index.mirror_custody(&record, &sha256_hex(&bytes), VerdictWord::Restricted);
    }
    index.set_custody_effective(job, VerdictWord::Restricted)?;
    Ok(was_open)
}

fn parse_inputs(path: &Path, bytes: &[u8]) -> Result<InputsFile> {
    let file: InputsFile = serde_json::from_slice(bytes)
        .map_err(|error| TrainError::other(format!("custody: {}: {error}", path.display())))?;
    if file.schema != CUSTODY_INPUTS_SCHEMA_V2 {
        return Err(TrainError::other(format!(
            "custody: {} has an unknown schema",
            path.display()
        )));
    }
    Ok(file)
}

/// The digest an environment value is recorded as (`InputEntry::digest`):
/// the SHA-256 of its canonical JSON, hex. What a resume compares the value
/// it is handed now against (§4.3).
pub(crate) fn env_digest(value: &serde_json::Value) -> Result<String> {
    Ok(sha256_hex(&canonical_bytes(value)?))
}

/// `value` as canonical JSON: every object's keys sorted, no whitespace.
fn canonical_bytes<T: Serialize>(value: &T) -> Result<Vec<u8>> {
    fn sort(value: serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Object(object) => {
                let sorted: BTreeMap<String, serde_json::Value> =
                    object.into_iter().map(|(k, v)| (k, sort(v))).collect();
                serde_json::Value::Object(sorted.into_iter().collect())
            }
            serde_json::Value::Array(values) => {
                serde_json::Value::Array(values.into_iter().map(sort).collect())
            }
            other => other,
        }
    }
    Ok(serde_json::to_vec(&sort(serde_json::to_value(value)?))?)
}

fn sha256_hex(bytes: &[u8]) -> String {
    faster_hex::hex_string(&Sha256::digest(bytes))
}

/// Create `path` with `bytes`, refusing one already there (`O_EXCL`), mode
/// 0400: only the owner reads it, and nobody writes it. A write that fails
/// part-way removes what it wrote.
fn create_once(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o400);
    let mut file = options.open(path).map_err(|source| io(path, source))?;
    if let Err(source) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(io(path, source));
    }
    Ok(())
}

/// Make `dir` (its parents as they would be made anyway), and hold it to
/// mode 0700 whether it was there or not: only the owner lists or reads
/// what a job's custody files hold.
fn private_dir(dir: &Path) -> Result<()> {
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent).map_err(|source| io(parent, source))?;
    }
    // Only Unix sets a mode on it; elsewhere the builder is not changed.
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    match builder.create(dir) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists && dir.is_dir() => {}
        Err(source) => return Err(io(dir, source)),
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700))
            .map_err(|source| io(dir, source))?;
    }
    Ok(())
}

/// Replace `path` with `bytes` atomically (a temporary file, then rename).
fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    std::fs::write(&tmp, bytes).map_err(|source| io(&tmp, source))?;
    std::fs::rename(&tmp, path).map_err(|source| io(path, source))
}

fn io(path: &Path, source: std::io::Error) -> TrainError {
    TrainError::Io {
        path: path.to_path_buf(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custody::{Grant, Reason, ReasonCode, StatIdentity, VerdictWord};

    const JOB: &str = "20270101-000000-000000001";

    fn judgement(verdict: Verdict) -> Judgement {
        Judgement {
            verdict,
            grants: vec![Grant::OwnJob, Grant::Root("/usr".into())],
            reads: vec![Read::Path {
                value: "/usr/share/x".into(),
                stat: Some(StatIdentity {
                    dev: 1,
                    ino: 2,
                    size: 3,
                    mtime_ns: 4,
                }),
            }],
            leaves: [
                ("/0/data".to_string(), LeafClass::Reads { reads: vec![] }),
                ("/0/lr".to_string(), LeafClass::Token),
            ]
            .into(),
        }
    }

    fn inputs() -> LaunchInputs {
        let mut inputs = LaunchInputs::default();
        inputs.push(
            Origin::RecipeArgs,
            serde_json::json!({"z": 1, "data": "/usr/share/x", "a": {"y": 2, "b": 3}}),
        );
        inputs.push(
            Origin::Env {
                name: "HOME".into(),
            },
            serde_json::json!("/home/x"),
        );
        inputs
    }

    fn launch<'a>(
        tenant: &'a Tenant,
        base: &'a LaunchBase,
        inputs: &'a LaunchInputs,
        judgement: &'a Judgement,
    ) -> Launch<'a> {
        Launch {
            job_id: JOB,
            tenant,
            base,
            inputs,
            judgement,
            restriction_epoch: 9,
            minted_unix: 1_700_000_000,
        }
    }

    fn index(root: &Path) -> LineageDb {
        LineageDb::open_at(root.join("lineage.db")).unwrap()
    }

    /// custody.json, its inputs and the runtime files are written and read
    /// back; a digest mismatch, a second write and an unknown schema are
    /// refused.
    #[test]
    fn custody_record_round_trips() {
        let root = tempfile::tempdir().unwrap();
        let index = index(root.path());
        let dir = root.path().join(JOB);
        let tenant = Tenant::parse("research/dev").unwrap();
        let base = LaunchBase {
            cwd: "/work".into(),
            env_names: vec!["HOME".into()],
            env_digest: "e".repeat(64),
            host_id: "h".into(),
            ..LaunchBase::default()
        };
        let inputs = inputs();
        let open = judgement(Verdict::Open);
        let receipt = record_launch(&dir, &launch(&tenant, &base, &inputs, &open), &index).unwrap();
        assert_eq!(receipt.job_id(), JOB);
        assert_eq!(receipt.verdict(), VerdictWord::Open);

        // The record reads back, with its digest and the markers.
        let record = read_record(&dir).unwrap().unwrap();
        assert_eq!(record.verdict, VerdictWord::Open);
        assert_eq!(record.tenant, "research/dev");
        assert_eq!(record.restriction_epoch, 9);
        assert_eq!(record.base, base);
        assert_eq!(record.reads, open.reads);
        let bytes = std::fs::read(dir.join(CUSTODY_RECORD)).unwrap();
        assert_eq!(receipt.record_digest(), sha256_hex(&bytes));
        let stored = read_inputs(&dir, &record).unwrap();
        assert_eq!(stored.inputs.len(), 2);
        assert_eq!(stored.inputs[0].origin, Origin::RecipeArgs);
        assert_eq!(stored.inputs[0].digest, None);
        // An environment value is kept as its digest only.
        assert_eq!(stored.inputs[1].value, serde_json::Value::Null);
        assert_eq!(
            stored.inputs[1].digest.as_deref(),
            Some(sha256_hex(br#""/home/x""#).as_str())
        );
        assert_eq!(stored.leaves, open.leaves);
        // Canonical: keys sorted at every depth.
        let text = std::fs::read_to_string(dir.join(CUSTODY_INPUTS)).unwrap();
        assert!(
            text.contains(r#"{"a":{"b":3,"y":2},"data":"/usr/share/x","z":1}"#),
            "{text}"
        );
        let marker = |name| std::fs::read_to_string(dir.join(name)).unwrap();
        assert_eq!(marker(blut_types::trust::TENANT_MARKER), "research/dev");
        assert_eq!(marker(blut_types::trust::CUSTODY_MARKER), CUSTODY_WORD_V2);
        #[cfg(unix)]
        for name in [CUSTODY_RECORD, CUSTODY_INPUTS] {
            assert_eq!(mode(&dir.join(name)), 0o400, "{name}");
        }

        // A second write is refused, and leaves the first.
        let restricted = judgement(Verdict::Restricted(vec![Reason {
            code: ReasonCode::UnknownPath,
            origin: Some(Origin::RecipeArgs),
            pointer: "/data".into(),
        }]));
        let again = record_launch(&dir, &launch(&tenant, &base, &inputs, &restricted), &index);
        assert!(matches!(again, Err(TrainError::Io { ref source, .. })
            if source.kind() == std::io::ErrorKind::AlreadyExists));
        assert_eq!(
            read_record(&dir).unwrap().unwrap().verdict,
            VerdictWord::Open
        );

        // Runtime inputs: numbered from 1, each created once.
        let mut spawn = LaunchInputs::default();
        spawn.push(Origin::Spawn { seq: 1 }, serde_json::json!({"lr": 0.1}));
        let leaves = BTreeMap::from([("/0/lr".to_string(), LeafClass::Text)]);
        assert_eq!(
            write_runtime_inputs(&dir, RuntimeInputs::Spawn, &spawn, &leaves).unwrap(),
            1
        );
        assert_eq!(
            write_runtime_inputs(&dir, RuntimeInputs::Spawn, &spawn, &leaves).unwrap(),
            2
        );
        assert_eq!(
            write_runtime_inputs(&dir, RuntimeInputs::Resume, &spawn, &leaves).unwrap(),
            1
        );
        let runtime = read_runtime_inputs(&dir).unwrap();
        let kinds: Vec<_> = runtime.iter().map(|(kind, seq, _)| (*kind, *seq)).collect();
        assert_eq!(
            kinds,
            [
                (RuntimeInputs::Spawn, 1),
                (RuntimeInputs::Spawn, 2),
                (RuntimeInputs::Resume, 1)
            ]
        );
        assert_eq!(runtime[0].2.inputs[0].origin, Origin::Spawn { seq: 1 });
        assert_eq!(runtime[0].2.leaves, leaves);

        // The log appends and reads back; its effective custody tightens.
        assert_eq!(effective_in(&dir).unwrap(), VerdictWord::Open);
        append_log(
            &dir,
            &LogEntry::Tightened {
                at_unix: 1,
                cause: blut_types::trust::Cause::Node { node: "3".into() },
                reasons: restricted.verdict.reasons().to_vec(),
            },
        )
        .unwrap();
        assert_eq!(read_log(&dir).unwrap().len(), 1);
        assert_eq!(effective_in(&dir).unwrap(), VerdictWord::Restricted);

        // A digest mismatch: the inputs changed after the record.
        let inputs_path = dir.join(CUSTODY_INPUTS);
        set_writable(&inputs_path);
        std::fs::write(&inputs_path, text.replace("/usr/share/x", "/usr/share/y")).unwrap();
        let error = read_record(&dir).unwrap_err().to_string();
        assert!(error.contains("digest"), "{error}");

        // An unknown schema, and a record in another job's directory.
        let other = root.path().join("20270101-000000-000000002");
        std::fs::create_dir(&other).unwrap();
        let v3 = String::from_utf8(bytes.clone())
            .unwrap()
            .replace(CUSTODY_SCHEMA_V2, "blut.custody/v3");
        std::fs::write(other.join(CUSTODY_RECORD), v3).unwrap();
        assert!(
            read_record(&other)
                .unwrap_err()
                .to_string()
                .contains("schema")
        );
        std::fs::write(other.join(CUSTODY_RECORD), &bytes).unwrap();
        assert!(
            read_record(&other)
                .unwrap_err()
                .to_string()
                .contains("another job")
        );

        // No record: a legacy job. A bad log line fails the log.
        let legacy = root.path().join("20270101-000000-000000003");
        std::fs::create_dir(&legacy).unwrap();
        assert_eq!(read_record(&legacy).unwrap(), None);
        assert_eq!(effective_in(&legacy).unwrap(), VerdictWord::Restricted);
        std::fs::write(legacy.join(CUSTODY_LOG), "{\"entry\":\"nope\"}\n").unwrap();
        assert!(read_log(&legacy).is_err());
        // A stray file under custody-inputs.d is refused.
        std::fs::write(dir.join(CUSTODY_INPUTS_DIR).join("spawn-01.json"), "{}").unwrap();
        assert!(read_runtime_inputs(&dir).is_err());
    }

    #[test]
    fn record_launch_refuses_what_it_cannot_record() {
        let root = tempfile::tempdir().unwrap();
        let index = index(root.path());
        let tenant = Tenant::default();
        let base = LaunchBase::default();
        let inputs = inputs();
        let open = judgement(Verdict::Open);
        // A directory that is not the job's.
        let wrong = root.path().join("elsewhere");
        assert!(record_launch(&wrong, &launch(&tenant, &base, &inputs, &open), &index).is_err());
        assert!(!wrong.join(CUSTODY_RECORD).exists());
        // A Restricted verdict without its reasons.
        let dir = root.path().join(JOB);
        let silent = judgement(Verdict::Restricted(vec![]));
        assert!(record_launch(&dir, &launch(&tenant, &base, &inputs, &silent), &index).is_err());
        assert!(!dir.join(CUSTODY_INPUTS).exists());
    }

    /// G17: the record reached the lineage index, where a sweep finds the
    /// job, before its tenant marker was written. A sweep that judged it in
    /// between found no marker and revoked it for its `tenant`, a reason no
    /// owner act loosens: an Open launch became Restricted for good. The
    /// marker is written first, so a launch whose mirror fails (here, an
    /// index opened read-only) already has it.
    #[test]
    fn the_tenant_marker_is_written_before_the_index_mirror() {
        let root = tempfile::tempdir().unwrap();
        drop(index(root.path()));
        let read_only = LineageDb::open_read_only_at(root.path().join("lineage.db"))
            .unwrap()
            .unwrap();
        let dir = root.path().join(JOB);
        let tenant = Tenant::parse("research/dev").unwrap();
        let base = LaunchBase::default();
        let inputs = inputs();
        let open = judgement(Verdict::Open);
        assert!(
            record_launch(&dir, &launch(&tenant, &base, &inputs, &open), &read_only).is_err(),
            "an index opened read-only cannot take the mirror"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join(blut_types::trust::TENANT_MARKER)).unwrap(),
            "research/dev",
            "the tenant marker is in place before the record reaches the index"
        );
    }

    /// The sweep finds the Open jobs a registry change affects by a prefix
    /// query on the index's custody tables (§9). A job is in them from the
    /// moment its record is written, not only once it completes and is
    /// ingested: a record made clinical while the job runs is found.
    #[test]
    fn record_launch_mirrors_the_index_before_the_run() {
        let root = tempfile::tempdir().unwrap();
        let index = index(root.path());
        let dir = root.path().join(JOB);
        let tenant = Tenant::parse("research/dev").unwrap();
        let base = LaunchBase::default();
        let inputs = inputs();
        let mut open = judgement(Verdict::Open);
        open.reads = vec![
            Read::Path {
                value: "/srv/data/ward7".into(),
                stat: None,
            },
            Read::Write {
                value: "/srv/out".into(),
                rest: "run1/model.bin".into(),
            },
            Read::Record {
                value: "d-ward7".into(),
            },
        ];
        open.grants = vec![
            Grant::Record {
                id: "d-ward7".into(),
                sha256: "b".repeat(64),
            },
            Grant::Hash {
                h: "c".repeat(64),
                via_job: "20261231-000000-000000009".into(),
            },
            Grant::OwnJob,
        ];
        let receipt = record_launch(&dir, &launch(&tenant, &base, &inputs, &open), &index).unwrap();

        // Another connection, as the sweep's would be.
        let conn = rusqlite::Connection::open(root.path().join("lineage.db")).unwrap();
        let row: (String, String, String, String, i64) = conn
            .query_row(
                "SELECT verdict, effective, tenant, record_digest, epoch \
                 FROM custody_records WHERE job_id = ?1",
                [JOB],
                |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(
            row,
            (
                "open".into(),
                "open".into(),
                "research/dev".into(),
                receipt.record_digest().to_string(),
                9
            )
        );
        // The sweep's path query: reads at, inside or around a changed path.
        let near = |path: &str| -> Vec<String> {
            let mut statement = conn
                .prepare(
                    "SELECT DISTINCT r.job_id FROM custody_reads r \
                     JOIN custody_records c ON c.job_id = r.job_id \
                     WHERE c.effective = 'open' AND r.kind IN ('path', 'write') AND ( \
                       r.value = ?1 \
                       OR substr(r.value, 1, length(?1) + 1) = ?1 || '/' \
                       OR substr(?1, 1, length(r.value) + 1) = r.value || '/')",
                )
                .unwrap();
            statement
                .query_map([path], |row| row.get(0))
                .unwrap()
                .map(std::result::Result::unwrap)
                .collect()
        };
        for changed in [
            "/srv/data/ward7",
            "/srv/data/ward7/rec.edf",
            "/srv/data",
            "/srv/out/run1/model.bin",
            "/srv/out/run1",
        ] {
            assert_eq!(near(changed), [JOB], "{changed}");
        }
        assert!(near("/srv/data/ward70").is_empty());
        // And by grant: the record, its bytes, and the job a hash came from.
        let granted = |kind: &str, value: &str| -> bool {
            conn.query_row(
                "SELECT 1 FROM custody_grants WHERE job_id = ?1 AND kind = ?2 AND value = ?3",
                [JOB, kind, value],
                |_| Ok(()),
            )
            .is_ok()
        };
        assert!(granted("record", "d-ward7"));
        assert!(granted("sha256", &"b".repeat(64)));
        assert!(granted("hash", &"c".repeat(64)));
        assert!(granted("job", "20261231-000000-000000009"));
        assert!(granted("self", ""));

        // One record per job: another digest for it is refused.
        let mut other = read_record(&dir).unwrap().unwrap();
        other.verdict = VerdictWord::Restricted;
        assert!(
            index
                .mirror_custody(&other, &"d".repeat(64), VerdictWord::Restricted)
                .is_err()
        );
        assert!(
            index
                .mirror_custody(&other, receipt.record_digest(), VerdictWord::Restricted)
                .is_ok()
        );
    }

    /// X41: no environment value is left anywhere under the job directory,
    /// a credential in a URL it names included, and only the owner reads
    /// what is there.
    #[test]
    fn no_env_value_is_left_under_the_job_dir() {
        let root = tempfile::tempdir().unwrap();
        let index = index(root.path());
        let dir = root.path().join(JOB);
        std::fs::create_dir(&dir).unwrap();
        let tenant = Tenant::parse("research/dev").unwrap();
        let base = LaunchBase {
            env_names: vec!["TOKEN".into(), "MLFLOW_TRACKING_URI".into()],
            env_digest: "e".repeat(64),
            ..LaunchBase::default()
        };
        let url = "https://u:s3cr3t@mlflow.local/api";
        let mut inputs = LaunchInputs::default();
        inputs.push(Origin::RecipeArgs, serde_json::json!({"lr": 0.1}));
        inputs.push(
            Origin::Env {
                name: "TOKEN".into(),
            },
            serde_json::json!("s3cr3t"),
        );
        inputs.push(
            Origin::Env {
                name: "MLFLOW_TRACKING_URI".into(),
            },
            serde_json::json!(url),
        );
        let reasons = vec![Reason {
            code: ReasonCode::UnknownRemote,
            origin: Some(Origin::Env {
                name: "MLFLOW_TRACKING_URI".into(),
            }),
            pointer: String::new(),
        }];
        let judged = Judgement {
            verdict: Verdict::Restricted(reasons),
            grants: vec![Grant::OwnJob],
            reads: vec![Read::Url { value: url.into() }],
            leaves: [
                ("/1".to_string(), LeafClass::Token),
                (
                    "/2".to_string(),
                    LeafClass::Reads {
                        reads: vec![Read::Url { value: url.into() }],
                    },
                ),
            ]
            .into(),
        };
        record_launch(&dir, &launch(&tenant, &base, &inputs, &judged), &index).unwrap();
        let mut resumed = LaunchInputs::default();
        resumed.push(Origin::Resume { seq: 1 }, serde_json::json!({"lr": 0.1}));
        resumed.push(
            Origin::Env {
                name: "TOKEN".into(),
            },
            serde_json::json!("s3cr3t"),
        );
        let leaves = BTreeMap::from([("/1".to_string(), LeafClass::Token)]);
        write_runtime_inputs(&dir, RuntimeInputs::Resume, &resumed, &leaves).unwrap();

        // Every byte under the job directory.
        let mut pending = vec![dir.clone()];
        let mut files = 0;
        while let Some(path) = pending.pop() {
            if path.is_dir() {
                pending.extend(std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()));
            } else {
                files += 1;
                let bytes = std::fs::read(&path).unwrap();
                assert!(
                    !bytes.windows(6).any(|w| w == b"s3cr3t"),
                    "{} holds the value",
                    path.display()
                );
            }
        }
        assert_eq!(
            files, 5,
            "custody.json, its inputs, a runtime file, the markers"
        );
        // The value's digest and the URL's are what is kept.
        let record = read_record(&dir).unwrap().unwrap();
        let hidden = format!("sha256:{}", sha256_hex(url.as_bytes()));
        assert_eq!(
            record.reads,
            [Read::Url {
                value: hidden.clone()
            }]
        );
        let stored = read_inputs(&dir, &record).unwrap();
        assert_eq!(
            stored.inputs[1].digest.as_deref(),
            Some(sha256_hex(br#""s3cr3t""#).as_str())
        );
        assert_eq!(
            stored.leaves["/2"],
            LeafClass::Reads {
                reads: vec![Read::Url { value: hidden }]
            }
        );
        assert_eq!(stored.inputs[0].value, serde_json::json!({"lr": 0.1}));
        #[cfg(unix)]
        {
            assert_eq!(mode(&dir), 0o700);
            assert_eq!(mode(&dir.join(CUSTODY_INPUTS_DIR)), 0o700);
            assert_eq!(
                mode(&dir.join(CUSTODY_INPUTS_DIR).join("resume-1.json")),
                0o400
            );
            assert_eq!(mode(&dir.join(CUSTODY_RECORD)), 0o400);
            assert_eq!(mode(&dir.join(CUSTODY_INPUTS)), 0o400);
        }
    }

    #[cfg(unix)]
    fn mode(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    fn set_writable(path: &Path) {
        let mut permissions = std::fs::metadata(path).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        std::fs::set_permissions(path, permissions).unwrap();
    }
}
