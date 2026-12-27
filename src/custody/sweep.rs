// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The sweep (docs/EXPORT_BOUNDARY.md §9): how a registry change reaches
//! the jobs that are Open already, and the sidecars that relay them.
//!
//! Exports never need it: they revalidate every grant on every request
//! (§6.2). The sidecars link only `blut-types` and cannot; they trust a job
//! only while `<data>/custody-validated.json` records the registry files as
//! they are now. Each run of the sweep:
//!
//! 1. reads each store's restriction epoch and the change rows its
//!    triggers wrote since the last validation (any writer, raw SQL
//!    included);
//! 2. finds the Open jobs those changes affect: by path (a prefix query on
//!    `custody_reads`), by record id, SHA-256, root or URL (through
//!    `custody_grants`), by the reads their runtime additions name (read
//!    from each job directory, or from the index once it is pruned),
//!    through the records a change re-judges (those at, inside or around a
//!    changed path, or of changed bytes), through the artifacts that hold
//!    changed bytes and the jobs that consume them, closed over the bytes
//!    (each artifact reached reaches the bytes of its files, and each
//!    record reached its bytes, with the records holding them and the jobs
//!    granted them), by a record name newly withheld that their custody
//!    inputs spell, by a name newly on the owner's `judged_env` list that
//!    their stage environment held, and transitively through every job
//!    revoked, tightened or left pending (its grants, its outputs, the
//!    records in its directory; a Restricted launch is left pending too).
//!    Every Open job the last validation did not cover (launched since) is
//!    re-judged too. A change it cannot map (a binding, a table it does not
//!    know) makes the sweep full;
//! 3. re-judges each with the allow predicate, and only with it (the name
//!    rule and the environment rule are the predicate's, §6.2), and appends
//!    `Revoked` to the log of each that is no longer allowed;
//! 4. writes `custody-validated.json` last, by atomic rename, naming the
//!    Open jobs it covered: the sidecars admit no other. It does not when a
//!    runtime tightening marked the validation stale since it began (the
//!    count in `custody-tightenings`, under `.custody-validated.lock`):
//!    what it judged may predate the tightening, so it passes again.
//!
//! A crash before step 4 leaves the validation stale, so the sidecars hold.
//! A job the mirror stops holding Open (a revocation, a rejudge, an ingest
//! of a tightened log) stays pending in the index until a sweep has
//! re-judged what rests on it, so a crash between a job and its dependents
//! leaves them for the next sweep (`LineageDb::custody_pending`).
//! A full sweep (no validation yet, an epoch that went back, a store
//! replaced or restored in place, `blut export sweep` without `--quick`)
//! re-judges every Open job.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use blut_types::trust::{
    CUSTODY_VALIDATED, CUSTODY_VALIDATED_SCHEMA, CustodyValidated, FileFingerprint, StoreEpoch,
};

use super::schema::{Change, Store};
use super::{LogEntry, Reason, VerdictWord};
use crate::error::{Result, TrainError};
use crate::export::{ExportBoundary, Stores, Withholding};
use crate::lineage_db::LineageDb;

/// `<data>/custody-tightenings`: how many runtime tightenings have marked
/// the validation stale. A sweep validates only while it reads the count
/// it began with.
const TIGHTENINGS: &str = "custody-tightenings";

/// `<data>/.custody-validated.lock`: held while a validation is written or
/// marked stale.
const VALIDATION_LOCK: &str = ".custody-validated.lock";

/// How much a sweep re-judges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The jobs the changes since the last validation affect; every Open
    /// job when there is no usable validation.
    Quick,
    /// Every Open job.
    Full,
}

/// What one sweep did.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Swept {
    /// It re-judged every Open job.
    pub full: bool,
    /// How many Open jobs it re-judged.
    pub checked: usize,
    /// The jobs it revoked, in order.
    pub revoked: Vec<String>,
    /// It wrote `custody-validated.json`. False when a store's epoch is
    /// unknown (its triggers are missing: `blut export migrate`) or the
    /// stores kept changing under it; the sidecars then hold.
    pub validated: bool,
}

/// The epochs a sweep read, the change rows since the last validation, the
/// jobs that validation covered, and the Open jobs this sweep covers.
struct Delta {
    epochs: Vec<StoreEpoch>,
    changes: Vec<(Store, Change)>,
    full: bool,
    covered_before: BTreeSet<String>,
    jobs: Vec<String>,
}

/// Run the sweep over `stores` (module docs).
pub fn sweep(stores: &Stores, mode: Mode) -> Result<Swept> {
    sweep_with(stores, mode, &mut || {})
}

/// [`sweep`], running `meanwhile` after each pass re-judged the jobs and
/// before it validates: where a test makes the stores or the logs change
/// under it.
pub(crate) fn sweep_with(
    stores: &Stores,
    mode: Mode,
    meanwhile: &mut dyn FnMut(),
) -> Result<Swept> {
    let mut swept = Swept::default();
    for _ in 0..3 {
        let before = fingerprints(stores);
        let began = tightenings(&stores.data);
        let Some(delta) = revoke_affected(stores, mode, &mut swept)? else {
            return Ok(swept);
        };
        meanwhile();
        if fingerprints(stores) == before
            && write_validated(stores, began, delta.epochs, before, delta.jobs)?
        {
            swept.validated = true;
            return Ok(swept);
        }
    }
    Ok(swept)
}

/// Steps 1 to 3 of the sweep: revoke every Open job the changes since the
/// last validation affect (all of them on a full sweep). `None` when a
/// store's epoch is unknown: nothing can be validated.
fn revoke_affected(stores: &Stores, mode: Mode, swept: &mut Swept) -> Result<Option<Delta>> {
    let Some(mut delta) = read_delta(stores, mode)? else {
        return Ok(None);
    };
    if !delta.full
        && delta
            .changes
            .iter()
            .any(|(_, change)| !MAPPED_TABLES.contains(&change.table.as_str()))
    {
        delta.full = true;
    }
    swept.full |= delta.full;
    let lineage = match stores.lineage.try_exists() {
        Ok(true) => LineageDb::open_at(&stores.lineage)?,
        Ok(false) => return Ok(Some(delta)),
        Err(source) => {
            return Err(TrainError::Io {
                path: stores.lineage.clone(),
                source,
            });
        }
    };
    let open: BTreeSet<String> = lineage
        .custody_jobs()?
        .into_iter()
        .filter(|(_, effective)| *effective == VerdictWord::Open)
        .map(|(job, _)| job)
        .collect();
    let epoch = delta.epochs.iter().map(|e| e.epoch).max().unwrap_or(0);
    let boundary = ExportBoundary::open(&lineage, stores)?;
    let runtime = RuntimeReads::load(stores, &lineage, &open)?;
    // Jobs the mirror stopped holding Open whose dependents no sweep has
    // re-judged yet (a sweep that stopped part-way, a rejudge, an ingest).
    let left = lineage.custody_pending()?;
    // Jobs the mirror holds Open whose own record and log no longer are: a
    // runtime gate tightens the log alone. They are restricted already;
    // what rests on them is affected.
    let mut tightened: BTreeSet<String> = BTreeSet::new();
    for job in &open {
        let dir = stores.jobs.join(job);
        if !(crate::export::looks_like_job_id(job) && dir.is_dir()) {
            continue;
        }
        let effective = match (
            super::record::read_record(&dir),
            super::record::read_log(&dir),
        ) {
            (Ok(Some(record)), Ok(log)) => super::effective(Some(&record), &log),
            _ => VerdictWord::Restricted,
        };
        if effective != VerdictWord::Open {
            tightened.insert(job.clone());
        }
    }
    let mut reach = Reach::new(&runtime);
    if !delta.full {
        reach.changes(&lineage, &boundary, &delta.changes)?;
    }
    for job in tightened.iter().chain(&left) {
        reach.through_job(&lineage, &boundary, job)?;
    }
    reach.close(&lineage, &boundary)?;
    let mut pending: BTreeSet<String> = if delta.full {
        open.clone()
    } else {
        reach.jobs(&lineage)?
    };
    // Every Open job no validation covered yet (launched since the last
    // one): the sidecars admit it only once a sweep has judged it.
    pending.extend(open.difference(&delta.covered_before).cloned());
    // Custody inputs, launch or runtime, that cannot be read withhold the
    // job (§6.2).
    pending.extend(runtime.unreadable.iter().cloned());
    // A record name an Open job's inputs spell, newly withheld (§9 step 2,
    // §6.2 item 8): every record a change re-judged. A full sweep re-judges
    // every Open job already.
    if !delta.full {
        let candidates: Vec<String> = reach.records.iter().cloned().collect();
        name_check(&boundary, &runtime, &candidates, &mut pending)?;
    }
    // A name newly on the owner's `judged_env` list (§5.5): every Open job
    // whose launch environment held it, unjudged, is re-judged.
    env_check(
        stores,
        &lineage,
        &boundary,
        &open,
        &delta.changes,
        &mut pending,
    )?;
    drop(boundary);
    let mut revoked: BTreeSet<String> = BTreeSet::new();
    let mut newly: Vec<String> = Vec::new();
    for job in &tightened {
        lineage.set_custody_effective(job, VerdictWord::Restricted)?;
        revoked.insert(job.clone());
        swept.revoked.push(job.clone());
    }
    // Every job the sweep reaches is judged by the predicate itself, so
    // the sidecars never admit one an export withholds, nor the reverse.
    loop {
        let boundary = ExportBoundary::open(&lineage, stores)?;
        for job in std::mem::take(&mut pending) {
            if !open.contains(&job) || revoked.contains(&job) {
                continue;
            }
            swept.checked += 1;
            let reasons = boundary.job_reasons(&job)?;
            if reasons.is_empty() {
                continue;
            }
            revoke(stores, &lineage, &job, epoch, &reasons)?;
            revoked.insert(job.clone());
            swept.revoked.push(job.clone());
            newly.push(job);
        }
        if newly.is_empty() {
            break;
        }
        // Transitively: what rests on a job just revoked.
        let mut next = Reach::new(&runtime);
        for job in std::mem::take(&mut newly) {
            next.through_job(&lineage, &boundary, &job)?;
        }
        next.close(&lineage, &boundary)?;
        pending.extend(next.jobs(&lineage)?);
        let records: Vec<String> = next.records.iter().cloned().collect();
        name_check(&boundary, &runtime, &records, &mut pending)?;
    }
    // Every job made Restricted here, and every one left pending, has had
    // what rests on it re-judged.
    delta.jobs = open.difference(&revoked).cloned().collect();
    let settled: Vec<String> = left.into_iter().chain(revoked).collect();
    lineage.settle_custody_pending(&settled)?;
    Ok(Some(delta))
}

/// The change tables whose rows [`Reach::changes`] (and, for
/// `judged_env`, [`env_check`]) maps to the jobs they affect. A row of any
/// other (a binding in `dataset_refs`, a model pointer, a table a newer
/// binary added) makes the sweep full.
const MAPPED_TABLES: [&str; 4] = ["datasets", "open_roots", "judged_env", "models"];

/// The reads the runtime additions of each Open job name (§5.2): what the
/// index's `custody_reads` does not hold, since only the launch's record
/// is mirrored there; and every string of each one's custody inputs, for
/// the name rule. Read from each job's directory, or from the index's
/// `custody_inputs` once the directory is pruned. A job whose inputs or
/// additions cannot be read, or whose directory is pruned with none
/// mirrored, is `unreadable`: the predicate withholds it (§6.2), and the
/// sweep re-judges it so the sidecars hold it too.
#[derive(Default)]
struct RuntimeReads {
    reads: Vec<(String, super::Read)>,
    /// Every string of each readable Open job's custody inputs
    /// ([`input_strings`]), launch and runtime.
    texts: BTreeMap<String, Vec<String>>,
    unreadable: BTreeSet<String>,
    /// The Open jobs, as the sweep began.
    open: Vec<String>,
    /// The Open jobs reading inside each job's directory, as the predicate
    /// places a read ([`RuntimeReads::reading_inside`]), built on first use.
    inside: std::cell::OnceCell<BTreeMap<String, BTreeSet<String>>>,
}

impl RuntimeReads {
    fn load(stores: &Stores, lineage: &LineageDb, open: &BTreeSet<String>) -> Result<Self> {
        let mut out = Self {
            open: open.iter().cloned().collect(),
            ..Self::default()
        };
        for job in open {
            let dir = stores.jobs.join(job);
            let (reads, texts) = if crate::export::looks_like_job_id(job) && dir.is_dir() {
                match runtime_reads(&dir).and_then(|reads| Ok((reads, input_strings(&dir)?))) {
                    Ok(read) => read,
                    Err(error) => {
                        tracing::debug!("custody inputs of {job}: {error}");
                        out.unreadable.insert(job.clone());
                        continue;
                    }
                }
            } else {
                // A pruned job whose inputs ingest never mirrored: what it
                // read at runtime is unknown (AL-P13).
                match (
                    lineage.custody_runtime_reads(job)?,
                    lineage.custody_input_texts(job)?,
                ) {
                    (Some(reads), Some(texts)) => (reads, texts),
                    _ => {
                        out.unreadable.insert(job.clone());
                        continue;
                    }
                }
            };
            out.texts.insert(job.clone(), texts);
            out.reads
                .extend(reads.into_iter().map(|(_, read)| (job.clone(), read)));
        }
        Ok(out)
    }

    /// The Open jobs that read, at launch or at runtime, a path the
    /// predicate places at, inside or around the directory of `job`
    /// ([`ExportBoundary::jobs_read_by`]: as spelled and canonical, under
    /// any spelling of the jobs root or under any folder named `train-jobs`
    /// followed by the job id), so the sweep reaches every job the
    /// predicate withholds with it. A read is filed under every job it
    /// reads: one spelled inside one job's directory that resolves into
    /// another's under both. Every Open job's path reads are placed once
    /// per sweep.
    fn reading_inside(
        &self,
        lineage: &LineageDb,
        boundary: &ExportBoundary<'_>,
        job: &str,
    ) -> Result<Vec<String>> {
        if self.inside.get().is_none() {
            let mut inside: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            let mut place = |reader: &str, path: &Path| -> Result<()> {
                for job in boundary.jobs_read_by(path)? {
                    inside.entry(job).or_default().insert(reader.to_string());
                }
                Ok(())
            };
            for reader in &self.open {
                for (kind, value) in lineage.custody_reads_of(reader)? {
                    if kind == "path" || kind == "write" {
                        place(reader, Path::new(&value))?;
                    }
                }
            }
            for (reader, read) in &self.reads {
                match read {
                    super::Read::Path { value, .. } => place(reader, value)?,
                    super::Read::Write { value, rest } => place(reader, &value.join(rest))?,
                    _ => {}
                }
            }
            let _ = self.inside.set(inside);
        }
        Ok(self
            .inside
            .get()
            .and_then(|inside| inside.get(job))
            .map(|readers| readers.iter().cloned().collect())
            .unwrap_or_default())
    }

    /// The jobs that read at runtime a path at, inside or around `path`.
    fn near(&self, path: &Path) -> impl Iterator<Item = String> + '_ {
        let path = path.to_path_buf();
        self.reads.iter().filter_map(move |(job, read)| {
            let read = match read {
                super::Read::Path { value, .. } => value.clone(),
                super::Read::Write { value, rest } => value.join(rest),
                _ => return None,
            };
            (read.starts_with(&path) || path.starts_with(&read)).then(|| job.clone())
        })
    }

    /// The jobs that read at runtime what `kind` and `value` name, as
    /// [`LineageDb::open_jobs_naming`] asks the launch's reads: a record,
    /// a run (`run` or `job`), a hash or model (`hash`, `model` or
    /// `sha256`, compared without case or a `sha256:` tag), or a URL.
    fn naming(&self, kind: &str, value: &str) -> impl Iterator<Item = String> + '_ {
        let bare = |text: &str| {
            let text = text.trim();
            text.strip_prefix("sha256:")
                .unwrap_or(text)
                .to_ascii_lowercase()
        };
        let (kind, value, hash) = (kind.to_string(), value.to_string(), bare(value));
        self.reads.iter().filter_map(move |(job, read)| {
            let hit = match (kind.as_str(), read) {
                ("record", super::Read::Record { value: read }) => *read == value,
                ("run" | "job", super::Read::Run { value: read }) => *read == value,
                (
                    "hash" | "model" | "sha256",
                    super::Read::Hash { value: read } | super::Read::Model { value: read },
                ) => bare(read) == hash,
                ("url", super::Read::Url { value: read }) => *read == value,
                _ => false,
            };
            hit.then(|| job.clone())
        })
    }

    /// The jobs that read any URL at runtime: what a changed URL prefix
    /// may reach, since none of their URLs is granted by one.
    fn urls(&self) -> impl Iterator<Item = String> + '_ {
        self.reads
            .iter()
            .filter(|(_, read)| matches!(read, super::Read::Url { .. }))
            .map(|(job, _)| job.clone())
    }
}

/// What a set of changes reaches (step 2): Open jobs found directly, the
/// registry records it re-judges, and the hashes whose judgement it may
/// change.
struct Reach<'a> {
    runtime: &'a RuntimeReads,
    jobs: BTreeSet<String>,
    records: BTreeSet<String>,
    hashes: BTreeSet<String>,
}

impl<'a> Reach<'a> {
    fn new(runtime: &'a RuntimeReads) -> Self {
        Self {
            runtime,
            jobs: BTreeSet::new(),
            records: BTreeSet::new(),
            hashes: BTreeSet::new(),
        }
    }

    /// The jobs and records the change rows name, by path, record, bytes,
    /// root, URL or model.
    fn changes(
        &mut self,
        lineage: &LineageDb,
        boundary: &ExportBoundary<'_>,
        changes: &[(Store, Change)],
    ) -> Result<()> {
        for (_, change) in changes {
            if let Some(path) = change.path.as_deref().filter(|p| !p.is_empty()) {
                self.path(lineage, boundary, Path::new(path))?;
            }
            if let Some(sha) = change.sha256.as_deref().filter(|s| !s.is_empty()) {
                self.bytes(lineage, boundary, &sha.to_ascii_lowercase())?;
            }
            match change.table.as_str() {
                "datasets" => {
                    self.records.insert(change.row.clone());
                }
                "open_roots" => {
                    if let Some((kind, value)) = change.row.split_once(':') {
                        let kind = if kind == "path" { "root" } else { "url" };
                        self.jobs.extend(lineage.open_jobs_naming(kind, value)?);
                        if kind == "url" {
                            self.jobs.extend(self.runtime.urls());
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// A change at `path`: the jobs that read at, inside or around it, the
    /// records it re-judges, and, when a job's directory holds it, that
    /// job's outputs (a record inside an artifact directory restricts it).
    fn path(
        &mut self,
        lineage: &LineageDb,
        boundary: &ExportBoundary<'_>,
        path: &Path,
    ) -> Result<()> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        for form in [path, canonical.as_path()] {
            if let Some(text) = form.to_str() {
                self.jobs.extend(lineage.open_jobs_reading_near(text)?);
            }
            self.jobs.extend(self.runtime.near(form));
        }
        self.records.extend(boundary.records_near(path));
        for job in boundary.jobs_holding(path) {
            self.hashes.extend(lineage.outputs_of(&job)?);
        }
        Ok(())
    }

    /// A change of the bytes `sha`: the jobs granted or reading them, the
    /// records holding them and the paths of those, and the artifacts
    /// whose files they are.
    fn bytes(
        &mut self,
        lineage: &LineageDb,
        boundary: &ExportBoundary<'_>,
        sha: &str,
    ) -> Result<()> {
        for kind in ["sha256", "hash", "model"] {
            self.jobs.extend(lineage.open_jobs_naming(kind, sha)?);
        }
        self.jobs.extend(self.runtime.naming("hash", sha));
        self.hashes.insert(sha.to_string());
        if lineage.bridge_present()? {
            self.hashes.extend(lineage.content_ids_holding(sha)?);
        }
        for (id, _, path) in boundary.records_holding(sha) {
            self.records.insert(id);
            if let Some(text) = path.to_str() {
                self.jobs.extend(lineage.open_jobs_reading_near(text)?);
            }
            self.jobs.extend(self.runtime.near(&path));
        }
        Ok(())
    }

    /// What rests on the job `job`, revoked or tightened: the jobs granted
    /// or reading it, those that read a path at, inside or around its
    /// directory (at launch or at runtime, under any spelling of the jobs
    /// root, and inside it wherever the predicate places a read: a runtime
    /// read carries no grant naming the job, AL-P12), its outputs, and the
    /// records in its directory.
    fn through_job(
        &mut self,
        lineage: &LineageDb,
        boundary: &ExportBoundary<'_>,
        job: &str,
    ) -> Result<()> {
        self.jobs.extend(lineage.open_jobs_naming("job", job)?);
        self.jobs.extend(lineage.open_jobs_naming("run", job)?);
        self.jobs.extend(self.runtime.naming("run", job));
        for dir in boundary.job_dir_spellings(job) {
            if let Some(text) = dir.to_str() {
                self.jobs.extend(lineage.open_jobs_reading_near(text)?);
            }
            self.jobs.extend(self.runtime.near(&dir));
        }
        // Inside it as the predicate places a read: also under a folder
        // named `train-jobs` no spelling of the root names.
        self.jobs
            .extend(self.runtime.reading_inside(lineage, boundary, job)?);
        self.hashes.extend(lineage.outputs_of(job)?);
        for id in boundary.records_in_job(job) {
            if let Some((sha, path)) = boundary.record_by_id(&id) {
                self.bytes(lineage, boundary, &sha)?;
                self.path(lineage, boundary, &path)?;
            }
            self.records.insert(id);
        }
        Ok(())
    }

    /// Close what is reached over the bytes (STATE-1): the predicate judges
    /// a record by the artifacts holding its bytes, and an artifact by the
    /// bytes of its files (§6.3, §6.4), so a change that reaches one
    /// reaches the other. Each hash reached reaches the bytes of every file
    /// a scan recorded of it (`artifact_digests`), and each record reached
    /// reaches its bytes; [`bytes`](Self::bytes) of each reaches the jobs
    /// granted or reading them, the records holding them (with the jobs
    /// reading near their paths) and the artifacts whose files they are,
    /// until nothing new is reached. Without it, a job granted a copy of a
    /// tightened job's checkpoint (`record:R`, or `hash:F` of its file)
    /// stayed covered while the predicate withheld it. Each hash and record
    /// is expanded once: one `artifact_digests` query per hash and one
    /// [`bytes`](Self::bytes) per digest, bounded by the part of the stores
    /// the bytes connect.
    fn close(&mut self, lineage: &LineageDb, boundary: &ExportBoundary<'_>) -> Result<()> {
        let bridge = lineage.bridge_present()?;
        let mut hashes_done: BTreeSet<String> = BTreeSet::new();
        let mut records_done: BTreeSet<String> = BTreeSet::new();
        let mut bytes_done: BTreeSet<String> = BTreeSet::new();
        loop {
            let records: Vec<String> = self.records.difference(&records_done).cloned().collect();
            let hashes: Vec<String> = self.hashes.difference(&hashes_done).cloned().collect();
            if records.is_empty() && hashes.is_empty() {
                return Ok(());
            }
            let mut bytes: Vec<String> = Vec::new();
            for id in records {
                if let Some((sha, _)) = boundary.record_by_id(&id) {
                    bytes.push(sha.to_ascii_lowercase());
                }
                records_done.insert(id);
            }
            for hash in hashes {
                if bridge {
                    bytes.extend(
                        lineage
                            .recorded_file_digests(&hash)?
                            .into_iter()
                            .map(|digest| digest.to_ascii_lowercase()),
                    );
                }
                hashes_done.insert(hash);
            }
            for sha in bytes {
                if bytes_done.insert(sha.clone()) {
                    self.bytes(lineage, boundary, &sha)?;
                }
            }
        }
    }

    /// The Open jobs reached: those found directly, those granted or
    /// reading each record reached and its bytes, and those granted,
    /// reading or consuming each hash reached.
    fn jobs(&self, lineage: &LineageDb) -> Result<BTreeSet<String>> {
        let mut jobs = self.jobs.clone();
        for id in &self.records {
            jobs.extend(lineage.open_jobs_naming("record", id)?);
            jobs.extend(self.runtime.naming("record", id));
        }
        for hash in &self.hashes {
            for kind in ["hash", "model", "sha256"] {
                jobs.extend(lineage.open_jobs_naming(kind, hash)?);
            }
            jobs.extend(self.runtime.naming("hash", hash));
            jobs.extend(lineage.open_jobs_consuming(hash)?);
        }
        Ok(jobs)
    }
}

/// The name rule of step 2 (§6.2 item 8): each Open job whose custody
/// inputs spell a record among `candidates` that the predicate withholds
/// now is re-judged, by the predicate, which holds the same rule
/// ([`ExportBoundary::record_ids_spelled_in`] finds the names for both). A
/// job whose inputs cannot be read is `unreadable`, and re-judged anyway.
fn name_check(
    boundary: &ExportBoundary<'_>,
    runtime: &RuntimeReads,
    candidates: &[String],
    pending: &mut BTreeSet<String>,
) -> Result<()> {
    let mut withheld: BTreeSet<&str> = BTreeSet::new();
    for id in candidates {
        if boundary.withheld_record_spellings(id)?.is_some() {
            withheld.insert(id.as_str());
        }
    }
    if withheld.is_empty() {
        return Ok(());
    }
    for (job, texts) in &runtime.texts {
        if boundary
            .record_ids_spelled_in(texts)
            .iter()
            .any(|id| withheld.contains(id.as_str()))
        {
            pending.insert(job.clone());
        }
    }
    Ok(())
}

/// Step 1: each store's epoch now, and the change rows since the last
/// validation. `None` when a store's epoch is unknown. The sweep is full
/// when there is no validation, or when a store is not the one it
/// validated: its epoch went back, its generation differs (another file in
/// its place), or its change rows up to the validated epoch do (a backup
/// restored), since its change rows after that epoch then miss what
/// changed.
fn read_delta(stores: &Stores, mode: Mode) -> Result<Option<Delta>> {
    let previous = read_validated(&stores.data);
    let mut delta = Delta {
        epochs: Vec::new(),
        changes: Vec::new(),
        full: mode == Mode::Full || previous.is_none(),
        covered_before: previous
            .as_ref()
            .map(|v| v.jobs.iter().cloned().collect())
            .unwrap_or_default(),
        jobs: Vec::new(),
    };
    for (path, store) in [
        (&stores.datasets, Store::Registry),
        (&stores.models, Store::Models),
    ] {
        let conn = match store {
            Store::Registry => crate::datasets_db::open_read_only_at(path)?,
            Store::Models => crate::model_registry::open_read_only(path)?,
        };
        let (epoch, generation) = match &conn {
            None => (0, None),
            Some(conn) => {
                let Some(epoch) = super::schema::restriction_epoch(conn, store)? else {
                    tracing::warn!(
                        "custody sweep: {} has no restriction epoch (run `blut export \
                         migrate`); the sidecars hold",
                        path.display()
                    );
                    return Ok(None);
                };
                (epoch, super::schema::store_generation(conn)?)
            }
        };
        let history = |through: u64| -> Result<Option<String>> {
            conn.as_ref()
                .map(|conn| super::schema::change_history(conn, through))
                .transpose()
        };
        let before = previous
            .as_ref()
            .and_then(|v| v.epochs.iter().find(|e| e.path == *path));
        let same = match before {
            Some(before) => {
                before.epoch <= epoch
                    && before.generation == generation
                    && before.history == history(before.epoch)?
            }
            None => false,
        };
        match (before, &conn) {
            (Some(before), Some(conn)) if same => delta.changes.extend(
                super::schema::changes_since(conn, before.epoch)?
                    .into_iter()
                    .map(|change| (store, change)),
            ),
            _ if same => {}
            _ => delta.full = true,
        }
        delta.epochs.push(StoreEpoch {
            path: path.clone(),
            epoch,
            generation,
            history: history(epoch)?,
        });
    }
    Ok(Some(delta))
}

/// The `judged_env` rule of step 2 (§5.5): a name newly on the owner's
/// list, by `changes`, re-judges every Open job whose stage environment
/// held it (`base.env_names`, or what ingest or the prune mirrored of it
/// once the directory is pruned): the predicate withholds one whose
/// launch did not judge its value (§6.2 item 7). A job whose record cannot
/// be read, or a pruned one whose environment was never mirrored, is
/// re-judged too (the predicate withholds it). A name taken off the list
/// loosens nothing, and reaches no job.
fn env_check(
    stores: &Stores,
    lineage: &LineageDb,
    boundary: &ExportBoundary<'_>,
    open: &BTreeSet<String>,
    changes: &[(Store, Change)],
    pending: &mut BTreeSet<String>,
) -> Result<()> {
    let judged = boundary.judged_env();
    let added: BTreeSet<&str> = changes
        .iter()
        .filter(|(_, change)| change.table == "judged_env")
        .filter_map(|(_, change)| change.name.as_deref())
        .filter(|name| judged.contains(*name))
        .collect();
    if added.is_empty() {
        return Ok(());
    }
    let holds = |names: &[String]| names.iter().any(|name| added.contains(name.as_str()));
    for job in open {
        let dir = stores.jobs.join(job);
        let held = if crate::export::looks_like_job_id(job) && dir.is_dir() {
            match super::record::read_record(&dir) {
                Ok(Some(record)) => holds(&record.base.env_names),
                _ => true,
            }
        } else {
            match lineage.custody_env(job)? {
                Some(env) => holds(&env.held),
                None => true,
            }
        };
        if held {
            pending.insert(job.clone());
        }
    }
    Ok(())
}

/// The names of the stage environment the job in `dir` launched with
/// (`base.env_names`), and those whose values a launch or runtime gate
/// judged: what the predicate's environment rule needs (§6.2 item 7), and
/// what ingest and the prune mirror into the index for when the directory
/// is gone (`LineageDb::custody_env`).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct EnvNames {
    /// The stage environment's names.
    pub(crate) held: Vec<String>,
    /// The names whose values were judged, sorted.
    pub(crate) judged: Vec<String>,
}

/// The [`EnvNames`] of the job in `dir`. An error when its record, its
/// inputs or a runtime addition cannot be read.
pub(crate) fn env_names(dir: &Path) -> Result<EnvNames> {
    let record = super::record::read_record(dir)?
        .ok_or_else(|| TrainError::other(format!("{} holds no v2 record", dir.display())))?;
    Ok(EnvNames {
        judged: judged_env_names(dir, &record)?.into_iter().collect(),
        held: record.base.env_names,
    })
}

/// The names whose values the launch of `record` (in `dir`) or a runtime
/// gate judged: each input of origin `env`, launch or runtime.
pub(crate) fn judged_env_names(
    dir: &Path,
    record: &super::CustodyRecordV2,
) -> Result<BTreeSet<String>> {
    let inputs = super::record::read_inputs(dir, record)?;
    let runtime = super::record::read_runtime_inputs(dir)?;
    Ok(inputs
        .inputs
        .into_iter()
        .chain(runtime.into_iter().flat_map(|(_, _, file)| file.inputs))
        .filter_map(|entry| match entry.origin {
            super::Origin::Env { name } => Some(name),
            _ => None,
        })
        .collect())
}

/// Every string the custody inputs of the job in `dir` hold, its runtime
/// additions included, keys too, each as stored and, when it holds a
/// percent escape, decoded ([`decodings`]): what the name rule matches a
/// record's spellings in, one string at a time. An environment value is
/// not stored (§5.2), so it holds none. An error when the record, its
/// inputs or a runtime addition cannot be read.
pub(crate) fn input_strings(dir: &Path) -> Result<Vec<String>> {
    let record = super::record::read_record(dir)?
        .ok_or_else(|| TrainError::other(format!("{} holds no v2 record", dir.display())))?;
    let mut values: Vec<serde_json::Value> = super::record::read_inputs(dir, &record)?
        .inputs
        .into_iter()
        .map(|entry| entry.value)
        .collect();
    for (_, _, file) in super::record::read_runtime_inputs(dir)? {
        values.extend(file.inputs.into_iter().map(|entry| entry.value));
    }
    let mut out = Vec::new();
    let mut push = |text: &str| out.extend(decodings(text));
    let mut pending: Vec<&serde_json::Value> = values.iter().collect();
    while let Some(value) = pending.pop() {
        match value {
            serde_json::Value::String(text) => push(text),
            serde_json::Value::Array(items) => pending.extend(items),
            serde_json::Value::Object(map) => {
                for (key, item) in map {
                    push(key);
                    pending.push(item);
                }
            }
            serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {
            }
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// `text`, then `text` with each percent escape decoded, again until no
/// escape is left (at most four times: an escape of an escape is read
/// through too): the forms the name rule matches a spelling in. Unlike the
/// URL decoder, a `%` that begins no escape stays as written and bytes
/// that are not UTF-8 become U+FFFD, so a bad escape anywhere in a string
/// hides no name elsewhere in it (AL-P10).
pub(crate) fn decodings(text: &str) -> Vec<String> {
    let mut out = vec![text.to_string()];
    for _ in 0..4 {
        let last = out.last().map_or("", String::as_str);
        if !last.contains('%') {
            break;
        }
        let bytes = last.as_bytes();
        let mut decoded = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            let hex = bytes
                .get(i + 1..i + 3)
                .filter(|_| bytes[i] == b'%')
                .and_then(|hex| std::str::from_utf8(hex).ok())
                .filter(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()))
                .and_then(|hex| u8::from_str_radix(hex, 16).ok());
            match hex {
                Some(byte) => {
                    decoded.push(byte);
                    i += 3;
                }
                None => {
                    decoded.push(bytes[i]);
                    i += 1;
                }
            }
        }
        let decoded = String::from_utf8_lossy(&decoded).into_owned();
        if decoded == *last {
            break;
        }
        out.push(decoded);
    }
    out
}

/// The reads the runtime additions of the job in `dir` name
/// (`custody-inputs.d/`, §5.2), each at `<kind>-<n><leaf>/reads/<i>`. An
/// error when one cannot be read: a stray or unparsable file there
/// included.
pub(crate) fn runtime_reads(dir: &Path) -> Result<Vec<(String, super::Read)>> {
    let mut out = Vec::new();
    for (kind, seq, file) in super::record::read_runtime_inputs(dir)? {
        let stem = format!("{kind:?}").to_ascii_lowercase();
        for (leaf, class) in &file.leaves {
            if let super::LeafClass::Reads { reads } = class {
                for (i, read) in reads.iter().enumerate() {
                    out.push((format!("{stem}-{seq}{leaf}/reads/{i}"), read.clone()));
                }
            }
        }
    }
    Ok(out)
}

/// Step 3 for one job: append `Revoked` to its log, and mirror its
/// effective custody. A job whose directory is pruned is revoked in the
/// mirror only.
fn revoke(
    stores: &Stores,
    lineage: &LineageDb,
    job: &str,
    epoch: u64,
    reasons: &[Withholding],
) -> Result<()> {
    let dir = stores.jobs.join(job);
    if crate::export::looks_like_job_id(job) && dir.is_dir() {
        let reasons = reasons
            .iter()
            .map(|reason| Reason {
                code: reason.code,
                origin: None,
                pointer: reason.pointer.clone(),
            })
            .collect();
        super::record::append_log(
            &dir,
            &LogEntry::Revoked {
                at_unix: now_unix(),
                epoch,
                reasons,
            },
        )?;
    }
    lineage.set_custody_effective(job, VerdictWord::Restricted)
}

/// The stat fingerprint of each registry and model-registry file, and of
/// its `-wal` (§5.7): `None` for one that does not exist or is empty (an
/// empty `-wal` holds no frames: a read-only open makes one, and a
/// read-write close that wrote nothing removes it).
fn fingerprints(stores: &Stores) -> Vec<FileFingerprint> {
    let mut out = Vec::new();
    for db in [&stores.datasets, &stores.models] {
        let wal = PathBuf::from(format!("{}-wal", db.display()));
        for path in [db.clone(), wal] {
            let stat = std::fs::metadata(&path)
                .ok()
                .filter(|meta| meta.len() > 0)
                .map(|meta| crate::datasets_db::stat_identity(&meta));
            out.push(FileFingerprint { path, stat });
        }
    }
    out
}

/// The last validation the sweep wrote, when it reads.
fn read_validated(data: &Path) -> Option<CustodyValidated> {
    let text = std::fs::read_to_string(data.join(CUSTODY_VALIDATED)).ok()?;
    serde_json::from_str::<CustodyValidated>(&text)
        .ok()
        .filter(|v| v.schema == CUSTODY_VALIDATED_SCHEMA)
}

/// Step 4: write `custody-validated.json` by atomic rename, covering
/// `jobs`, unless a job tightened since the sweep began (`began`, the count
/// of tightenings it read first): what it judged may predate that
/// tightening, which marked the validation stale and must stay so until a
/// sweep that read it validates (R2.14). `false` when it did not write.
fn write_validated(
    stores: &Stores,
    began: u64,
    epochs: Vec<StoreEpoch>,
    files: Vec<FileFingerprint>,
    mut jobs: Vec<String>,
) -> Result<bool> {
    jobs.sort();
    jobs.dedup();
    let _lock = validation_lock(&stores.data)?;
    if tightenings(&stores.data) != began {
        return Ok(false);
    }
    store_validated(
        &stores.data,
        &CustodyValidated {
            schema: CUSTODY_VALIDATED_SCHEMA.to_string(),
            epochs,
            files,
            jobs,
            validated_unix: now_unix(),
        },
    )?;
    Ok(true)
}

/// The count of runtime tightenings `<data>/custody-tightenings` holds: 0
/// when there is none.
fn tightenings(data: &Path) -> u64 {
    std::fs::read_to_string(data.join(TIGHTENINGS))
        .ok()
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0)
}

/// Hold the lock a validation is written and marked stale under.
fn validation_lock(data: &Path) -> Result<crate::fslock::Guard> {
    std::fs::create_dir_all(data).map_err(|source| TrainError::Io {
        path: data.to_path_buf(),
        source,
    })?;
    let path = data.join(VALIDATION_LOCK);
    std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .and_then(crate::fslock::lock_exclusive)
        .map_err(|source| TrainError::Io { path, source })
}

/// Write `validated` as `custody-validated.json`, by atomic rename.
fn store_validated(data: &Path, validated: &CustodyValidated) -> Result<()> {
    std::fs::create_dir_all(data).map_err(|source| TrainError::Io {
        path: data.to_path_buf(),
        source,
    })?;
    let path = data.join(CUSTODY_VALIDATED);
    let tmp = data.join(format!(".{CUSTODY_VALIDATED}.{}.tmp", std::process::id()));
    let body = serde_json::to_vec_pretty(validated)?;
    std::fs::write(&tmp, body)
        .and_then(|()| std::fs::rename(&tmp, &path))
        .map_err(|source| TrainError::Io { path, source })
}

/// After a runtime gate tightened a job (§4.2, §9): what rests on it may
/// rest on restricted data now, and no store file changed to tell the
/// sidecars. The validation is made stale first (it keeps its epochs and
/// jobs, and names no store file, so every sidecar holds), then a quick
/// sweep re-judges what rests on the job and validates again. A sweep that
/// fails is logged: the sidecars hold until one validates.
pub(crate) fn after_tightening(stores: &Stores, job: &str) {
    if let Err(error) = mark_stale(stores) {
        tracing::warn!("custody: mark the validation stale after {job} tightened: {error}");
    }
    if let Err(error) = sweep(stores, Mode::Quick) {
        tracing::warn!(
            "custody sweep after {job} tightened: {error}; the sidecars hold until `blut export \
             sweep` validates the stores"
        );
    }
}

/// Mark the validation stale after a runtime tightening: under the
/// validation's lock, count the tightening, so a sweep that began before
/// it does not validate (R2.14), and clear the validation's files, so
/// every sidecar holds.
pub(crate) fn mark_stale(stores: &Stores) -> Result<()> {
    mark_stale_in(&stores.data)
}

/// [`mark_stale`] for the stores whose data directory is `data`: all it
/// writes lies there.
pub(crate) fn mark_stale_in(data: &Path) -> Result<()> {
    let _lock = validation_lock(data)?;
    let path = data.join(TIGHTENINGS);
    let tmp = data.join(format!(".{TIGHTENINGS}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, (tightenings(data) + 1).to_string())
        .and_then(|()| std::fs::rename(&tmp, &path))
        .map_err(|source| TrainError::Io { path, source })?;
    if let Some(mut validated) = read_validated(data)
        && !validated.files.is_empty()
    {
        validated.files.clear();
        store_validated(data, &validated)?;
    }
    Ok(())
}

/// After a registry or model-registry write blut makes on `conn` (§9: in
/// the same command): a quick sweep of the stores that database belongs to.
/// A database that is not a store's (a test's scratch file) is left alone.
/// A sweep that fails is logged: the write stands, and the sidecars hold
/// until a sweep validates it.
pub(crate) fn after_write(conn: &rusqlite::Connection) {
    let Some(db) = conn.path().filter(|p| !p.is_empty()).map(PathBuf::from) else {
        return;
    };
    let Some(stores) = stores_of(&db) else {
        return;
    };
    if let Err(error) = sweep(&stores, Mode::Quick) {
        tracing::warn!(
            "custody sweep after a write to {}: {error}; the sidecars hold until `blut export \
             sweep` validates the stores",
            db.display()
        );
    }
}

/// The stores the database file `db` is the registry or model registry
/// of: this host's, or those of the data directory it lies in.
fn stores_of(db: &Path) -> Option<Stores> {
    let canonical =
        |path: &Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let db = canonical(db);
    let holds =
        |stores: &Stores| canonical(&stores.datasets) == db || canonical(&stores.models) == db;
    if let Ok(host) = Stores::from_env()
        && holds(&host)
    {
        return Some(host);
    }
    let under = Stores::under(db.parent()?);
    holds(&under).then_some(under)
}

/// What `blut export migrate` did.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Migrated {
    /// The job directories whose `custody` word it rewrote to `restricted`.
    pub rewritten: Vec<String>,
    /// The first sweep.
    pub swept: Swept,
}

/// `blut export migrate` (§12): install the registry tables and triggers,
/// rewrite every legacy `custody` word to `restricted`, and write the first
/// `custody-validated.json`. Idempotent.
pub fn migrate(stores: &Stores) -> Result<Migrated> {
    if let Some(parent) = stores.datasets.parent() {
        std::fs::create_dir_all(parent).map_err(|source| TrainError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    // Opening each for writing installs its custody tables and triggers.
    drop(crate::datasets_db::open_at(&stores.datasets)?);
    drop(crate::model_registry::open_at(&stores.models)?);
    let mut migrated = Migrated::default();
    match std::fs::read_dir(&stores.jobs) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry.map_err(|source| TrainError::Io {
                    path: stores.jobs.clone(),
                    source,
                })?;
                let dir = entry.path();
                if !dir.is_dir() {
                    continue;
                }
                // A v2 job's word is `v2`, and its record says the rest.
                let word = dir.join(blut_types::trust::CUSTODY_MARKER);
                if !word.exists() || dir.join(super::CUSTODY_RECORD).exists() {
                    continue;
                }
                if crate::jobs::record_custody_at(&dir, blut_types::trust::DataClass::Restricted)? {
                    migrated
                        .rewritten
                        .push(entry.file_name().to_string_lossy().into_owned());
                }
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => {
            return Err(TrainError::Io {
                path: stores.jobs.clone(),
                source,
            });
        }
    }
    migrated.rewritten.sort();
    migrated.swept = sweep(stores, Mode::Full)?;
    Ok(migrated)
}

/// What `blut lineage reindex` runs after it indexes (§9, §12): the first
/// time, before any validation was written, [`migrate`]; after that a full
/// [`sweep`].
pub fn after_reindex(stores: &Stores) -> Result<Swept> {
    if stores.data.join(CUSTODY_VALIDATED).exists() {
        sweep(stores, Mode::Full)
    } else {
        migrate(stores).map(|migrated| migrated.swept)
    }
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Whether `custody-validated.json` records every store file as it is now:
/// what the sidecars check last (§9).
#[cfg(test)]
pub(crate) fn validation_is_fresh(stores: &Stores) -> bool {
    let Some(validated) = read_validated(&stores.data) else {
        return false;
    };
    !validated.files.is_empty()
        && validated.files.iter().all(|file| {
            let now: Option<super::StatIdentity> = std::fs::metadata(&file.path)
                .ok()
                .filter(|meta| meta.len() > 0)
                .map(|meta| crate::datasets_db::stat_identity(&meta));
            now == file.stat
        })
}

/// Steps 1 to 3 alone, as a sweep that crashed before it wrote the
/// validation would leave the stores.
#[cfg(test)]
pub(crate) fn revoke_without_validating(stores: &Stores) -> Result<Swept> {
    let mut swept = Swept::default();
    revoke_affected(stores, Mode::Quick, &mut swept)?;
    Ok(swept)
}
