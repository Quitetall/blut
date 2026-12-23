// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The rule (docs/EXPORT_BOUNDARY.md §2.3).
//!
//! A hash has two judgements. `name_ok`: an export may name it. Its
//! `content` is restricted data: a run that reads it is tainted. They differ
//! for bytes an open run and a clinical run both produced: withheld by name,
//! but reproducible from open data, so they taint nothing downstream.
//!
//! The bytes `H` (a content id) are restricted data when a registry record
//! of any of `B(H)` (H itself, the SHA-256 of each of its files, the
//! records at its artifact paths) has restricted metadata, or when `H` has
//! producers and none of them is clean. `H` is withheld when its bytes are
//! restricted data, when some producer is not clean, when a binding of any
//! of `B(H)` is restricted, when the model registry holds it under a
//! restricted tenant, or when its file list is unknown while the registry
//! withholds a record no artifact accounts for.
//!
//! A run is clean when every tenant source agrees on one tenant that parses,
//! is canonical and is not restricted (J1), its arguments carry no
//! restriction marker (J2), the launch custody its job directory records is
//! not Restricted (J3), its reads are known (J4), none of them is
//! restricted data (J5), and none of its edge inputs is (J6).

use std::path::{Component, Path, PathBuf};

use super::snapshot::canonical;
use super::{ExportBoundary, HashVerdict, refused, safe_job_component};
use crate::datasets_db::DatasetRecord;
use crate::error::Result;
use crate::lineage_db::bridge::{ReadKind, RunRead};
use crate::tenant::Tenant;

/// Whether a bare tenant label may leave the box: empty (the flat default
/// namespace), or one that parses, is canonical and is not restricted. A
/// non-canonical or unparseable label is restricted (fail closed).
pub(crate) fn tenant_label_internal(label: &str) -> bool {
    if label.is_empty() {
        return true;
    }
    match Tenant::parse(label) {
        Some(tenant) => tenant.to_string() == label && !tenant.is_restricted(),
        None => false,
    }
}

/// Whether recipe arguments carry a restriction marker anywhere, at any
/// depth, failing closed: an object (keys in any case) with
///
/// - `restricted` or `clinical` set to anything but `false` (`null`, a
///   string or a number cannot say "not restricted");
/// - a `tenant` that is not a string (`null` included), does not parse, or
///   is restricted;
/// - a `data_class`, `security_class` or `access_class` of `restricted`,
///   `clinical` or `phi` (any case), or one that is not a word at all (a
///   list is marked when an entry is; `null` is no class);
/// - a `classification` that is such a word, or a list holding one. A
///   `classification` that is not a word or a list of words is an ML
///   setting (`{"classification": true}`, a model head's config), not a
///   data class: its members are judged like any other object's.
///
/// The one marker rule: a registry record's metadata (and so whether its
/// bytes may be pinned into a tenant or resolved off the box), a partition
/// cell's args and the export boundary's argument markers (J2) all ask it.
pub fn args_marked(args: &serde_json::Value) -> bool {
    let mut pending = vec![args];
    while let Some(value) = pending.pop() {
        match value {
            serde_json::Value::Object(object) => {
                if object_marked(object) {
                    return true;
                }
                pending.extend(object.values());
            }
            serde_json::Value::Array(values) => pending.extend(values),
            _ => {}
        }
    }
    false
}

/// Whether one object's own members mark it restricted ([`args_marked`]).
fn object_marked(object: &serde_json::Map<String, serde_json::Value>) -> bool {
    fn restricted_word(class: &str) -> bool {
        matches!(
            class.trim().to_ascii_lowercase().as_str(),
            "restricted" | "clinical" | "phi"
        )
    }
    fn class_marked(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Null => false,
            serde_json::Value::String(class) => restricted_word(class),
            serde_json::Value::Array(classes) => classes.iter().any(class_marked),
            _ => true,
        }
    }
    fn classification_marked(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::String(class) => restricted_word(class),
            serde_json::Value::Array(classes) => classes
                .iter()
                .any(|class| class.as_str().is_some_and(restricted_word)),
            _ => false,
        }
    }
    object.iter().any(
        |(key, value)| match key.trim().to_ascii_lowercase().as_str() {
            "restricted" | "clinical" => !matches!(value, serde_json::Value::Bool(false)),
            "tenant" => match value {
                serde_json::Value::String(tag) => {
                    Tenant::parse(tag).is_none_or(|tenant| tenant.is_restricted())
                }
                _ => true,
            },
            "data_class" | "security_class" | "access_class" => class_marked(value),
            "classification" => classification_marked(value),
            _ => false,
        },
    )
}

/// `hash` as the boundary keys it: trimmed, without a `sha256:` prefix
/// (experiment and model records spell content ids so), lowercase.
pub(crate) fn normal_hash(hash: &str) -> String {
    let hash = hash.trim();
    let bare = match hash.get(..7) {
        Some(prefix) if prefix.eq_ignore_ascii_case("sha256:") => &hash[7..],
        _ => hash,
    };
    bare.to_ascii_lowercase()
}

/// `path` with `.` and `..` folded away, lexically.
pub(super) fn lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// `path` with the symlinks of its longest existing ancestor resolved: a
/// path whose last components do not exist (an output not yet written, or a
/// read that runs on into the rest of its argument) is still judged where it
/// leads. At most 64 ancestors are tried.
pub(super) fn canonical_prefix(path: &Path) -> PathBuf {
    if let Ok(found) = std::fs::canonicalize(path) {
        return found;
    }
    let mut below = Vec::new();
    let mut at = path;
    for _ in 0..64 {
        let (Some(parent), Some(name)) = (at.parent(), at.file_name()) else {
            break;
        };
        below.push(name);
        if let Ok(mut found) = std::fs::canonicalize(parent) {
            found.extend(below.iter().rev());
            return found;
        }
        at = parent;
    }
    path.to_path_buf()
}

/// Whether a job id was minted before tenant markers were required.
pub(crate) fn minted_before_cutover(job: &str) -> bool {
    crate::lineage_db::bridge::is_job_id(job)
        && job
            .get(..15)
            .is_some_and(|stamp| stamp < super::TENANT_MARKER_CUTOVER)
}

impl ExportBoundary<'_> {
    /// The judgement of `hash`, memoized. A hash met again while it is still
    /// being judged is a cycle, which withholds.
    pub(crate) fn hash_verdict(&self, hash: &str) -> Result<HashVerdict> {
        let hash = normal_hash(hash);
        if let Some(verdict) = self.memo.borrow().hashes.get(&hash) {
            return Ok(*verdict);
        }
        if !self
            .memo
            .borrow_mut()
            .hashes_in_progress
            .insert(hash.clone())
        {
            return Ok(HashVerdict::WITHHELD);
        }
        let verdict = self.compute_hash(&hash);
        let mut memo = self.memo.borrow_mut();
        memo.hashes_in_progress.remove(&hash);
        let verdict = verdict?;
        memo.hashes.insert(hash, verdict);
        Ok(verdict)
    }

    /// The bytes of `hash` in the registry's domain: `hash` itself and the
    /// SHA-256 of each of its files (`None` when its file list is unknown).
    pub(super) fn bytes_of(&self, hash: &str) -> Result<(Vec<String>, Option<Vec<String>>)> {
        let digests = if self.bridge {
            self.lineage.file_digests(hash).map_err(refused)?
        } else {
            None
        };
        // Every file any scan recorded is a file of the artifact, its list
        // complete or not.
        let mut shas = vec![hash.to_string()];
        if self.bridge {
            shas.extend(self.lineage.recorded_file_digests(hash).map_err(refused)?);
        }
        shas.sort();
        shas.dedup();
        Ok((shas, digests))
    }

    /// The stage directories the artifact rows of `hash` were written to.
    fn artifact_dirs(&self, hash: &str) -> Result<Vec<PathBuf>> {
        Ok(self
            .lineage
            .artifact_rows(hash)
            .map_err(refused)?
            .into_iter()
            .filter_map(|row| row.sidecar_path)
            .filter_map(|sidecar| Path::new(&sidecar).parent().map(canonical))
            .collect())
    }

    /// What the registry says of the bytes of `hash`: whether a record of
    /// them has restricted metadata, and whether a binding of them is
    /// restricted. `digests` is the hash's file list, when known.
    fn registry_verdict(&self, hash: &str) -> Result<(bool, bool, Option<Vec<String>>)> {
        let (shas, digests) = self.bytes_of(hash)?;
        let dirs = self.artifact_dirs(hash)?;
        let mut content = shas.iter().any(|s| self.registry.metadata_restricted(s));
        let mut pinned = shas.iter().any(|s| self.registry.pin_restricted(s));
        for dir in &dirs {
            for record in self.registry.records_inside(dir) {
                content |= record.restricted;
                pinned |= self.registry.pin_restricted(&record.record.sha256);
            }
        }
        Ok((content, pinned, digests))
    }

    /// Whether the bytes `hash`, read by the run `reader`, are restricted
    /// data. A run reads its own outputs (one stage's output is the next
    /// stage's input): those are judged by the registry alone, since what
    /// they were made from is the run's other reads, judged already. Asking
    /// whether the run is clean while judging it would be a cycle.
    fn read_content_restricted(&self, hash: &str, reader: Option<&str>) -> Result<bool> {
        if let Some(reader) = reader
            && self
                .lineage
                .producers_of(hash)
                .map_err(refused)?
                .iter()
                .any(|p| p == reader)
        {
            return Ok(self.registry_verdict(hash)?.0);
        }
        Ok(self.hash_verdict(hash)?.content_restricted)
    }

    fn compute_hash(&self, hash: &str) -> Result<HashVerdict> {
        let producers = self.lineage.producers_of(hash).map_err(refused)?;
        // Every authority, every time: nothing below is skipped because an
        // earlier one already decided.
        let (mut content, pinned, digests) = self.registry_verdict(hash)?;
        let mut clean = 0usize;
        for job in &producers {
            if self.job_clean(job)? {
                clean += 1;
            }
        }
        let unclean = clean < producers.len();
        if !producers.is_empty() && clean == 0 {
            content = true;
        }
        let model_restricted = self
            .models
            .tenants_of(hash)
            .iter()
            .any(|tenant| !tenant_label_internal(tenant));
        // D2: a produced artifact whose files are unknown may be the bytes
        // of a restricted record nothing else accounts for.
        let unknown_bytes =
            !producers.is_empty() && digests.is_none() && self.unattributed_withheld()?;
        Ok(HashVerdict {
            name_ok: !(content || unclean || pinned || model_restricted || unknown_bytes),
            content_restricted: content,
        })
    }

    /// Whether the registry withholds a record whose bytes no artifact with
    /// a known file list holds (D2). Memoized.
    fn unattributed_withheld(&self) -> Result<bool> {
        if let Some(known) = self.memo.borrow().unattributed {
            return Ok(known);
        }
        let mut found = false;
        for sha in self.registry.withheld_shas() {
            if !self.bridge || !self.lineage.digest_attributed(&sha).map_err(refused)? {
                found = true;
                break;
            }
        }
        self.memo.borrow_mut().unattributed = Some(found);
        Ok(found)
    }

    /// Whether the run `job` is clean (module docs), memoized. A job met
    /// again while it is still being judged is a cycle, which is not clean.
    pub(crate) fn job_clean(&self, job: &str) -> Result<bool> {
        let job = job.trim();
        if let Some(clean) = self.memo.borrow().jobs.get(job) {
            return Ok(*clean);
        }
        if !self
            .memo
            .borrow_mut()
            .jobs_in_progress
            .insert(job.to_string())
        {
            return Ok(false);
        }
        let clean = self.compute_job(job);
        let mut memo = self.memo.borrow_mut();
        memo.jobs_in_progress.remove(job);
        let clean = clean?;
        memo.jobs.insert(job.to_string(), clean);
        Ok(clean)
    }

    /// The tenant of the job `job` when the boundary allows it: the one its
    /// records agree on. `None` for a job it withholds.
    pub(crate) fn allowed_job_tenant(&self, job: &str) -> Result<Option<String>> {
        if !self.job_clean(job)? {
            return Ok(None);
        }
        let run = self.lineage.get_run(job).map_err(refused)?;
        Ok(self
            .tenant_sources(job, run.as_ref().map(|r| r.tenant.as_str()))?
            .and_then(|sources| sources.into_iter().next()))
    }

    /// The job directory of `job`, when the id can name one and it exists.
    fn job_dir(&self, job: &str) -> Option<PathBuf> {
        let dir = self.jobs_dir.join(job);
        (safe_job_component(job) && dir.is_dir()).then_some(dir)
    }

    /// Every tenant the records of `job` name, or `None` when one cannot be
    /// read or a marker the job must carry is missing.
    fn tenant_sources(&self, job: &str, run_tenant: Option<&str>) -> Result<Option<Vec<String>>> {
        let mut sources = Vec::new();
        if let Some(tenant) = run_tenant {
            let tenant = if tenant.is_empty() { "default" } else { tenant };
            sources.push(tenant.to_string());
        }
        // A job minted before markers were required, whose directory has
        // none: ADR 0096 reads a missing marker as `default`, which counts
        // only when no other record names a tenant (D5).
        let mut legacy_default = false;
        if let Some(dir) = self.job_dir(job) {
            match std::fs::read_to_string(dir.join("tenant")) {
                Ok(body) => sources.push(body.trim_end_matches(['\n', '\r']).to_string()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if !minted_before_cutover(job) {
                        return Ok(None);
                    }
                    legacy_default = true;
                }
                Err(_) => return Ok(None),
            }
        }
        if let Some(tenant) = self.ledger_tenant(job)? {
            sources.push(if tenant.is_empty() {
                "default".into()
            } else {
                tenant
            });
        }
        if sources.is_empty() && legacy_default {
            sources.push("default".into());
        }
        Ok(Some(sources))
    }

    /// The tenant the run ledger's `RunStarted` of `job` names.
    fn ledger_tenant(&self, job: &str) -> Result<Option<String>> {
        if self.memo.borrow().ledger.is_none() {
            let mut tenants = std::collections::HashMap::new();
            let read = crate::run_ledger::RunLedger::at(&self.run_ledger)
                .read()
                .map_err(refused)?;
            for record in &read.records {
                if let crate::run_ledger::Record::RunStarted {
                    identity, tenant, ..
                } = record
                    && !identity.blut_job_id.is_empty()
                {
                    // Every attempt of one job must name the same tenant: a
                    // second, different one is kept as a disagreement.
                    let slot = tenants
                        .entry(identity.blut_job_id.clone())
                        .or_insert_with(|| tenant.clone());
                    if slot != tenant {
                        *slot = "\0disagree".to_string();
                    }
                }
            }
            self.memo.borrow_mut().ledger = Some(tenants);
        }
        Ok(self
            .memo
            .borrow()
            .ledger
            .as_ref()
            .and_then(|tenants| tenants.get(job).cloned()))
    }

    /// The argument records of `job`'s directory: `args.json`, the compiled
    /// and source args of `recipe.json`, and every argument the launch gave
    /// its stages ([`crate::jobs::LAUNCH_ARGS_FILE`]). `None` when one that
    /// exists cannot be read.
    fn job_dir_args(dir: &Path) -> Option<Vec<serde_json::Value>> {
        let mut out = Vec::new();
        for name in ["args.json", "recipe.json", crate::jobs::LAUNCH_ARGS_FILE] {
            match std::fs::read(dir.join(name)) {
                Ok(body) => {
                    let value: serde_json::Value = serde_json::from_slice(&body).ok()?;
                    if name == "recipe.json" {
                        for key in ["args", "source_args"] {
                            if let Some(args) = value.get(key) {
                                out.push(args.clone());
                            }
                        }
                    } else {
                        out.push(value);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(_) => return None,
            }
        }
        Some(out)
    }

    fn compute_job(&self, job: &str) -> Result<bool> {
        if job.is_empty() {
            return Ok(false);
        }
        let run = self.lineage.get_run(job).map_err(refused)?;
        let dir = self.job_dir(job);
        let scan = if self.bridge {
            self.lineage.run_scan(job).map_err(refused)?
        } else {
            None
        };
        // J1: a directory indexed with a tenant marker that has lost it.
        if let (Some(scan), Some(dir)) = (scan, &dir)
            && scan.tenant_marked
            && !dir.join("tenant").exists()
        {
            return Ok(false);
        }
        // J1: every tenant source agrees on one exportable tenant.
        let Some(sources) = self.tenant_sources(job, run.as_ref().map(|r| r.tenant.as_str()))?
        else {
            return Ok(false);
        };
        if sources.is_empty() || !sources.iter().all(|t| tenant_label_internal(t)) {
            return Ok(false);
        }
        if sources.windows(2).any(|pair| pair[0] != pair[1]) {
            return Ok(false);
        }
        // J2: no restriction marker in the arguments.
        if let Some(raw) = run.as_ref().and_then(|r| r.args_json.as_deref()) {
            match serde_json::from_str::<serde_json::Value>(raw) {
                Ok(args) if !args_marked(&args) => {}
                _ => return Ok(false),
            }
        }
        if let Some(dir) = &dir {
            match Self::job_dir_args(dir) {
                Some(all) if !all.iter().any(args_marked) => {}
                _ => return Ok(false),
            }
        }
        // J3: the launch custody its job directory records, when it records
        // one, is not Restricted: what the boundary judged at launch (the
        // sidecars obey it) an export does not contradict.
        if let Some(dir) = &dir {
            match std::fs::read_to_string(dir.join(blut_types::trust::CUSTODY_MARKER)) {
                Ok(text)
                    if blut_types::trust::DataClass::from_marker(&text)
                        != blut_types::trust::DataClass::Restricted => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                _ => return Ok(false),
            }
        }
        // J4: its reads are known: scanned at ingest by this scan, or
        // scanned now. An older scan's reads may be short
        // (`bridge::SCAN_VERSION`): the run is scanned again.
        let reads = match (scan, &dir, &run) {
            (Some(scan), _, _) if scan.current() => self.lineage.run_reads(job).map_err(refused)?,
            (_, Some(dir), _) => match crate::lineage_db::bridge::scan_job_reads(dir) {
                Some(reads) => reads,
                None => return Ok(false),
            },
            // A run minted before the cutover whose directory is gone (D5):
            // judged by the arguments the index recorded, with whatever an
            // older scan recorded of it.
            (scan, None, Some(run)) if minted_before_cutover(job) => {
                let Some(mut reads) = Self::legacy_reads(run) else {
                    return Ok(false);
                };
                if scan.is_some() {
                    reads.extend(self.lineage.run_reads(job).map_err(refused)?);
                }
                reads
            }
            _ => return Ok(false),
        };
        // J5: none of them is restricted data.
        for read in &reads {
            if self.read_restricted(read, Some(job))? {
                return Ok(false);
            }
        }
        // J6: no edge input it recorded is restricted data.
        for input in self.lineage.input_hashes_for_run(job).map_err(refused)? {
            if self.read_content_restricted(&input, Some(job))? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The reads of a run minted before the cutover whose directory is
    /// gone: the arguments the index recorded, a relative path in them by
    /// its tail (the folder it was launched from is gone with the
    /// directory). `None` (unknown, J4) with none recorded, with ones that
    /// do not parse, and with a registry handle among them: what it resolved
    /// to only the lost `recipe.json` named.
    fn legacy_reads(run: &crate::lineage_db::RunRow) -> Option<Vec<RunRead>> {
        let args: serde_json::Value = serde_json::from_str(run.args_json.as_deref()?).ok()?;
        if crate::lineage_db::bridge::names_registry_handle(&args) {
            return None;
        }
        let base = crate::lineage_db::bridge::PathBase {
            cwd: None,
            home: crate::lineage_db::bridge::PathBase::here().home,
        };
        crate::lineage_db::bridge::reads_in_args(&args, &base)
    }

    /// Whether one read taints the run `reader` that made it (`None`: a
    /// launch, which has no run yet).
    pub(super) fn read_restricted(&self, read: &RunRead, reader: Option<&str>) -> Result<bool> {
        Ok(match read.kind {
            // D3: a pin alone does not taint; the bytes' metadata does. With
            // no registry nothing can judge them (D6): the view is refused.
            ReadKind::Pin if !self.registry.present => {
                return Err(refused(
                    "a run read a pinned dataset, and the registry is missing",
                ));
            }
            ReadKind::Pin => self.registry.metadata_restricted(&read.value),
            ReadKind::Model | ReadKind::Hex => self.read_content_restricted(&read.value, reader)?,
            ReadKind::Run => reader != Some(read.value.as_str()) && !self.job_clean(&read.value)?,
            ReadKind::Path => self.path_restricted(Path::new(&read.value), reader)?,
            ReadKind::Relative => self
                .registry
                .records_holding(&read.value)
                .any(|r| r.restricted),
        })
    }

    /// Whether reading `path` reads restricted data: a registry record with
    /// restricted metadata at, inside or around it (also when the read runs
    /// on past its path into the rest of its argument), or a run that is not
    /// clean when it is in the job directories (the reader's own directory
    /// is judged by its other reads). Judged as written and with the
    /// symlinks of its longest existing ancestor resolved.
    fn path_restricted(&self, path: &Path, reader: Option<&str>) -> Result<bool> {
        let lexical = lexical(path);
        let canonical = canonical_prefix(&lexical);
        let forms = [lexical, canonical];
        if self
            .registry
            .records_near_path(&forms)
            .any(|r| r.restricted)
        {
            return Ok(true);
        }
        for form in &forms {
            if let Some(job) = self.owning_job(form)
                && reader != Some(job.as_str())
                && !self.job_clean(&job)?
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The reads the registry handle `handle` names when a launch in
    /// `tenant` resolves it, as `registry_args` does: a `dataset://` pin's
    /// bytes and their record's path, a `model://` or `model-path://`
    /// pointer's checkpoint. `None` when it names nothing in `tenant` (its
    /// reads are unknown).
    pub(super) fn handle_reads(&self, tenant: &str, handle: &str) -> Option<Vec<RunRead>> {
        if let Some((name, version)) = crate::dataset_registry::parse_dataset_uri(handle) {
            let (sha, record) = self.registry.binding(tenant, name, version)?;
            let mut reads = vec![
                RunRead::new(ReadKind::Pin, sha),
                RunRead::new(ReadKind::Hex, sha),
            ];
            if let Some(record) = record {
                reads.push(RunRead::new(ReadKind::Path, record.path.to_string_lossy()));
            }
            return Some(reads);
        }
        let (name, alias) = crate::model_registry::parse_model_uri(handle)
            .or_else(|| crate::model_registry::parse_model_path_uri(handle))?;
        let hash = self.models.pointer(tenant, name, alias)?;
        Some(vec![RunRead::new(ReadKind::Model, hash)])
    }

    /// The job whose directory `path` is in.
    fn owning_job(&self, path: &Path) -> Option<String> {
        let rel = path
            .strip_prefix(&self.jobs_dir)
            .or_else(|_| path.strip_prefix(&self.jobs_dir_given))
            .ok()?;
        match rel.components().next()? {
            Component::Normal(job) => job.to_str().map(str::to_string),
            _ => None,
        }
    }

    /// The content ids whose files or artifact directory hold `record`'s
    /// bytes or path (`path`: its path, canonical when it exists).
    pub(crate) fn content_ids_of(&self, record: &DatasetRecord) -> Result<Vec<String>> {
        let path = match self.registry.index_of(record) {
            Some(i) => self.registry.records[i].path.clone(),
            None => canonical(&record.source_path),
        };
        self.content_ids_at(record, &path)
    }

    fn content_ids_at(&self, record: &DatasetRecord, path: &Path) -> Result<Vec<String>> {
        let mut out = if self.bridge {
            self.lineage
                .content_ids_holding(&record.sha256)
                .map_err(refused)?
        } else {
            Vec::new()
        };
        if let Some(job) = self.owning_job(path)
            && let Ok(rel) = path
                .strip_prefix(self.jobs_dir.join(&job).join("stages"))
                .or_else(|_| path.strip_prefix(self.jobs_dir_given.join(&job).join("stages")))
            && let Some(Component::Normal(stage)) = rel.components().next()
            && let Some(idx) = stage
                .to_str()
                .and_then(|s| s.split('-').next())
                .and_then(|d| d.parse::<i64>().ok())
            && let Some(hash) = self.lineage.artifact_at(&job, idx).map_err(refused)?
        {
            out.push(hash);
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Whether an export may name `record` (rule of `Subject::Dataset`).
    pub(crate) fn dataset_allowed(&self, record: &DatasetRecord) -> Result<bool> {
        match self.registry.index_of(record) {
            Some(index) => self.record_allowed(index),
            None => self.judge_record(record, &canonical(&record.source_path), false),
        }
    }

    /// Whether an export may name the snapshot's record `index`, memoized.
    pub(super) fn record_allowed(&self, index: usize) -> Result<bool> {
        if let Some(allowed) = self.memo.borrow().records.get(&index) {
            return Ok(*allowed);
        }
        let entry = &self.registry.records[index];
        let allowed = self.judge_record(&entry.record, &entry.path, entry.restricted)?;
        self.memo.borrow_mut().records.insert(index, allowed);
        Ok(allowed)
    }

    fn judge_record(&self, record: &DatasetRecord, path: &Path, restricted: bool) -> Result<bool> {
        let sha = record.sha256.to_ascii_lowercase();
        let mut allowed = !restricted
            && !crate::dataset_registry::metadata_restricted(record.metadata.as_deref())
            && !self.registry.metadata_restricted(&sha)
            && !self.registry.pin_restricted(&sha);
        for cid in self.content_ids_at(record, path)? {
            allowed &= self.allows(super::Subject::Hash(&cid))?;
        }
        if let Some(job) = self.owning_job(path) {
            allowed &= self.job_clean(&job)?;
        }
        Ok(allowed)
    }

    /// Whether running text may not show the absolute path `raw`: it is, or
    /// lies inside, the path of a registry record an export withholds, or it
    /// lies in the job directory of a run that is not clean. Memoized.
    pub(super) fn path_withheld(&self, raw: &str) -> Result<bool> {
        if let Some(known) = self.memo.borrow().paths.get(raw) {
            return Ok(*known);
        }
        let lexical = lexical(Path::new(raw));
        let canonical = canonical(&lexical);
        let mut withheld = false;
        'candidates: for candidate in [&lexical, &canonical] {
            for ancestor in candidate.ancestors() {
                for &index in self.registry.records_at(ancestor) {
                    if !self.record_allowed(index)? {
                        withheld = true;
                        break 'candidates;
                    }
                }
            }
            if let Some(job) = self.owning_job(candidate)
                && !self.job_clean(&job)?
            {
                withheld = true;
                break;
            }
        }
        self.memo
            .borrow_mut()
            .paths
            .insert(raw.to_string(), withheld);
        Ok(withheld)
    }

    pub(crate) fn model_allowed(&self, tenant: &str, hash: &str) -> Result<bool> {
        // The registry must hold `hash` under exactly the tenant it is asked
        // about, and under nothing else.
        let registered = self.models.tenants_of(hash);
        let mine = !registered.is_empty() && registered.iter().all(|t| t == tenant);
        let tenant_ok = tenant_label_internal(tenant);
        let hash_ok = self.hash_verdict(hash)?.name_ok;
        Ok(tenant_ok && mine && hash_ok)
    }

    /// Every reason the boundary withholds `id`, for local diagnosis.
    pub(super) fn reasons(&self, id: &str) -> Result<Vec<String>> {
        let mut out = Vec::new();
        let id = id.trim();
        if crate::lineage_db::bridge::is_hex64(id) {
            let hash = id.to_ascii_lowercase();
            let verdict = self.hash_verdict(&hash)?;
            let (shas, digests) = self.bytes_of(&hash)?;
            for sha in &shas {
                for record in self.registry.records_with_sha(sha) {
                    if record.restricted {
                        out.push(format!(
                            "registry record '{}' holding {sha} is restricted",
                            record.record.name
                        ));
                    }
                }
                if self.registry.pin_restricted(sha) {
                    out.push(format!("a binding of {sha} is restricted"));
                }
            }
            for job in self.lineage.producers_of(&hash).map_err(refused)? {
                if !self.job_clean(&job)? {
                    out.push(format!("producer {job} is not clean"));
                }
            }
            for tenant in self.models.tenants_of(&hash) {
                if !tenant_label_internal(tenant) {
                    out.push(format!("the model registry holds it under '{tenant}'"));
                }
            }
            if digests.is_none() && self.unattributed_withheld()? {
                out.push(
                    "its files are unknown and the registry withholds unattributed bytes".into(),
                );
            }
            if verdict.content_restricted {
                out.push("its bytes are restricted data".into());
            }
            if out.is_empty() && !verdict.name_ok {
                out.push("withheld (a cycle in the index)".into());
            }
        } else if !self.job_clean(id)? {
            out.push(format!(
                "run {id} is not clean: its tenant, arguments, reads or inputs are restricted, \
                 or unknown"
            ));
        }
        Ok(out)
    }
}
