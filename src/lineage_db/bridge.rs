// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export boundary's hash bridge (docs/EXPORT_BOUNDARY.md §2.4).
//!
//! Lineage names an artifact by its content id; the dataset registry names a
//! file by its plain SHA-256. Nothing tied the two, so the registry was only
//! ever asked about hashes it could not hold: a produced artifact that someone
//! registered as clinical was still exported. Ingest now records, beside each
//! content id, the SHA-256 of each of its files, and, beside each run, what it
//! read (pinned dataset digests, model hashes, run ids, absolute paths and
//! 64-hex argument leaves). [`crate::export::ExportBoundary`] asks the
//! registry about all of them.
//!
//! These tables are derived like the rest of the index: `lineage reindex`
//! rebuilds them from the job directories.

use std::path::Path;

use super::*;

/// The plain SHA-256 of one file of an artifact, by its path in the artifact.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDigestRow {
    /// The file's path in the artifact, `/`-separated.
    pub rel: String,
    /// Lowercase hex SHA-256 of the file's bytes.
    pub sha256: String,
}

impl FileDigestRow {
    pub fn new(rel: impl Into<String>, sha256: impl Into<String>) -> Self {
        Self {
            rel: rel.into(),
            sha256: sha256.into().to_ascii_lowercase(),
        }
    }
}

/// What kind of thing a run read.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadKind {
    /// The digest of a pinned `dataset://` binding (`manifest_sha256`).
    Pin,
    /// A model checkpoint hash a `model://` handle resolved to.
    Model,
    /// The job id of another run (a `run://` handle resolves to one).
    Run,
    /// An absolute path in the run's arguments.
    Path,
    /// A 64-hex argument leaf: a content id or a file SHA-256.
    Hex,
}

impl ReadKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pin => "pin",
            Self::Model => "model",
            Self::Run => "run",
            Self::Path => "path",
            Self::Hex => "hex",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        Some(match raw {
            "pin" => Self::Pin,
            "model" => Self::Model,
            "run" => Self::Run,
            "path" => Self::Path,
            "hex" => Self::Hex,
            _ => return None,
        })
    }
}

/// One thing a run read.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RunRead {
    pub kind: ReadKind,
    pub value: String,
}

impl RunRead {
    pub fn new(kind: ReadKind, value: impl Into<String>) -> Self {
        let value = value.into();
        let value = match kind {
            ReadKind::Pin | ReadKind::Model | ReadKind::Hex => value.to_ascii_lowercase(),
            ReadKind::Run | ReadKind::Path => value,
        };
        Self { kind, value }
    }
}

/// What the index knows about a run's scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RunScanRow {
    /// Its reads were scanned from its job directory.
    pub(crate) scanned: bool,
    /// Its job directory held a tenant marker when it was scanned.
    pub(crate) tenant_marked: bool,
}

impl LineageDb {
    /// Record the files of the artifact `content_hash` by their plain SHA-256,
    /// and that its file list is known (an empty `files` says it has none).
    /// Idempotent.
    pub fn record_artifact_digests(
        &self,
        content_hash: &str,
        files: &[FileDigestRow],
    ) -> Result<()> {
        let hash = content_hash.to_ascii_lowercase();
        let tx = rusqlite::Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)
            .map_err(|e| TrainError::other(format!("record digests: begin: {e}")))?;
        for file in files {
            tx.execute(
                "INSERT OR REPLACE INTO artifact_digests (content_hash, rel, file_sha256)
                 VALUES (?1, ?2, ?3)",
                params![hash, file.rel, file.sha256.to_ascii_lowercase()],
            )
            .map_err(|e| TrainError::other(format!("record digest: {e}")))?;
        }
        tx.execute(
            "INSERT OR IGNORE INTO artifact_digests_known (content_hash) VALUES (?1)",
            params![hash],
        )
        .map_err(|e| TrainError::other(format!("record digests known: {e}")))?;
        tx.commit()
            .map_err(|e| TrainError::other(format!("record digests: commit: {e}")))
    }

    /// Record what the run `job_id` read, replacing an earlier scan.
    /// `tenant_marked` says its job directory held a tenant marker.
    pub fn record_run_scan(
        &self,
        job_id: &str,
        tenant_marked: bool,
        reads: &[RunRead],
    ) -> Result<()> {
        let tx = rusqlite::Transaction::new_unchecked(&self.conn, TransactionBehavior::Immediate)
            .map_err(|e| TrainError::other(format!("record run scan: begin: {e}")))?;
        tx.execute("DELETE FROM run_reads WHERE job_id = ?1", params![job_id])
            .map_err(|e| TrainError::other(format!("clear run reads: {e}")))?;
        for read in reads {
            tx.execute(
                "INSERT OR IGNORE INTO run_reads (job_id, kind, value) VALUES (?1, ?2, ?3)",
                params![job_id, read.kind.as_str(), read.value],
            )
            .map_err(|e| TrainError::other(format!("record run read: {e}")))?;
        }
        tx.execute(
            "INSERT INTO run_custody (job_id, scanned, tenant_marked, data_class)
             VALUES (?1, 1, ?2, NULL)
             ON CONFLICT(job_id) DO UPDATE SET scanned = 1, tenant_marked = excluded.tenant_marked",
            params![job_id, tenant_marked],
        )
        .map_err(|e| TrainError::other(format!("record run custody: {e}")))?;
        tx.commit()
            .map_err(|e| TrainError::other(format!("record run scan: commit: {e}")))
    }

    /// Whether the bridge tables exist. A db only ever opened read-only by
    /// an older binary's writer may lack them; then nothing was scanned.
    pub(crate) fn bridge_present(&self) -> Result<bool> {
        for table in [
            "artifact_digests",
            "artifact_digests_known",
            "run_custody",
            "run_reads",
        ] {
            let exists: bool = self
                .conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
                    params![table],
                    |r| r.get(0),
                )
                .map_err(|e| TrainError::other(format!("look up table {table}: {e}")))?;
            if !exists {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The file SHA-256s of `content_hash`, or `None` when its file list is
    /// not known. Needs [`bridge_present`](Self::bridge_present).
    pub(crate) fn file_digests(&self, content_hash: &str) -> Result<Option<Vec<String>>> {
        let hash = content_hash.to_ascii_lowercase();
        let known: bool = self
            .conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM artifact_digests_known WHERE content_hash = ?1)",
            )
            .and_then(|mut stmt| stmt.query_row(params![hash], |r| r.get(0)))
            .map_err(|e| TrainError::other(format!("digests known: {e}")))?;
        if !known {
            return Ok(None);
        }
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT DISTINCT lower(file_sha256) FROM artifact_digests WHERE content_hash = ?1",
            )
            .map_err(|e| TrainError::other(format!("digests prepare: {e}")))?;
        let rows = stmt
            .query_map(params![hash], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("digests query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map(Some)
            .map_err(|e| TrainError::other(format!("digests collect: {e}")))
    }

    /// Every content id one of whose files has the SHA-256 `file_sha256`.
    /// Distinct, sorted. Needs [`bridge_present`](Self::bridge_present).
    pub(crate) fn content_ids_holding(&self, file_sha256: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT DISTINCT lower(content_hash) FROM artifact_digests
                 WHERE file_sha256 = ?1 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("holders prepare: {e}")))?;
        let rows = stmt
            .query_map(params![file_sha256.to_ascii_lowercase()], |r| {
                r.get::<_, String>(0)
            })
            .map_err(|e| TrainError::other(format!("holders query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("holders collect: {e}")))
    }

    /// What the index knows about the scan of `job_id`: `None` when it was
    /// never scanned. Needs [`bridge_present`](Self::bridge_present).
    pub(crate) fn run_scan(&self, job_id: &str) -> Result<Option<RunScanRow>> {
        self.conn
            .prepare_cached("SELECT scanned, tenant_marked FROM run_custody WHERE job_id = ?1")
            .and_then(|mut stmt| {
                stmt.query_row(params![job_id], |r| {
                    Ok(RunScanRow {
                        scanned: r.get::<_, i64>(0)? != 0,
                        tenant_marked: r.get::<_, i64>(1)? != 0,
                    })
                })
                .optional()
            })
            .map_err(|e| TrainError::other(format!("run scan of {job_id}: {e}")))
    }

    /// The reads recorded for `job_id`. A kind this binary does not know is
    /// an error: it cannot be judged. Needs
    /// [`bridge_present`](Self::bridge_present).
    pub(crate) fn run_reads(&self, job_id: &str) -> Result<Vec<RunRead>> {
        let mut stmt = self
            .conn
            .prepare_cached("SELECT kind, value FROM run_reads WHERE job_id = ?1 ORDER BY 1, 2")
            .map_err(|e| TrainError::other(format!("reads prepare: {e}")))?;
        let rows = stmt
            .query_map(params![job_id], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })
            .map_err(|e| TrainError::other(format!("reads query: {e}")))?;
        let mut out = Vec::new();
        for row in rows {
            let (kind, value) = row.map_err(|e| TrainError::other(format!("reads row: {e}")))?;
            let kind = ReadKind::parse(&kind)
                .ok_or_else(|| TrainError::other(format!("unknown read kind '{kind}'")))?;
            out.push(RunRead::new(kind, value));
        }
        Ok(out)
    }

    /// Whether any indexed run read a pinned dataset. Needs
    /// [`bridge_present`](Self::bridge_present).
    pub(crate) fn any_pin_read(&self) -> Result<bool> {
        self.conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM run_reads WHERE kind = 'pin')",
                [],
                |r| r.get(0),
            )
            .map_err(|e| TrainError::other(format!("any pin read: {e}")))
    }

    /// Whether some artifact with a known file list holds a file with the
    /// SHA-256 `file_sha256`. Needs [`bridge_present`](Self::bridge_present).
    pub(crate) fn digest_attributed(&self, file_sha256: &str) -> Result<bool> {
        self.conn
            .prepare_cached("SELECT EXISTS(SELECT 1 FROM artifact_digests WHERE file_sha256 = ?1)")
            .and_then(|mut stmt| {
                stmt.query_row(params![file_sha256.to_ascii_lowercase()], |r| r.get(0))
            })
            .map_err(|e| TrainError::other(format!("digest attributed: {e}")))
    }

    /// Every artifact row holding `content_hash`, any job.
    pub(crate) fn artifact_rows(&self, content_hash: &str) -> Result<Vec<ArtifactRow>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT job_id, stage_idx, stage_name, content_hash, kind, schema_ver,
                        sidecar_path, produced_unix
                 FROM artifacts WHERE content_hash = ?1
                 ORDER BY reused ASC, produced_unix DESC",
            )
            .map_err(|e| TrainError::other(format!("artifact rows prepare: {e}")))?;
        let rows = stmt
            .query_map(params![content_hash.to_ascii_lowercase()], row_to_artifact)
            .map_err(|e| TrainError::other(format!("artifact rows query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("artifact rows collect: {e}")))
    }

    /// Every hash the index names whose first 8 characters, lowercase, occur
    /// anywhere in the lowercase hex run `hex`: of artifact rows, and of
    /// edge inputs and outputs. For the redaction of a hash, or of a prefix
    /// of one, wherever it stands in a hex run of running text: one scan
    /// per run, whatever its length.
    pub(crate) fn known_hashes_in(&self, hex: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT content_hash FROM artifacts
                 WHERE length(content_hash) >= 8
                   AND instr(?1, lower(substr(content_hash, 1, 8))) > 0
                 UNION
                 SELECT output_hash FROM lineage_edges
                 WHERE length(output_hash) >= 8
                   AND instr(?1, lower(substr(output_hash, 1, 8))) > 0
                 UNION
                 SELECT input_hash FROM lineage_edges
                 WHERE length(input_hash) >= 8
                   AND instr(?1, lower(substr(input_hash, 1, 8))) > 0
                 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("known hashes prepare: {e}")))?;
        let rows = stmt
            .query_map(params![hex.to_ascii_lowercase()], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("known hashes query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("known hashes collect: {e}")))
    }

    /// The distinct hashes that start with the lowercase hex `prefix`: of
    /// artifact rows and of edge outputs. Sorted.
    pub(crate) fn hashes_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        // `prefix` is hex (checked by the caller), so `LIKE` sees no `%`/`_`.
        let like = format!("{}%", prefix.to_ascii_lowercase());
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT content_hash FROM artifacts WHERE content_hash LIKE ?1
                 UNION
                 SELECT output_hash FROM lineage_edges WHERE output_hash LIKE ?1
                 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("prefix prepare: {e}")))?;
        let rows = stmt
            .query_map(params![like], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("prefix query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("prefix collect: {e}")))
    }

    /// The newest time an artifact row with `content_hash` was produced, for
    /// "the most recent" of several matches. A cache hit's row counts: an
    /// artifact this host holds only as cache hits (from the remote tier, or
    /// after its producer's directory was pruned and the index rebuilt) is
    /// still traced.
    pub(crate) fn newest_produced(&self, content_hash: &str) -> Result<Option<i64>> {
        self.conn
            .prepare_cached(
                "SELECT MAX(COALESCE(produced_unix, 0)) FROM artifacts
                 WHERE content_hash = ?1",
            )
            .and_then(|mut stmt| {
                stmt.query_row(params![content_hash.to_ascii_lowercase()], |r| {
                    r.get::<_, Option<i64>>(0)
                })
            })
            .map_err(|e| TrainError::other(format!("newest produced: {e}")))
    }
}

/// The files of an artifact's stage directory, each by its plain SHA-256:
/// how `lineage reindex` bridges a sidecar written before sidecars recorded
/// them. `None` when the directory holds nothing but the engine's own
/// records (a cache hit keeps its artifact in the cache), or cannot be read.
pub(crate) fn hash_stage_files(stage_dir: &Path) -> Option<Vec<FileDigestRow>> {
    const OWN: [&str; 3] = [
        "output.metadata.json",
        "cache-proof.json",
        ".lamu-meta.json",
    ];
    let mut out = Vec::new();
    let mut pending = vec![stage_dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let entries = std::fs::read_dir(&dir).ok()?;
        for entry in entries {
            let entry = entry.ok()?;
            let path = entry.path();
            let kind = entry.file_type().ok()?;
            if kind.is_dir() {
                pending.push(path);
                continue;
            }
            if !kind.is_file() {
                continue;
            }
            let rel = path
                .strip_prefix(stage_dir)
                .ok()?
                .to_string_lossy()
                .replace('\\', "/");
            if OWN.contains(&rel.as_str()) {
                continue;
            }
            let sha = crate::datasets_db::compute_file_sha256(&path).ok()?;
            out.push(FileDigestRow::new(rel, sha));
        }
    }
    if out.is_empty() {
        return None;
    }
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    Some(out)
}

/// Whether `value` looks like a job id (`YYYYMMDD-HHMMSS-NNNNNNNNN`).
pub(crate) fn is_job_id(value: &str) -> bool {
    let bytes = value.as_bytes();
    bytes.len() == 25
        && bytes.iter().enumerate().all(|(i, b)| match i {
            8 | 15 => *b == b'-',
            _ => b.is_ascii_digit(),
        })
}

/// Whether `value` is 64 hex characters, either case.
pub(crate) fn is_hex64(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Whether `c` ends an absolute path inside running text.
fn ends_path(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '"' | '\''
                | '`'
                | ','
                | ';'
                | ':'
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | '<'
                | '>'
                | '|'
                | '='
        )
}

/// The byte ranges of the absolute paths inside `text`: a `/` at the start,
/// or after a delimiter (`=`, `:`, a quote, a bracket, white space, ...),
/// followed by a character that is neither `/` nor a delimiter, up to the
/// next delimiter. `--data=/srv/x.edf` holds `/srv/x.edf`; `km/h`, `a / b`
/// and the `//host` of a URL hold none. Trailing `.` and `,` are not part
/// of a path.
pub(crate) fn paths_in(text: &str) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut prev: Option<char> = None;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let starts = c == '/'
            && prev.is_none_or(ends_path)
            && chars
                .peek()
                .is_some_and(|&(_, next)| next != '/' && !ends_path(next));
        if !starts {
            prev = Some(c);
            continue;
        }
        let mut end = text.len();
        let mut last = c;
        while let Some(&(i, next)) = chars.peek() {
            if ends_path(next) {
                end = i;
                break;
            }
            last = next;
            chars.next();
        }
        let path = text[at..end].trim_end_matches(['.', ',']);
        if path.len() > 1 {
            out.push(at..at + path.len());
        }
        prev = Some(last);
    }
    out
}

/// The tokens of `text` an identifier can be: runs of ASCII letters, digits
/// and `_`, `-`, `.`.
pub(crate) fn tokens(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')))
        .filter(|t| !t.is_empty())
}

/// The reads one string of a run's arguments names: a job id, a `run://`
/// handle, a 64-hex value (a content id or a file SHA-256), and every
/// absolute path, the whole string or inside it (`--data=/srv/x.edf`).
fn reads_in_text(text: &str, out: &mut Vec<RunRead>) {
    let text = text.trim();
    if let Some(job) = text.strip_prefix("run://")
        && is_job_id(job)
    {
        out.push(RunRead::new(ReadKind::Run, job));
    }
    for token in tokens(text) {
        for part in token.split(['.', '_']) {
            if is_job_id(part) {
                out.push(RunRead::new(ReadKind::Run, part));
            }
        }
        for run in token.split(|c: char| !c.is_ascii_hexdigit()) {
            if is_hex64(run) {
                out.push(RunRead::new(ReadKind::Hex, run));
            }
        }
    }
    for range in paths_in(text) {
        out.push(RunRead::new(ReadKind::Path, &text[range]));
    }
}

/// The reads in a run's arguments: the job ids, `run://` handles, absolute
/// paths and 64-hex values of `args`, wherever they are nested, in values
/// and in object keys, whole or inside a longer string.
pub(crate) fn reads_in_args(args: &serde_json::Value, out: &mut Vec<RunRead>) {
    let mut pending = vec![args];
    while let Some(value) = pending.pop() {
        match value {
            serde_json::Value::Object(object) => {
                for (key, value) in object {
                    reads_in_text(key, out);
                    pending.push(value);
                }
            }
            serde_json::Value::Array(values) => pending.extend(values),
            serde_json::Value::String(text) => reads_in_text(text, out),
            _ => {}
        }
    }
}

/// Whether `args` names a registry handle (`dataset://`, `model://`) in a
/// value or a key: what it resolved to is recorded only in the job
/// directory's `recipe.json`.
pub(crate) fn names_registry_handle(args: &serde_json::Value) -> bool {
    let named = |text: &str| text.contains("dataset://") || text.contains("model://");
    let mut pending = vec![args];
    while let Some(value) = pending.pop() {
        match value {
            serde_json::Value::Object(object) => {
                for (key, value) in object {
                    if named(key) {
                        return true;
                    }
                    pending.push(value);
                }
            }
            serde_json::Value::Array(values) => pending.extend(values),
            serde_json::Value::String(text) if named(text) => return true,
            _ => {}
        }
    }
    false
}

/// What the run in `job_dir` read: its `recipe.json` (resolved dataset pins
/// and model hashes, and its source and compiled args) and its `args.json`.
/// `None` when a record that exists cannot be read or parsed: a run whose
/// reads are unknown cannot be judged clean.
pub(crate) fn scan_job_reads(job_dir: &Path) -> Option<Vec<RunRead>> {
    let read_json = |name: &str| -> Option<Option<serde_json::Value>> {
        match std::fs::read(job_dir.join(name)) {
            Ok(body) => serde_json::from_slice(&body).ok().map(Some),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(None),
            Err(_) => None,
        }
    };
    let mut reads = Vec::new();
    if let Some(marker) = read_json("recipe.json")? {
        let handles = marker.get("resolved_handles");
        let list = |key: &str| {
            handles
                .and_then(|h| h.get(key))
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default()
        };
        for dataset in list("datasets") {
            if let Some(sha) = dataset.get("manifest_sha256").and_then(|v| v.as_str()) {
                reads.push(RunRead::new(ReadKind::Pin, sha));
            }
            if let Some(path) = dataset.get("source_path").and_then(|v| v.as_str()) {
                reads.push(RunRead::new(ReadKind::Path, path));
            }
        }
        for model in list("models") {
            if let Some(hash) = model.get("hash").and_then(|v| v.as_str()) {
                reads.push(RunRead::new(ReadKind::Model, hash));
            }
        }
        for key in ["args", "source_args"] {
            if let Some(args) = marker.get(key) {
                reads_in_args(args, &mut reads);
            }
        }
    }
    if let Some(args) = read_json("args.json")? {
        reads_in_args(&args, &mut reads);
    }
    reads.sort();
    reads.dedup();
    Some(reads)
}
