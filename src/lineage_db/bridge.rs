// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export boundary's hash bridge (docs/EXPORT_BOUNDARY.md §2.4).
//!
//! Lineage names an artifact by its content id; the dataset registry names a
//! file by its plain SHA-256. Nothing tied the two, so the registry was only
//! ever asked about hashes it could not hold: a produced artifact that someone
//! registered as clinical was still exported. Ingest now records, beside each
//! content id, the SHA-256 of each of its files, and, beside each run, what it
//! read (pinned dataset digests, model hashes, run ids, paths and 64-hex
//! argument leaves). [`crate::export::ExportBoundary`] asks the
//! registry about all of them.
//!
//! These tables are derived like the rest of the index: `lineage reindex`
//! rebuilds them from the job directories.

use std::path::{Path, PathBuf};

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
    /// A path the run's arguments name: absolute, or made absolute against
    /// the folder the run was launched from or the home folder (`~/`). It
    /// may run on past the path into the rest of its argument
    /// (`/srv/EEG Exports/rec.edf --epochs 3`): a path may hold a space or
    /// a delimiter, so where it ends is decided against the registry.
    Path,
    /// A 64-hex argument leaf: a content id or a file SHA-256.
    Hex,
    /// A path of two or more components relative to a folder the scan did
    /// not know (`ward/rec.edf`): judged by the registry records whose path
    /// ends with it.
    Relative,
}

impl ReadKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pin => "pin",
            Self::Model => "model",
            Self::Run => "run",
            Self::Path => "path",
            Self::Hex => "hex",
            Self::Relative => "relative",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        Some(match raw {
            "pin" => Self::Pin,
            "model" => Self::Model,
            "run" => Self::Run,
            "path" => Self::Path,
            "hex" => Self::Hex,
            "relative" => Self::Relative,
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
            ReadKind::Run | ReadKind::Path | ReadKind::Relative => value,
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

    /// Every hash the index names that starts with the lowercase hex
    /// `prefix`: of artifact rows, and of edge inputs and outputs. For the
    /// redaction of a hash prefix in running text.
    pub(crate) fn known_hashes_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        // `prefix` is hex (checked by the caller), so `LIKE` sees no `%`/`_`.
        let like = format!("{}%", prefix.to_ascii_lowercase());
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT content_hash FROM artifacts WHERE content_hash LIKE ?1
                 UNION
                 SELECT output_hash FROM lineage_edges WHERE output_hash LIKE ?1
                 UNION
                 SELECT input_hash FROM lineage_edges WHERE input_hash LIKE ?1
                 ORDER BY 1",
            )
            .map_err(|e| TrainError::other(format!("known prefix prepare: {e}")))?;
        let rows = stmt
            .query_map(params![like], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("known prefix query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("known prefix collect: {e}")))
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
/// them. `None` (the files are unknown) when the directory holds nothing but
/// the engine's own records (a cache hit keeps its artifact in the cache),
/// cannot be read, or holds an entry whose bytes cannot be hashed as a file:
/// a symlink is hashed as the regular file it names, and one that names a
/// folder or nothing, or a FIFO, socket or device, leaves the list unknown
/// rather than short.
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
            let rel = path
                .strip_prefix(stage_dir)
                .ok()?
                .to_string_lossy()
                .replace('\\', "/");
            if OWN.contains(&rel.as_str()) {
                continue;
            }
            let regular = if kind.is_symlink() {
                std::fs::metadata(&path).ok()?.is_file()
            } else {
                kind.is_file()
            };
            if !regular {
                return None;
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
pub(crate) fn ends_path(c: char) -> bool {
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

/// [`ends_path`] of one byte of UTF-8 text: only an ASCII byte is one.
pub(crate) fn ends_path_byte(b: u8) -> bool {
    b.is_ascii() && ends_path(char::from(b))
}

/// Whether `text` ends with the ASCII `suffix`, any case.
fn ends_with_ci(text: &str, suffix: &str) -> bool {
    text.len() >= suffix.len()
        && text.as_bytes()[text.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
}

/// Whether a word may start right after `before`: at the start of the text
/// or after a delimiter.
fn word_starts_after(before: &str) -> bool {
    before.chars().next_back().is_none_or(ends_path)
}

/// Whether the `/` that follows `before` starts an absolute path because of a
/// prefix that names one: `file://` or `file://localhost` (a file URL),
/// `@` (`@/args.txt`) or a glued short flag (`-i/srv/x.edf`), each at the
/// start of a word.
fn prefixed_path_start(before: &str) -> bool {
    for prefix in ["file://", "file://localhost"] {
        if ends_with_ci(before, prefix) {
            return word_starts_after(&before[..before.len() - prefix.len()]);
        }
    }
    let bytes = before.as_bytes();
    match bytes {
        [.., b'@'] => word_starts_after(&before[..before.len() - 1]),
        [.., b'-', flag] if flag.is_ascii_alphabetic() => {
            word_starts_after(&before[..before.len() - 2])
        }
        _ => false,
    }
}

/// The byte ranges of the absolute paths inside `text`: a `/` at the start
/// of a word (the start of the text, or after a delimiter: `=`, `:`, a
/// quote, a bracket, white space, ...), after a run of slashes that starts a
/// word other than after `:` (`//srv/x` is `/srv/x`), after `file://` or
/// `file://localhost`, after `@`, or after a glued short flag (`-i/srv/x`),
/// followed by a character that is neither `/` nor a delimiter, up to the
/// next delimiter. `--data=/srv/x.edf` holds `/srv/x.edf`; `km/h`, `a / b`
/// and the `//host` of a URL hold none. Trailing `.` and `,` are not part of
/// a path.
pub(crate) fn paths_in(text: &str) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut prev: Option<char> = None;
    // Whether the run of slashes being read started a word (not after `:`).
    let mut slash_run_starts_word = false;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        if c != '/' {
            prev = Some(c);
            continue;
        }
        if prev != Some('/') {
            slash_run_starts_word = prev.is_none_or(|p| ends_path(p) && p != ':');
        }
        let starts = chars
            .peek()
            .is_some_and(|&(_, next)| next != '/' && !ends_path(next))
            && (prev.is_none_or(ends_path)
                || (prev == Some('/') && slash_run_starts_word)
                || prefixed_path_start(&text[..at]));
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

/// No path is longer than this (Linux `PATH_MAX`): a read that runs on from
/// a path into the rest of its argument keeps at most this much of it.
const MAX_PATH_BYTES: usize = 4096;
/// The most reads one scan records, and the most bytes they hold. Past
/// either, what the run read is unknown, which is never clean (fail closed):
/// a scan is bounded however its arguments are written.
const MAX_READS: usize = 65_536;
const MAX_READ_BYTES: usize = 16 << 20;

/// Where a run's relative paths resolve: the folder it was launched from,
/// and the home folder `~/` names. Either may be unknown: a path relative to
/// an unknown folder is judged by the registry records whose path ends with
/// it ([`ReadKind::Relative`]), when it has two or more components.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PathBase {
    pub(crate) cwd: Option<PathBuf>,
    pub(crate) home: Option<PathBuf>,
}

impl PathBase {
    /// This process's: its working folder and `$HOME`, each when absolute.
    pub(crate) fn here() -> Self {
        Self {
            cwd: std::env::current_dir().ok().filter(|p| p.is_absolute()),
            home: std::env::var_os("HOME")
                .map(PathBuf::from)
                .filter(|p| p.is_absolute()),
        }
    }
}

/// One scan of a run's arguments, bounded ([`MAX_READS`]).
struct Scan<'b> {
    base: &'b PathBase,
    reads: Vec<RunRead>,
    bytes: usize,
    over: bool,
}

impl<'b> Scan<'b> {
    fn new(base: &'b PathBase) -> Self {
        Self {
            base,
            reads: Vec::new(),
            bytes: 0,
            over: false,
        }
    }

    fn push(&mut self, kind: ReadKind, value: impl Into<String>) {
        if self.over {
            return;
        }
        let read = RunRead::new(kind, value);
        self.bytes += read.value.len();
        self.reads.push(read);
        self.over = self.reads.len() > MAX_READS || self.bytes > MAX_READ_BYTES;
    }

    /// An absolute path; from a file URL, also percent-decoded.
    fn absolute(&mut self, raw: &str, file_url: bool) {
        if file_url
            && raw.contains('%')
            && let Some(decoded) = percent_decoded(raw)
        {
            self.push(ReadKind::Path, decoded);
        }
        self.push(ReadKind::Path, raw);
    }

    /// A path relative to `base` (the launch folder, or the home folder for
    /// `~/`): made absolute when `base` is known, else judged by its tail.
    fn relative_to(&mut self, base: Option<PathBuf>, raw: &str) {
        match base {
            Some(base) => self.push(ReadKind::Path, base.join(raw).to_string_lossy()),
            None => {
                if let Some(tail) = relative_tail(raw) {
                    self.push(ReadKind::Relative, tail);
                }
            }
        }
    }

    /// The reads one string of a run's arguments names: a job id, a
    /// `run://` handle, a 64-hex value (a content id or a file SHA-256), and
    /// every path, the whole string or inside it (`--data=/srv/x.edf`,
    /// `file:///srv/x.edf`, `-i/srv/x.edf`, `~/x.edf`, `./x.edf`,
    /// `data/x.edf`). A path is recorded cut at its first delimiter and, when
    /// its text runs on, also with the rest of its text, since a path may
    /// hold a space or a delimiter (`/srv/EEG Exports/Patient 001/rec.edf`).
    fn text(&mut self, text: &str) {
        if self.over {
            return;
        }
        let text = text.trim();
        if let Some(job) = text.strip_prefix("run://")
            && is_job_id(job)
        {
            self.push(ReadKind::Run, job);
        }
        for token in tokens(text) {
            for part in token.split(['.', '_']) {
                if is_job_id(part) {
                    self.push(ReadKind::Run, part);
                }
            }
            for run in token.split(|c: char| !c.is_ascii_hexdigit()) {
                if is_hex64(run) {
                    self.push(ReadKind::Hex, run);
                }
            }
        }
        for range in paths_in(text) {
            if self.over {
                return;
            }
            let file_url = ends_with_ci(&text[..range.start], "file://")
                || ends_with_ci(&text[..range.start], "file://localhost");
            self.absolute(&text[range.clone()], file_url);
            if range.end < text.len() {
                self.absolute(rest_of(text, range.start), file_url);
            }
        }
        self.words(text);
    }

    /// The home and relative paths that start a word of `text`.
    fn words(&mut self, text: &str) {
        let mut before: Option<char> = None;
        // The next `/` and `://` at or after the word being read, found once
        // each however many words there are.
        let mut next_slash = text.find('/');
        let mut next_scheme = text.find("://");
        for (at, c) in text.char_indices() {
            let starts = before.is_none_or(ends_path) && !ends_path(c);
            before = Some(c);
            if !starts {
                continue;
            }
            if self.over {
                return;
            }
            if next_slash.is_some_and(|i| i < at) {
                next_slash = text[at..].find('/').map(|i| at + i);
            }
            if next_scheme.is_some_and(|i| i < at) {
                next_scheme = text[at..].find("://").map(|i| at + i);
            }
            let rest = &text[at..];
            let word = &rest[..rest.find(ends_path).unwrap_or(rest.len())];
            if let Some(home) = rest.strip_prefix("~/") {
                let base = self.base.home.clone();
                let cut = &word[2..];
                if !cut.is_empty() {
                    self.relative_to(base.clone(), cut);
                }
                if word.len() < rest.len() {
                    self.relative_to(base, rest_of(home, 0));
                }
                continue;
            }
            if relative_like(word) {
                self.relative_to(self.base.cwd.clone(), word);
            }
            // The whole text, and a flag's value (`--data=…`), may be one
            // relative path with spaces or delimiters in it.
            let whole = at == 0 || text[..at].ends_with('=');
            if whole && word.len() < rest.len() && !word.starts_with(NOT_RELATIVE) {
                let span = rest_of(rest, 0);
                let end = at + span.len();
                if next_slash.is_some_and(|i| i < end) && !next_scheme.is_some_and(|i| i < end) {
                    self.relative_to(self.base.cwd.clone(), span);
                }
            }
        }
    }

    /// The reads in `args`, wherever they are nested, in values and in
    /// object keys.
    fn args(&mut self, args: &serde_json::Value) {
        let mut pending = vec![args];
        while let Some(value) = pending.pop() {
            if self.over {
                return;
            }
            match value {
                serde_json::Value::Object(object) => {
                    for (key, value) in object {
                        self.text(key);
                        pending.push(value);
                    }
                }
                serde_json::Value::Array(values) => pending.extend(values),
                serde_json::Value::String(text) => self.text(text),
                _ => {}
            }
        }
    }

    /// The reads, sorted and deduplicated; `None` past the bound.
    fn finish(mut self) -> Option<Vec<RunRead>> {
        if self.over {
            return None;
        }
        self.reads.sort();
        self.reads.dedup();
        Some(self.reads)
    }
}

/// `text` from byte `start` on, at most [`MAX_PATH_BYTES`] of it, without
/// trailing `.` or `,`.
fn rest_of(text: &str, start: usize) -> &str {
    let rest = &text[start..];
    let mut end = rest.len().min(MAX_PATH_BYTES);
    while !rest.is_char_boundary(end) {
        end -= 1;
    }
    rest[..end].trim_end_matches(['.', ','])
}

/// `raw` with its `%XX` escapes decoded; `None` when the result is not UTF-8.
fn percent_decoded(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| char::from(b).to_digit(16);
        if bytes[i] == b'%'
            && let (Some(hi), Some(lo)) = (
                bytes.get(i + 1).copied().and_then(hex),
                bytes.get(i + 2).copied().and_then(hex),
            )
        {
            out.push((hi * 16 + lo) as u8);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).ok()
}

/// How a word that is not a relative path starts: an absolute path, a home
/// path, a flag, an `@` file.
const NOT_RELATIVE: [char; 4] = ['/', '~', '-', '@'];

/// Whether a word of an argument reads as a relative path: `./x`, `../x`, a
/// word with a `/` in it (`ward/rec.edf`), or a file name with an extension
/// (`rec.edf`); not a URL, a flag, a number, a job id or a hash.
fn relative_like(word: &str) -> bool {
    if word.is_empty()
        || word.starts_with(NOT_RELATIVE)
        || word.contains("://")
        || is_job_id(word)
        || is_hex64(word)
    {
        return false;
    }
    if word.contains('/') {
        return true;
    }
    // A file name: a stem, a dot, and an extension of 1 to 10 letters and
    // digits with a letter in it (`0.5` and `1.5e3` are numbers).
    let Some((stem, ext)) = word.rsplit_once('.') else {
        return false;
    };
    !stem.is_empty()
        && !stem.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        && (1..=10).contains(&ext.len())
        && ext.bytes().all(|b| b.is_ascii_alphanumeric())
        && ext.bytes().any(|b| b.is_ascii_alphabetic())
}

/// The part of a relative path a registry record's path can end with:
/// without leading `./` and `../`, when two or more components remain (a
/// bare file name would name every file of that name anywhere).
fn relative_tail(raw: &str) -> Option<String> {
    let mut rest = raw;
    loop {
        if let Some(r) = rest.strip_prefix("./") {
            rest = r;
        } else if let Some(r) = rest.strip_prefix("../") {
            rest = r;
        } else {
            break;
        }
    }
    let rest = rest.trim_start_matches('/');
    let components = rest.split('/').filter(|c| !c.is_empty()).count();
    (components >= 2).then(|| rest.to_string())
}

/// The reads in a run's arguments: the job ids, `run://` handles, paths and
/// 64-hex values of `args`, wherever they are nested, in values and in
/// object keys, whole or inside a longer string; a relative path resolved
/// against `base`. `None` when they are more than a scan records: what the
/// run read is then unknown.
pub(crate) fn reads_in_args(args: &serde_json::Value, base: &PathBase) -> Option<Vec<RunRead>> {
    let mut scan = Scan::new(base);
    scan.args(args);
    scan.finish()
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

/// The registry handles `args` names as whole string values, as a launch
/// resolves them (`dataset://`, `model://`, `model-path://`).
pub(crate) fn registry_handles(args: &serde_json::Value) -> Vec<&str> {
    let mut out = Vec::new();
    let mut pending = vec![args];
    while let Some(value) = pending.pop() {
        match value {
            serde_json::Value::Object(object) => pending.extend(object.values()),
            serde_json::Value::Array(values) => pending.extend(values),
            serde_json::Value::String(text)
                if ["dataset://", "model://", "model-path://"]
                    .iter()
                    .any(|scheme| text.starts_with(scheme)) =>
            {
                out.push(text.as_str());
            }
            _ => {}
        }
    }
    out
}

/// What the run in `job_dir` read: its `recipe.json` (resolved dataset pins
/// and model hashes, and its source and compiled args) and its `args.json`,
/// a relative path resolved against the folder and home its
/// `provenance.json` recorded at launch. `None` when a record that exists
/// cannot be read or parsed, or the reads are more than a scan records: a run
/// whose reads are unknown cannot be judged clean.
pub(crate) fn scan_job_reads(job_dir: &Path) -> Option<Vec<RunRead>> {
    let read_json = |name: &str| -> Option<Option<serde_json::Value>> {
        match std::fs::read(job_dir.join(name)) {
            Ok(body) => serde_json::from_slice(&body).ok().map(Some),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(None),
            Err(_) => None,
        }
    };
    let provenance = crate::jobs::read_provenance_at(job_dir).ok()?;
    let here = PathBase::here();
    let base = PathBase {
        cwd: provenance
            .as_ref()
            .and_then(|p| p.cwd.as_deref())
            .map(PathBuf::from)
            .filter(|p| p.is_absolute()),
        home: provenance
            .as_ref()
            .and_then(|p| p.home.as_deref())
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or(here.home),
    };
    let mut scan = Scan::new(&base);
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
                scan.push(ReadKind::Pin, sha);
            }
            if let Some(path) = dataset.get("source_path").and_then(|v| v.as_str()) {
                scan.push(ReadKind::Path, path);
            }
        }
        for model in list("models") {
            if let Some(hash) = model.get("hash").and_then(|v| v.as_str()) {
                scan.push(ReadKind::Model, hash);
            }
        }
        for key in ["args", "source_args"] {
            if let Some(args) = marker.get(key) {
                scan.args(args);
            }
        }
    }
    if let Some(args) = read_json("args.json")? {
        scan.args(&args);
    }
    scan.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// E3: a stage directory's file list is complete or unknown, never
    /// short. A symlink to a file is hashed as that file's bytes; a symlink
    /// to a folder or to nothing, and a FIFO, leave the list unknown.
    #[cfg(unix)]
    #[test]
    fn a_stage_entry_that_is_not_a_regular_file_is_hashed_or_unknown() {
        let td = tempfile::tempdir().unwrap();
        let outside = td.path().join("outside.bin");
        std::fs::write(&outside, b"clinical bytes").unwrap();
        let stage = |name: &str| {
            let dir = td.path().join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("model.bin"), b"weights").unwrap();
            std::fs::write(dir.join("output.metadata.json"), b"{}").unwrap();
            dir
        };
        let linked = stage("linked");
        std::os::unix::fs::symlink(&outside, linked.join("data.bin")).unwrap();
        let files = hash_stage_files(&linked).expect("a symlink to a file is hashed");
        let rels: Vec<&str> = files.iter().map(|f| f.rel.as_str()).collect();
        assert_eq!(rels, ["data.bin", "model.bin"]);
        assert_eq!(
            files[0].sha256,
            crate::datasets_db::compute_file_sha256(&outside).unwrap()
        );
        let to_dir = stage("to-dir");
        std::os::unix::fs::symlink(td.path(), to_dir.join("all")).unwrap();
        assert_eq!(hash_stage_files(&to_dir), None);
        let dangling = stage("dangling");
        std::os::unix::fs::symlink(td.path().join("gone"), dangling.join("x")).unwrap();
        assert_eq!(hash_stage_files(&dangling), None);
        let fifo = stage("fifo");
        let made = std::process::Command::new("mkfifo")
            .arg(fifo.join("pipe"))
            .status()
            .unwrap();
        assert!(made.success());
        assert_eq!(hash_stage_files(&fifo), None);
        assert_eq!(hash_stage_files(&stage("plain")).unwrap().len(), 1);
    }

    #[test]
    fn paths_start_after_a_url_flag_or_slash_run() {
        let found = |text: &str| -> Vec<String> {
            paths_in(text)
                .into_iter()
                .map(|r| text[r].to_string())
                .collect()
        };
        assert_eq!(found("file:///srv/x.edf"), ["/srv/x.edf"]);
        assert_eq!(found("FILE://localhost/srv/x.edf"), ["/srv/x.edf"]);
        assert_eq!(found("-i/srv/x.edf"), ["/srv/x.edf"]);
        assert_eq!(found("@/srv/args.txt"), ["/srv/args.txt"]);
        assert_eq!(found("//srv/x.edf"), ["/srv/x.edf"]);
        assert_eq!(found("a=//srv/x"), ["/srv/x"]);
        for none in [
            "https://host/a/b",
            "s3://bucket/key",
            "km/h",
            "a / b",
            "x-i/srv",
            "user@/srv",
            "a//b",
        ] {
            assert!(found(none).is_empty(), "{none}");
        }
    }

    #[test]
    fn a_path_is_recorded_cut_and_with_the_rest_of_its_text() {
        let reads = reads_in_args(
            &serde_json::json!({ "x": "--data=/srv/EEG Exports/a.edf --n 3." }),
            &PathBase::default(),
        )
        .unwrap();
        let paths: Vec<&str> = reads
            .iter()
            .filter(|r| r.kind == ReadKind::Path)
            .map(|r| r.value.as_str())
            .collect();
        assert!(paths.contains(&"/srv/EEG"), "{paths:?}");
        assert!(paths.contains(&"/srv/EEG Exports/a.edf --n 3"), "{paths:?}");
        // A file URL is also read percent-decoded.
        let reads = reads_in_args(
            &serde_json::json!("file:///srv/EEG%20Exports/a.edf"),
            &PathBase::default(),
        )
        .unwrap();
        assert!(reads.contains(&RunRead::new(ReadKind::Path, "/srv/EEG Exports/a.edf")));
    }

    #[test]
    fn relative_paths_resolve_against_the_base_or_keep_their_tail() {
        let base = PathBase {
            cwd: Some(PathBuf::from("/launch")),
            home: Some(PathBuf::from("/home/u")),
        };
        let reads = reads_in_args(
            &serde_json::json!({
                "a": "ward/rec.edf",
                "b": "--data=rec2.edf",
                "c": "~/x/y.edf",
                "d": "EEG Exports/Patient 1/rec.edf",
                "lr": "0.5",
                "url": "https://host/a/b",
            }),
            &base,
        )
        .unwrap();
        for path in [
            "/launch/ward/rec.edf",
            "/launch/rec2.edf",
            "/home/u/x/y.edf",
            "/launch/EEG Exports/Patient 1/rec.edf",
        ] {
            assert!(
                reads.contains(&RunRead::new(ReadKind::Path, path)),
                "{path}: {reads:?}"
            );
        }
        assert!(!reads.iter().any(|r| r.value.contains("0.5")));
        assert!(!reads.iter().any(|r| r.value.contains("host")));
        let unknown = reads_in_args(
            &serde_json::json!({ "a": "../ward/rec.edf", "b": "rec2.edf" }),
            &PathBase::default(),
        )
        .unwrap();
        assert_eq!(
            unknown,
            [RunRead::new(ReadKind::Relative, "ward/rec.edf")],
            "a bare name of an unknown folder names nothing"
        );
    }
}
