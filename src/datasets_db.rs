// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Datasets registry — `datasets` table alongside LAMU's
//! `conversations.db`.
//!
//! BLUT owns this table's schema. LAMU owns `conversations` +
//! `turns` and is unaware of `datasets`. When the registry is LAMU's
//! `conversations.db` (see [`registry_path`]) the two share one
//! SQLite file; each program runs its own `CREATE TABLE IF NOT EXISTS` at open so
//! neither has to depend on the other.
//!
//! Concurrency: SQLite's WAL journal mode (set at open, here and by
//! LAMU) tolerates concurrent readers + a single writer. BLUT writes
//! during `data add` / auto-register from `--from-conversations`;
//! LAMU writes during chat sessions. They rarely overlap in time,
//! and on overlap SQLite's lockfile serializes the writes — no
//! corruption, just a brief block.
//!
//! Why sha256 dedup is a warning (not a refusal): the user might
//! legitimately register the same JSONL under multiple names
//! (e.g. before/after a curation pass). Refusing would force
//! `--force` flags. Warning preserves the lineage record while
//! flagging the duplicate.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use rusqlite::{Connection, OpenFlags, params};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Result, TrainError};

pub(crate) const CREATE_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS datasets (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL UNIQUE,
    kind         TEXT NOT NULL,
    source_path  TEXT NOT NULL,
    sha256       TEXT NOT NULL,
    n_examples   INTEGER NOT NULL,
    n_tokens     INTEGER,
    created_at   INTEGER NOT NULL,
    metadata     TEXT
);
CREATE INDEX IF NOT EXISTS idx_datasets_name ON datasets(name);
CREATE INDEX IF NOT EXISTS idx_datasets_created_at ON datasets(created_at);
CREATE INDEX IF NOT EXISTS idx_datasets_sha256 ON datasets(sha256);
";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetRecord {
    pub id: String,
    pub name: String,
    /// Free-form tag (`"jsonl"`, `"conversations"`, `"hf-pull"`, ...).
    pub kind: String,
    pub source_path: PathBuf,
    pub sha256: String,
    pub n_examples: i64,
    pub n_tokens: Option<i64>,
    /// UNIX seconds.
    pub created_at: i64,
    /// Freeform JSON object as a string. Caller's responsibility to
    /// stay valid JSON; we don't parse here.
    pub metadata: Option<String>,
}

/// The files this process hashed, by canonical path: the stat identity
/// each had both before and after its bytes were read, with their SHA-256.
/// The stat cache records an identity only from here (AL-P7): an identity
/// taken after the hash could belong to bytes written since.
type Hashed = HashMap<PathBuf, (crate::custody::StatIdentity, String)>;

/// How many hashed files [`hashed`] remembers; past that it starts again.
const HASHED_BOUND: usize = 4096;

fn hashed() -> &'static Mutex<Hashed> {
    static HASHED: OnceLock<Mutex<Hashed>> = OnceLock::new();
    HASHED.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Compute sha256 of the file at `path`. Streams in 64 KiB blocks
/// so a 4 GiB JSONL doesn't balloon RSS. A regular file whose stat
/// identity is the same before and after the read is remembered with its
/// hash, for the stat cache ([`add`]).
pub fn compute_file_sha256(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| TrainError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    let before = f
        .metadata()
        .ok()
        .filter(std::fs::Metadata::is_file)
        .map(|meta| stat_identity(&meta));
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| TrainError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let sha = format!("{:x}", hasher.finalize());
    let after = f.metadata().ok().map(|meta| stat_identity(&meta));
    if let Some(identity) = before.filter(|before| Some(*before) == after)
        && let Ok(real) = std::fs::canonicalize(path)
        && let Ok(mut memo) = hashed().lock()
    {
        if memo.len() >= HASHED_BOUND {
            memo.clear();
        }
        memo.insert(real, (identity, sha.clone()));
    }
    Ok(sha)
}

/// Count newline-terminated examples in a JSONL file. One line =
/// one example; trailing empty lines ignored. Streams; doesn't
/// load the file into memory.
pub fn count_jsonl_examples(path: &Path) -> Result<i64> {
    use std::io::{BufRead, BufReader};
    let f = std::fs::File::open(path).map_err(|e| TrainError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    let reader = BufReader::new(f);
    let mut n = 0i64;
    for line in reader.lines() {
        let line = line.map_err(|e| TrainError::Io {
            path: path.to_path_buf(),
            source: e,
        })?;
        if !line.trim().is_empty() {
            n += 1;
        }
    }
    Ok(n)
}

/// Path to the datasets registry: `$XDG_DATA_HOME/blut/datasets.db`, or
/// LAMU's memory database (`~/.local/share/lamu/conversations.db`) while
/// only that exists, as before 0.4.
/// Override via `$BLUT_MEMORY_DB` or `$LAMU_MEMORY_DB` (matches
/// `conversations::memory_db_path`).
pub fn registry_path() -> Result<PathBuf> {
    if let Some(p) = crate::paths::env_var_os("BLUT_MEMORY_DB") {
        return Ok(PathBuf::from(p));
    }
    let path = registry_location()?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| TrainError::Io {
            path: dir.to_path_buf(),
            source: e,
        })?;
    }
    Ok(path)
}

/// Where [`registry_path`] puts the registry, without creating its folder.
pub fn registry_location() -> Result<PathBuf> {
    if let Some(p) = crate::paths::env_var_os("BLUT_MEMORY_DB") {
        return Ok(PathBuf::from(p));
    }
    if let Some(root) = crate::paths::state_root() {
        return Ok(root.join("conversations.db"));
    }
    crate::paths::store_default(crate::paths::Store::Datasets)
        .ok_or_else(|| TrainError::other("data_local_dir() unavailable; set $BLUT_MEMORY_DB"))
}

/// Open the datasets table (creates it idempotently). Read+write.
/// Caller is responsible for ensuring `path`'s parent dir exists
/// when using `open_at`; the canonical `open()` handles that.
pub fn open() -> Result<Connection> {
    open_at(&registry_path()?)
}

/// Open this host's registry ([`registry_location`]) for reading; see
/// [`open_read_only_at`].
pub fn open_read_only() -> Result<Option<Connection>> {
    open_read_only_at(&registry_location()?)
}

/// Open the registry at `path` for reading: `None` when there is no file.
/// Nothing is created or migrated, so the tables may be missing (a LAMU
/// memory database BLUT never wrote to).
pub fn open_read_only_at(path: &Path) -> Result<Option<Connection>> {
    let exists = path.try_exists().map_err(|e| TrainError::Io {
        path: path.to_path_buf(),
        source: e,
    })?;
    if !exists {
        return Ok(None);
    }
    let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|e| TrainError::other(format!("open {}: {e}", path.display())))?;
    conn.busy_timeout(std::time::Duration::from_secs(10))
        .map_err(|e| TrainError::other(format!("busy_timeout: {e}")))?;
    Ok(Some(conn))
}

pub fn open_at(path: &Path) -> Result<Connection> {
    // Use the default mutex mode (SERIALIZED) — connections may
    // be shared across threads in future callers, and the perf
    // hit of an extra rwlock per query is negligible for a
    // few-rows-per-minute table.
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
    )
    .map_err(|e| TrainError::other(format!("open {}: {e}", path.display())))?;
    // Concurrent CLI invocations (two `dataset ingest add`s, an add racing a pin,
    // or a catalog reader) must WAIT for the writer lock, not fail with a raw
    // "database is locked": without a busy timeout SQLite returns SQLITE_BUSY
    // immediately, so two writers fail instead of taking turns.
    conn.busy_timeout(std::time::Duration::from_secs(10))
        .map_err(|e| TrainError::other(format!("busy_timeout: {e}")))?;
    // WAL — the same mode LAMU sets. Idempotent. Retry
    // on SQLITE_BUSY: a concurrent startup of LAMU can
    // briefly hold the writer lock during its own pragma calls.
    apply_pragma_with_retry(&conn, "PRAGMA journal_mode=WAL");
    apply_pragma_with_retry(&conn, "PRAGMA synchronous=NORMAL");
    conn.execute_batch(CREATE_SCHEMA)
        .map_err(|e| TrainError::other(format!("create datasets schema: {e}")))?;
    // The open roots, the stat cache, the restriction epoch and its
    // triggers (docs/EXPORT_BOUNDARY.md §5.5): every write to a table the
    // export boundary reads, by any writer, bumps the epoch.
    crate::custody::schema::install(&conn, crate::custody::schema::Store::Registry)?;
    Ok(conn)
}

fn apply_pragma_with_retry(conn: &Connection, sql: &str) {
    use std::time::Duration;
    let mut tries = 0u32;
    loop {
        let r: rusqlite::Result<rusqlite::types::Value> = conn.query_row(sql, [], |row| row.get(0));
        match r {
            // A setter such as `PRAGMA synchronous=NORMAL` returns no row; it
            // still ran. Treating that as a failure printed a WARN on every
            // `blut dataset` command.
            Ok(_) | Err(rusqlite::Error::QueryReturnedNoRows) => return,
            Err(rusqlite::Error::SqliteFailure(e, _))
                if e.code == rusqlite::ErrorCode::DatabaseBusy && tries < 5 =>
            {
                std::thread::sleep(Duration::from_millis(50 << tries));
                tries += 1;
            }
            Err(e) => {
                tracing::warn!("pragma '{sql}' failed: {e}; continuing with defaults");
                return;
            }
        }
    }
}

/// Build a `DatasetRecord` for a JSONL file on disk. Computes
/// sha256, counts examples, leaves `n_tokens` as `None` (the
/// trainer fills it in post-tokenize if it cares).
pub fn record_from_jsonl(
    name: impl Into<String>,
    path: &Path,
    kind: impl Into<String>,
    metadata: Option<String>,
) -> Result<DatasetRecord> {
    let n_examples = if path.exists() {
        count_jsonl_examples(path)?
    } else {
        // Let `record_from_file` produce the canonical not-found error rather
        // than failing here with a different one for the same cause.
        0
    };
    record_from_file(name, path, kind, n_examples, metadata)
}

/// Register a source that is NOT line-delimited JSON.
///
/// Two things separate this from [`record_from_jsonl`], and both matter for a
/// source like a corpus manifest:
///
/// * **The count comes from the caller.** `count_jsonl_examples` parses every
///   line, which for a manifest describing 70,841 archive entries would report
///   `1` — technically the line count, and a meaningless answer. Only the caller
///   knows what an "example" is for a given `kind`.
/// * **Metadata is first-class.** `dataset_registry::classify_source` reads
///   `metadata.clinical` and `metadata.tenant` to decide whether a source may
///   enter a tenant at all. A registration path that cannot carry metadata
///   cannot register a clinical source — which is most of a biosignal corpus
///   library.
///
/// `metadata` is parsed here rather than at pin time so a malformed blob is
/// refused by the command that wrote it, not by a later one that only read it.
pub fn record_from_file(
    name: impl Into<String>,
    path: &Path,
    kind: impl Into<String>,
    n_examples: i64,
    metadata: Option<String>,
) -> Result<DatasetRecord> {
    let name = name.into();
    if !is_safe_dataset_name(&name) {
        return Err(TrainError::other(format!(
            "dataset name '{name}' must match [A-Za-z0-9_.-]+ \
             with no leading '.' or '-' and no '..' substring"
        )));
    }
    if !path.exists() {
        return Err(TrainError::DatasetUnresolvable(format!(
            "dataset file not found: {}",
            path.display()
        )));
    }
    if n_examples < 0 {
        return Err(TrainError::other(format!(
            "dataset '{name}' cannot have {n_examples} examples"
        )));
    }
    if let Some(raw) = metadata.as_deref() {
        match serde_json::from_str::<serde_json::Value>(raw) {
            Ok(serde_json::Value::Object(_)) => {}
            Ok(other) => {
                return Err(TrainError::other(format!(
                    "dataset '{name}' metadata must be a JSON object, got {other}"
                )));
            }
            Err(e) => {
                return Err(TrainError::other(format!(
                    "dataset '{name}' metadata is not valid JSON: {e}"
                )));
            }
        }
        // A `sources` declaration is checked here too, for the same reason.
        crate::dataset_sources::from_metadata(Some(raw))
            .map_err(|e| TrainError::other(format!("dataset '{name}': {e}")))?;
    }
    Ok(DatasetRecord {
        id: uuid::Uuid::new_v4().to_string(),
        name,
        kind: kind.into(),
        source_path: path.to_path_buf(),
        sha256: compute_file_sha256(path)?,
        n_examples,
        n_tokens: None,
        created_at: now_unix(),
        metadata,
    })
}

/// Insert a record. Refuses on duplicate `name`. If `sha256`
/// already exists under a different name, logs a warning and
/// inserts anyway (different name = different lineage record;
/// the user might want to register the same content twice
/// deliberately).
pub fn add(conn: &Connection, rec: &DatasetRecord) -> Result<()> {
    if let Some(existing) = get_by_sha256(conn, &rec.sha256)?
        && existing.name != rec.name
    {
        tracing::warn!(
            "dataset sha256 {} already registered as '{}' \
                 (now also as '{}'); accepting both",
            rec.sha256,
            existing.name,
            rec.name
        );
    }
    let path_str = rec.source_path.to_string_lossy().into_owned();
    let r = conn.execute(
        "INSERT INTO datasets \
            (id, name, kind, source_path, sha256, n_examples, n_tokens, created_at, metadata) \
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        params![
            rec.id,
            rec.name,
            rec.kind,
            path_str,
            rec.sha256,
            rec.n_examples,
            rec.n_tokens,
            rec.created_at,
            rec.metadata,
        ],
    );
    match r {
        Ok(_) => {
            record_stat(conn, rec)?;
            crate::custody::sweep::after_write(conn);
            Ok(())
        }
        Err(rusqlite::Error::SqliteFailure(e, _))
            if e.code == rusqlite::ErrorCode::ConstraintViolation =>
        {
            Err(TrainError::other(format!(
                "dataset '{}' already registered. Use `blut dataset ingest rm {}` first \
                 or pick a unique name.",
                rec.name, rec.name
            )))
        }
        Err(e) => Err(TrainError::other(format!("INSERT dataset: {e}"))),
    }
}

pub fn get_by_name(conn: &Connection, name: &str) -> Result<Option<DatasetRecord>> {
    let r = conn.query_row(
        "SELECT id, name, kind, source_path, sha256, n_examples, n_tokens, created_at, metadata \
         FROM datasets WHERE name = ?",
        params![name],
        row_to_record,
    );
    match r {
        Ok(rec) => Ok(Some(rec)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(TrainError::other(format!("get_by_name: {e}"))),
    }
}

pub fn get_by_sha256(conn: &Connection, sha256: &str) -> Result<Option<DatasetRecord>> {
    let r = conn.query_row(
        "SELECT id, name, kind, source_path, sha256, n_examples, n_tokens, created_at, metadata \
         FROM datasets WHERE sha256 = ? LIMIT 1",
        params![sha256],
        row_to_record,
    );
    match r {
        Ok(rec) => Ok(Some(rec)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(TrainError::other(format!("get_by_sha256: {e}"))),
    }
}

/// Every record holding the bytes `sha256`, oldest first. Several names may
/// hold the same bytes (see [`add`]); [`get_by_sha256`] returns one of them.
pub fn list_by_sha256(conn: &Connection, sha256: &str) -> Result<Vec<DatasetRecord>> {
    let mut stmt = conn
        .prepare(
            "SELECT id, name, kind, source_path, sha256, n_examples, n_tokens, created_at, metadata \
             FROM datasets WHERE sha256 = ? ORDER BY created_at ASC, name ASC",
        )
        .map_err(|e| TrainError::other(format!("prepare list_by_sha256: {e}")))?;
    let rows = stmt
        .query_map(params![sha256], row_to_record)
        .map_err(|e| TrainError::other(format!("query list_by_sha256: {e}")))?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row.map_err(|e| TrainError::other(format!("row decode: {e}")))?);
    }
    Ok(out)
}

pub fn list(conn: &Connection) -> Result<Vec<DatasetRecord>> {
    let mut stmt = conn
        .prepare(
            "SELECT id, name, kind, source_path, sha256, n_examples, n_tokens, created_at, metadata \
             FROM datasets ORDER BY created_at DESC, name ASC",
        )
        .map_err(|e| TrainError::other(format!("prepare list: {e}")))?;
    let rows = stmt
        .query_map([], row_to_record)
        .map_err(|e| TrainError::other(format!("query list: {e}")))?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row.map_err(|e| TrainError::other(format!("row decode: {e}")))?);
    }
    Ok(out)
}

/// Datasets whose `kind` is one of `kinds`, newest-first.
///
/// This is the by-kind query the `blut tui` dataset picker (F3 / U5)
/// uses to filter the catalog to a recipe's compatible `input_kinds`
/// (a recipe consuming `dataset.jsonl` should only see `dataset.jsonl`
/// datasets). An empty `kinds` slice returns nothing — a recipe with no
/// declared input kinds skips the picker entirely, so it never reaches
/// here with an empty filter; returning `[]` is the safe, explicit
/// answer if it does (rather than silently falling back to "everything").
///
/// Built as a parameterized `IN (?, ?, …)` so the kind strings are bound,
/// never interpolated (no SQL-injection surface even though kinds are
/// `&'static` today). Ordering mirrors [`list`] (created_at DESC, name ASC).
pub fn list_by_kinds(conn: &Connection, kinds: &[&str]) -> Result<Vec<DatasetRecord>> {
    if kinds.is_empty() {
        return Ok(Vec::new());
    }
    let placeholders = std::iter::repeat_n("?", kinds.len())
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "SELECT id, name, kind, source_path, sha256, n_examples, n_tokens, created_at, metadata \
         FROM datasets WHERE kind IN ({placeholders}) ORDER BY created_at DESC, name ASC"
    );
    let mut stmt = conn
        .prepare(&sql)
        .map_err(|e| TrainError::other(format!("prepare list_by_kinds: {e}")))?;
    let params = rusqlite::params_from_iter(kinds.iter());
    let rows = stmt
        .query_map(params, row_to_record)
        .map_err(|e| TrainError::other(format!("query list_by_kinds: {e}")))?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row.map_err(|e| TrainError::other(format!("row decode: {e}")))?);
    }
    Ok(out)
}

pub fn remove(conn: &Connection, name: &str) -> Result<bool> {
    let n = conn
        .execute("DELETE FROM datasets WHERE name = ?", params![name])
        .map_err(|e| TrainError::other(format!("DELETE: {e}")))?;
    if n > 0 {
        crate::custody::sweep::after_write(conn);
    }
    Ok(n > 0)
}

/// The stat identity of a file (docs/EXPORT_BOUNDARY.md §3.4): what the
/// stat cache and `custody-validated.json` compare.
pub(crate) fn stat_identity(meta: &std::fs::Metadata) -> crate::custody::StatIdentity {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        crate::custody::StatIdentity {
            dev: meta.dev(),
            ino: meta.ino(),
            size: meta.size(),
            mtime_ns: meta.mtime().saturating_mul(1_000_000_000) + meta.mtime_nsec(),
        }
    }
    #[cfg(not(unix))]
    {
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX));
        crate::custody::StatIdentity {
            dev: 0,
            ino: 0,
            size: meta.len(),
            mtime_ns,
        }
    }
}

/// Record the stat identity of a file record's bytes as registered, so a
/// launch that reads it need not hash it again while it is unchanged
/// (§3.4). Only an identity this process saw while it hashed those very
/// bytes ([`compute_file_sha256`]), and that the file still has, is
/// recorded: a file rewritten after its caller hashed it, or bytes hashed
/// elsewhere, record none, and a launch hashes the file again. A directory
/// record, a path that is gone, or a database opened without the custody
/// tables records none either.
fn record_stat(conn: &Connection, rec: &DatasetRecord) -> Result<()> {
    let cache: bool = conn
        .query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dataset_stat')",
            [],
            |r| r.get(0),
        )
        .map_err(|e| TrainError::other(format!("look up the stat cache: {e}")))?;
    let Ok(meta) = std::fs::metadata(&rec.source_path) else {
        return Ok(());
    };
    if !cache {
        return Ok(());
    }
    if !meta.is_file() {
        return Ok(());
    }
    let stat = stat_identity(&meta);
    let seen = std::fs::canonicalize(&rec.source_path)
        .ok()
        .and_then(|real| hashed().lock().ok()?.get(&real).cloned());
    let Some((identity, sha)) = seen else {
        return Ok(());
    };
    if identity != stat || !sha.eq_ignore_ascii_case(&rec.sha256) {
        return Ok(());
    }
    let int = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
    conn.execute(
        "INSERT OR REPLACE INTO dataset_stat (sha256, dev, ino, size, mtime_ns)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        params![
            rec.sha256.to_ascii_lowercase(),
            int(stat.dev),
            int(stat.ino),
            int(stat.size),
            stat.mtime_ns
        ],
    )
    .map(|_| ())
    .map_err(|e| TrainError::other(format!("record dataset stat: {e}")))
}

fn row_to_record(r: &rusqlite::Row) -> rusqlite::Result<DatasetRecord> {
    Ok(DatasetRecord {
        id: r.get(0)?,
        name: r.get(1)?,
        kind: r.get(2)?,
        source_path: PathBuf::from(r.get::<_, String>(3)?),
        sha256: r.get(4)?,
        n_examples: r.get(5)?,
        n_tokens: r.get(6)?,
        created_at: r.get(7)?,
        metadata: r.get(8)?,
    })
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn is_safe_dataset_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && !name.starts_with('-')
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_jsonl(path: &Path, n_lines: usize) {
        use std::io::Write;
        let mut f = std::fs::File::create(path).unwrap();
        for i in 0..n_lines {
            writeln!(
                f,
                "{{\"messages\":[{{\"role\":\"user\",\"content\":\"line {i}\"}}]}}"
            )
            .unwrap();
        }
    }

    #[test]
    fn open_creates_schema() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        // Insert a record; if the schema isn't there this errors.
        let n = list(&conn).unwrap();
        assert!(n.is_empty());
    }

    #[test]
    fn add_then_list_round_trip() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        let f = td.path().join("data.jsonl");
        make_jsonl(&f, 3);
        let rec = record_from_jsonl("ds-a", &f, "jsonl", Some("{}".into())).unwrap();
        add(&conn, &rec).unwrap();
        let listed = list(&conn).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "ds-a");
        assert_eq!(listed[0].n_examples, 3);
        assert_eq!(listed[0].sha256.len(), 64);
    }

    #[test]
    fn add_refuses_duplicate_name() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        let f1 = td.path().join("data1.jsonl");
        let f2 = td.path().join("data2.jsonl");
        make_jsonl(&f1, 2);
        make_jsonl(&f2, 5);
        let r1 = record_from_jsonl("dup", &f1, "jsonl", None).unwrap();
        let r2 = record_from_jsonl("dup", &f2, "jsonl", None).unwrap();
        add(&conn, &r1).unwrap();
        let err = add(&conn, &r2).expect_err("dup name must reject");
        assert!(format!("{err}").contains("'dup'"));
    }

    #[test]
    fn add_accepts_same_sha_under_different_name() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        let f = td.path().join("data.jsonl");
        make_jsonl(&f, 4);
        // Build two records with same content (so same sha) but
        // different names. record_from_jsonl assigns a fresh uuid
        // each call so the primary keys don't collide.
        let r1 = record_from_jsonl("alpha", &f, "jsonl", None).unwrap();
        let r2 = record_from_jsonl("bravo", &f, "jsonl", None).unwrap();
        assert_eq!(r1.sha256, r2.sha256);

        add(&conn, &r1).unwrap();
        add(&conn, &r2).expect("same sha + different name = warn + accept");
        assert_eq!(list(&conn).unwrap().len(), 2);
    }

    #[test]
    fn get_by_name_returns_record() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        let f = td.path().join("data.jsonl");
        make_jsonl(&f, 2);
        let r = record_from_jsonl("findme", &f, "jsonl", None).unwrap();
        add(&conn, &r).unwrap();
        let got = get_by_name(&conn, "findme").unwrap();
        assert!(got.is_some());
        assert_eq!(got.unwrap().n_examples, 2);
    }

    #[test]
    fn get_by_name_missing_returns_none() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        assert!(get_by_name(&conn, "nope").unwrap().is_none());
    }

    #[test]
    fn remove_returns_true_when_exists() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        let f = td.path().join("data.jsonl");
        make_jsonl(&f, 1);
        let r = record_from_jsonl("kill", &f, "jsonl", None).unwrap();
        add(&conn, &r).unwrap();
        assert!(remove(&conn, "kill").unwrap());
        assert!(get_by_name(&conn, "kill").unwrap().is_none());
    }

    #[test]
    fn remove_returns_false_when_missing() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        assert!(!remove(&conn, "nope").unwrap());
    }

    #[test]
    fn record_from_jsonl_rejects_unsafe_name() {
        let td = tempfile::tempdir().unwrap();
        let f = td.path().join("data.jsonl");
        make_jsonl(&f, 1);
        for bad in ["", ".hidden", "-leading", "a..b", "a/b"] {
            let r = record_from_jsonl(bad, &f, "jsonl", None);
            assert!(r.is_err(), "name '{bad}' should reject");
        }
    }

    #[test]
    fn record_from_jsonl_rejects_missing_file() {
        let r = record_from_jsonl(
            "test",
            Path::new("/tmp/lamu-train-defs-nonexistent-xyz"),
            "jsonl",
            None,
        );
        assert!(r.is_err());
    }

    #[test]
    fn empty_jsonl_counts_zero_examples() {
        let td = tempfile::tempdir().unwrap();
        let f = td.path().join("empty.jsonl");
        std::fs::write(&f, "\n\n   \n").unwrap();
        assert_eq!(count_jsonl_examples(&f).unwrap(), 0);
    }

    #[test]
    fn sha256_stable_across_calls() {
        let td = tempfile::tempdir().unwrap();
        let f = td.path().join("data.jsonl");
        make_jsonl(&f, 10);
        let h1 = compute_file_sha256(&f).unwrap();
        let h2 = compute_file_sha256(&f).unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);
    }

    #[test]
    fn list_by_kinds_filters_and_orders() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        let f = td.path().join("data.jsonl");
        make_jsonl(&f, 1);
        // Three datasets across two kinds; created_at controls order.
        for (name, kind, ts) in [
            ("a-jsonl", "dataset.jsonl", 100i64),
            ("b-split", "dataset.split", 200),
            ("c-jsonl", "dataset.jsonl", 300),
        ] {
            let mut r = record_from_jsonl(name, &f, kind, None).unwrap();
            r.created_at = ts;
            add(&conn, &r).unwrap();
        }
        // Single kind → only that kind, newest-first.
        let jsonl = list_by_kinds(&conn, &["dataset.jsonl"]).unwrap();
        let names: Vec<&str> = jsonl.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, vec!["c-jsonl", "a-jsonl"]);
        // Multiple kinds → union, still newest-first across kinds.
        let both = list_by_kinds(&conn, &["dataset.jsonl", "dataset.split"]).unwrap();
        let names: Vec<&str> = both.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, vec!["c-jsonl", "b-split", "a-jsonl"]);
        // A kind with no rows → empty.
        assert!(list_by_kinds(&conn, &["checkpoint.hf"]).unwrap().is_empty());
        // Empty filter → empty (recipes with no input_kinds skip the picker).
        assert!(list_by_kinds(&conn, &[]).unwrap().is_empty());
    }

    #[test]
    fn list_orders_newest_first() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        let f = td.path().join("data.jsonl");
        make_jsonl(&f, 1);
        for (name, ts) in [("a", 100i64), ("b", 200), ("c", 50)] {
            let mut r = record_from_jsonl(name, &f, "jsonl", None).unwrap();
            r.created_at = ts;
            add(&conn, &r).unwrap();
        }
        let listed = list(&conn).unwrap();
        let names: Vec<&str> = listed.iter().map(|r| r.name.as_str()).collect();
        assert_eq!(names, vec!["b", "a", "c"]);
    }

    /// AL-P7: the stat cache records the identity of the very bytes a sha
    /// was computed over. A caller that hashed a file, which was rewritten
    /// before `add` ran, leaves no stat under the old sha, so a launch reads
    /// the file again and finds it drifted; bytes hashed elsewhere (a sha
    /// the caller gives) leave none either. A file hashed and registered
    /// unchanged is cached.
    #[test]
    fn the_stat_cache_records_only_the_identity_the_hash_was_taken_over() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_at(&td.path().join("test.db")).unwrap();
        let cached = |sha: &str| -> i64 {
            conn.query_row(
                "SELECT COUNT(*) FROM dataset_stat WHERE sha256 = ?1",
                params![sha],
                |r| r.get(0),
            )
            .unwrap()
        };
        // Hashed, then rewritten with other bytes of the same size.
        let f = td.path().join("rewritten.jsonl");
        std::fs::write(&f, "{\"a\":1}\n").unwrap();
        let mut r = record_from_jsonl("rewritten", &f, "jsonl", None).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&f, "{\"b\":2}\n").unwrap();
        add(&conn, &r).unwrap();
        assert_eq!(cached(&r.sha256), 0, "the stat of other bytes");
        // Hashed elsewhere: a sha this process never computed over it.
        let g = td.path().join("given.jsonl");
        make_jsonl(&g, 1);
        r = record_from_jsonl("given", &g, "jsonl", None).unwrap();
        r.sha256 = "e".repeat(64);
        add(&conn, &r).unwrap();
        assert_eq!(cached(&r.sha256), 0, "bytes hashed elsewhere");
        // Hashed and registered unchanged.
        let k = td.path().join("kept.jsonl");
        make_jsonl(&k, 3);
        let kept = record_from_jsonl("kept", &k, "jsonl", None).unwrap();
        add(&conn, &kept).unwrap();
        assert_eq!(cached(&kept.sha256), 1);
    }
}
