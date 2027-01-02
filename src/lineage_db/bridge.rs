// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export boundary's hash bridge (docs/EXPORT_BOUNDARY.md §6.3).
//!
//! Lineage names an artifact by its content id; the dataset registry names a
//! file by its plain SHA-256. Ingest records, beside each content id, the
//! SHA-256 of each of its files, so the allow predicate can ask the registry
//! about an artifact's bytes. A file list is complete or unknown, never
//! short ([`hash_stage_files`]), and one an older scan wrote is unknown
//! ([`SCAN_VERSION`]): an artifact whose file list is unknown is neither
//! content-open nor nameable (D2).
//!
//! Nothing here reads arguments. What a run read is the custody record its
//! launch wrote (`crate::custody`); the `run_reads` and `run_custody` tables
//! an older binary filled are kept so it still opens the index, and nothing
//! reads them.

use std::path::Path;

use super::*;

/// The version of the scan that records an artifact's file list
/// (`artifact_digests_known.scanner`). A list an older scan recorded may be
/// short, so the boundary judges it unknown until `lineage reindex` records
/// it again. 1: the first scan. 2: stage symlinks hashed. 3: a symlink out
/// of the stage directory, or a special file, leaves the list unknown (E3).
pub(crate) const SCAN_VERSION: i64 = 3;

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

impl LineageDb {
    /// Record the files of the artifact `content_hash` by their plain SHA-256,
    /// and that its file list is known (an empty `files` says it has none).
    /// Idempotent.
    pub fn record_artifact_digests(
        &self,
        content_hash: &str,
        files: &[FileDigestRow],
    ) -> Result<()> {
        self.record_artifact_digests_as(content_hash, files, SCAN_VERSION)
    }

    /// [`record_artifact_digests`](Self::record_artifact_digests) as the
    /// scan `scanner` records them (a test stands in for an older one).
    pub(crate) fn record_artifact_digests_as(
        &self,
        content_hash: &str,
        files: &[FileDigestRow],
        scanner: i64,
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
            "INSERT INTO artifact_digests_known (content_hash, scanner) VALUES (?1, ?2)
             ON CONFLICT(content_hash) DO UPDATE SET scanner = max(scanner, excluded.scanner)",
            params![hash, scanner],
        )
        .map_err(|e| TrainError::other(format!("record digests known: {e}")))?;
        tx.commit()
            .map_err(|e| TrainError::other(format!("record digests: commit: {e}")))
    }

    /// Whether the index holds any artifact row: without a usable bridge
    /// ([`bridge_present`](Self::bridge_present)) the files of those
    /// artifacts are not known, so neither is which bytes they hold.
    pub(crate) fn holds_artifacts(&self) -> Result<bool> {
        let fail = |e: rusqlite::Error| TrainError::other(format!("look up artifacts: {e}"));
        let present: bool = self
            .conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table'
                 AND name = 'artifacts')",
                [],
                |r| r.get(0),
            )
            .map_err(fail)?;
        if !present {
            return Ok(false);
        }
        self.conn
            .query_row("SELECT EXISTS(SELECT 1 FROM artifacts)", [], |r| r.get(0))
            .map_err(fail)
    }

    /// The jobs holding an artifact whose file list is not known
    /// ([`file_digests`](Self::file_digests) is `None`: never recorded, or
    /// by a scan older than [`SCAN_VERSION`]), as producer or as the job
    /// that served it from cache: no store knows the bytes of its files.
    /// Distinct, sorted. One pass over `artifacts`, each row looked up by
    /// the primary key of `artifact_digests_known`. Needs
    /// [`bridge_present`](Self::bridge_present).
    pub(crate) fn jobs_holding_unlisted_artifacts(&self) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT DISTINCT a.job_id FROM artifacts a
                 WHERE NOT EXISTS (SELECT 1 FROM artifact_digests_known k
                     WHERE k.content_hash = lower(a.content_hash) AND k.scanner >= ?1)
                 ORDER BY a.job_id",
            )
            .map_err(|e| TrainError::other(format!("unlisted artifacts prepare: {e}")))?;
        let rows = stmt
            .query_map(params![SCAN_VERSION], |r| r.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("unlisted artifacts query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("unlisted artifacts collect: {e}")))
    }

    /// Whether the file-list tables exist. A db only ever opened read-only
    /// by an older binary's writer may lack them; then no file list is
    /// known.
    pub(crate) fn bridge_present(&self) -> Result<bool> {
        for table in ["artifact_digests", "artifact_digests_known"] {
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
        // A db only an older binary wrote has no scan version on its file
        // lists: none of them can be trusted until a writer migrates it.
        super::table_has_column(&self.conn, "artifact_digests_known", "scanner")
    }

    /// The file SHA-256s of `content_hash`, or `None` when its file list is
    /// not known: never recorded, or recorded by an older scan
    /// ([`SCAN_VERSION`]). Needs [`bridge_present`](Self::bridge_present).
    pub(crate) fn file_digests(&self, content_hash: &str) -> Result<Option<Vec<String>>> {
        let hash = content_hash.to_ascii_lowercase();
        let known: bool = self
            .conn
            .prepare_cached(
                "SELECT EXISTS(SELECT 1 FROM artifact_digests_known
                 WHERE content_hash = ?1 AND scanner >= ?2)",
            )
            .and_then(|mut stmt| stmt.query_row(params![hash, SCAN_VERSION], |r| r.get(0)))
            .map_err(|e| TrainError::other(format!("digests known: {e}")))?;
        if !known {
            return Ok(None);
        }
        self.recorded_file_digests(&hash).map(Some)
    }

    /// Every file SHA-256 any scan recorded for `content_hash`, its list
    /// complete or not: each is a file the artifact holds. Distinct. Needs
    /// [`bridge_present`](Self::bridge_present).
    pub(crate) fn recorded_file_digests(&self, content_hash: &str) -> Result<Vec<String>> {
        let hash = content_hash.to_ascii_lowercase();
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
/// them. Complete or unknown, never short (E3): `None` when the directory
/// holds nothing but the engine's own records (a cache hit keeps its
/// artifact in the cache), cannot be read, or holds an entry whose bytes are
/// not a regular file of the stage. A symlink whose target lies in the stage
/// directory adds nothing (`latest -> ckpt-3/`: its files are listed under
/// their own names); a symlink out of it, or to nothing, and a FIFO,
/// socket or device leave the list unknown: what they name is not the
/// artifact's own bytes.
pub(crate) fn hash_stage_files(stage_dir: &Path) -> Option<Vec<FileDigestRow>> {
    const OWN: [&str; 3] = [
        "output.metadata.json",
        "cache-proof.json",
        ".lamu-meta.json",
    ];
    let root = std::fs::canonicalize(stage_dir).ok()?;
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
            if kind.is_symlink() {
                if std::fs::canonicalize(&path).ok()?.starts_with(&root) {
                    continue;
                }
                return None;
            }
            if !kind.is_file() {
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

// Its one test makes symlinks and a FIFO: Unix only.
#[cfg(all(test, unix))]
mod tests {
    use super::*;

    /// E3: a stage directory's file list is complete or unknown, never
    /// short. A symlink out of the stage directory (to a file, to a folder,
    /// to nothing) and a FIFO leave the list unknown; a symlink inside it
    /// (`latest -> ckpt-3`, a file link) adds nothing.
    #[test]
    fn a_symlink_or_special_file_makes_the_stage_list_unknown() {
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
        assert_eq!(hash_stage_files(&linked), None, "a link to a file outside");
        let to_dir = stage("to-dir");
        std::os::unix::fs::symlink(td.path(), to_dir.join("all")).unwrap();
        assert_eq!(
            hash_stage_files(&to_dir),
            None,
            "a link to a folder outside"
        );
        let dangling = stage("dangling");
        std::os::unix::fs::symlink(td.path().join("gone"), dangling.join("x")).unwrap();
        assert_eq!(hash_stage_files(&dangling), None, "a dangling link");
        let fifo = stage("fifo");
        let made = std::process::Command::new("mkfifo")
            .arg(fifo.join("pipe"))
            .status()
            .unwrap();
        assert!(made.success());
        assert_eq!(hash_stage_files(&fifo), None, "a FIFO");
        let latest = stage("latest");
        std::fs::create_dir_all(latest.join("ckpt-3")).unwrap();
        std::fs::write(latest.join("ckpt-3").join("w.bin"), b"w3").unwrap();
        std::os::unix::fs::symlink("ckpt-3", latest.join("latest")).unwrap();
        std::os::unix::fs::symlink("model.bin", latest.join("final.bin")).unwrap();
        let files = hash_stage_files(&latest).expect("a link inside the stage adds nothing");
        let rels: Vec<&str> = files.iter().map(|f| f.rel.as_str()).collect();
        assert_eq!(rels, ["ckpt-3/w.bin", "model.bin"]);
        assert_eq!(hash_stage_files(&stage("plain")).unwrap().len(), 1);
    }
}
