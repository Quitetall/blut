// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! LineageDB — an embedded, queryable index over BLUT's content-addressed runs.
//!
//! ARCHITECTURE (the load-bearing principle): this database is a **rebuildable
//! INDEX**, never the source of truth. The canonical record stays the
//! content-addressed filesystem — per-stage `output.metadata.json` sidecars,
//! the `status.jsonl` lifecycle stream, and (when wired) the trainer
//! `RunManifest`. A corrupt or deleted `lineage.db` is fully recoverable by
//! re-scanning those and re-ingesting (`reindex`). That keeps content-addressing
//! authoritative and the DB derived — unlike a server-DB-as-source-of-truth
//! orchestrator (Dagster/Postgres), a clinical-grade lineage record must be
//! reproducible offline from the bytes themselves.
//!
//! Engine choice: SQLite (already in-binary via `datasets_db`/`conversations`).
//! The query patterns are OLTP point-lookups (`trace <hash>`) + moderate
//! aggregates — SQLite's wheelhouse. WAL mode tolerates CLI readers while a run
//! writes; a single writer (the run loop) appends on Done. DuckDB-class columnar
//! OLAP would be overkill here and a heavy dep; if sweep-analytics over the
//! metric Parquet logs ever needs it, that is a SEPARATE read-only layer.
//!
//! Reliability: every ingest is an idempotent UPSERT, so re-ingesting a run (a
//! `reindex`) is a no-op — safe + repeatable. Schema versioned via
//! `PRAGMA user_version`. Callers treat write failures as fail-soft (warn, never
//! fail the run — the sidecar is canonical).

use std::collections::HashSet;
use std::path::Path;

use rusqlite::{Connection, OpenFlags, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};

pub(crate) mod bridge;
pub(crate) mod custody;
mod diff;
mod graph;
mod ingest;
mod metrics;
mod partition;
mod record;
mod rows;

pub use bridge::FileDigestRow;
pub(crate) use diff::*;
pub use graph::LocalOnly;
pub use ingest::*;
pub use rows::*;

/// Bump when the schema changes in a non-additive way (forces a `reindex`).
/// v2 adds the additive `metrics` (E1) + `gauges` (E2) tables — they
/// materialize on existing v1 DBs via `CREATE TABLE IF NOT EXISTS`, so the
/// 1→2 bump needs NO data migration. v3 (ADR 0096) adds `runs.tenant`; v4
/// (ADR 0090) adds `runs.experiment` + `runs.args_json` so comparisons use an
/// explicit campaign key and report real parameter deltas instead of only an
/// opaque fingerprint. v5 (ADR 0101) adds the partition-status matrix index.
/// The open path uses idempotent column checks before each `ALTER TABLE`.
///
/// Lowercasing the hashes of rows written before ingest lowercased them
/// ([`lowercase_hashes`]) is a data fix, not a schema change, so it keeps v5:
/// it runs, idempotently, on every open for writing. Bumping the version
/// would make every earlier binary refuse the db, and the store fixtures
/// (`tests/fixtures/stores`) pin that an open leaves `user_version` alone.
const SCHEMA_VERSION: i64 = 5;

const CREATE_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS runs (
    job_id             TEXT PRIMARY KEY,
    recipe             TEXT NOT NULL,
    config_fingerprint TEXT,
    git_sha            TEXT,
    started_unix       INTEGER,
    ended_unix         INTEGER,
    outcome            TEXT,
    host               TEXT,
    gpu_name           TEXT,
    ram_gib            INTEGER,
    vram_mib           INTEGER,
    -- ADR 0096: the owning tenant. `default` = the flat/pre-tenancy namespace.
    -- A `clinical`/`restricted` tenant's rows are fail-closed excluded from any
    -- exported graph/card (ADR 0061/0099).
    tenant             TEXT NOT NULL DEFAULT 'default',
    -- Explicit experiment/campaign grouping. NULL legacy rows fall back to the
    -- recipe name in experiment queries.
    experiment         TEXT,
    -- ADR 0090: canonical recipe args persisted at <job>/args.json. Nullable
    -- for legacy/imported runs whose source file predates this index column.
    args_json          TEXT
);
CREATE TABLE IF NOT EXISTS artifacts (
    job_id        TEXT NOT NULL,
    stage_idx     INTEGER NOT NULL,
    stage_name    TEXT NOT NULL,
    content_hash  TEXT NOT NULL,
    kind          TEXT NOT NULL,
    schema_ver    INTEGER NOT NULL,
    sidecar_path  TEXT,
    produced_unix INTEGER,
    -- 1 when this job served the artifact from cache instead of producing it.
    reused        INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (job_id, stage_idx)
);
CREATE INDEX IF NOT EXISTS idx_artifacts_hash ON artifacts(content_hash);
-- PROVENANCE EDGE (data + code + parent, all captured — despite the bare
-- two-hash schema). A node's `input_hash` is the cache key's content digest:
-- it FOLDS its parents' `output_hash`es AND its data-source content hashes,
-- so a single `input_hash`→`output_hash` edge encodes BOTH the parent edge
-- (lineage) AND the data dependency. CODE provenance is carried separately,
-- per-run, on `runs.git_sha` (the launch directory's HEAD); the engine build
-- commit the cache key busts on is in the job's provenance.json, surfaced as
-- `code_freshness`). So (data, code, parent) are each represented; only the
-- FIELD NAMING is terse — no extra columns are needed to recover any of them.
CREATE TABLE IF NOT EXISTS lineage_edges (
    job_id      TEXT NOT NULL,
    to_idx      INTEGER NOT NULL,
    input_hash  TEXT NOT NULL,
    output_hash TEXT NOT NULL,
    PRIMARY KEY (job_id, to_idx, input_hash)
);
CREATE INDEX IF NOT EXISTS idx_edges_output ON lineage_edges(output_hash);
-- v2: the queryable metric store (E1). Folded from status.jsonl StageStep
-- events — a rebuildable INDEX, never the source of truth. `step = -1` is the
-- per-(job,node) FINAL value (the run's headline). `restricted` (additive, no
-- version bump): 1 when the value was drawn from a line marked restricted, or
-- from a track record without the mark; local views read it, no export does
-- (docs/EXPORT_BOUNDARY.md §9). A row an older binary writes, which names no
-- such column, is 1.
CREATE TABLE IF NOT EXISTS metrics (
    job_id     TEXT NOT NULL,
    node_idx   INTEGER NOT NULL,
    step       INTEGER NOT NULL,
    metric     TEXT NOT NULL,
    value      REAL NOT NULL,
    wall_unix  INTEGER,
    restricted INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (job_id, node_idx, step, metric)
);
CREATE INDEX IF NOT EXISTS idx_metrics_metric_val ON metrics(metric, value);
-- v2: system + GPU gauges sampled during a run (E2). `gpu_util` drives the
-- first-class GPU-saturation metric (gpu_saturation / gpu_wasted).
CREATE TABLE IF NOT EXISTS gauges (
    job_id            TEXT NOT NULL,
    node_idx          INTEGER NOT NULL,
    wall_unix         INTEGER NOT NULL,
    gpu_util          REAL,
    gpu_mem_mib       REAL,
    gpu_temp_c        REAL,
    gpu_power_w       REAL,
    host_ram_mib      REAL,
    host_disk_free_mib REAL,
    PRIMARY KEY (job_id, node_idx, wall_unix)
);
-- v5 / ADR 0101: latest materialization record per tenant/set/key. This is a
-- rebuildable index over the append-only partition status log + job lineage,
-- not a new source of truth.
CREATE TABLE IF NOT EXISTS partition_status (
    tenant             TEXT NOT NULL,
    recipe             TEXT NOT NULL,
    partition_set      TEXT NOT NULL,
    partition_key      TEXT NOT NULL,
    job_id              TEXT NOT NULL,
    outcome             TEXT NOT NULL,
    resolved_args_json  TEXT NOT NULL,
    input_fingerprint   TEXT NOT NULL,
    recorded_unix       INTEGER NOT NULL,
    PRIMARY KEY (tenant, recipe, partition_set, partition_key)
);
CREATE INDEX IF NOT EXISTS idx_partition_status_job ON partition_status(job_id);
-- Additive (EX-track-store), no version bump: the parameters a job's track
-- file records, one row per (node, key, origin); a job-wide record has node
-- -1. `value` is the JSON of the value. Folded from track/params.jsonl.
CREATE TABLE IF NOT EXISTS params (
    job_id    TEXT NOT NULL,
    node_idx  INTEGER NOT NULL,
    key       TEXT NOT NULL,
    origin    TEXT NOT NULL,
    stage     TEXT,
    value     TEXT NOT NULL,
    PRIMARY KEY (job_id, node_idx, key, origin)
);
-- Additive (EX-track-store): the stage of each node of a job, for the
-- stage-filtered metric queries.
CREATE TABLE IF NOT EXISTS node_stages (
    job_id    TEXT NOT NULL,
    node_idx  INTEGER NOT NULL,
    stage     TEXT NOT NULL,
    PRIMARY KEY (job_id, node_idx)
);
-- Additive (the export boundary's hash bridge, docs/EXPORT_BOUNDARY.md), no
-- version bump: a bump makes every older binary refuse the db. The plain
-- SHA-256 of each file of an artifact, the domain the dataset registry keys
-- records by, beside the artifact's content id. A content id is in
-- `artifact_digests_known` once its file list is known, which may be empty;
-- `scanner` is the scan that knew it (`bridge::SCAN_VERSION`), and so is
-- `run_custody.scanned` of a run's reads: only the current scan's are
-- trusted.
CREATE TABLE IF NOT EXISTS artifact_digests (
    content_hash TEXT NOT NULL,
    rel          TEXT NOT NULL,
    file_sha256  TEXT NOT NULL,
    PRIMARY KEY (content_hash, rel)
);
CREATE INDEX IF NOT EXISTS idx_digests_sha ON artifact_digests(file_sha256);
CREATE TABLE IF NOT EXISTS artifact_digests_known (
    content_hash TEXT PRIMARY KEY,
    scanner      INTEGER NOT NULL DEFAULT 1
);
-- What each indexed run read, scanned from its job directory at ingest:
-- pinned dataset digests, model hashes, run ids, absolute paths and 64-hex
-- argument leaves. A run with no `run_custody` row was never scanned.
CREATE TABLE IF NOT EXISTS run_custody (
    job_id        TEXT PRIMARY KEY,
    scanned       INTEGER NOT NULL,
    tenant_marked INTEGER NOT NULL,
    data_class    TEXT
);
CREATE TABLE IF NOT EXISTS run_reads (
    job_id TEXT NOT NULL,
    kind   TEXT NOT NULL,
    value  TEXT NOT NULL,
    PRIMARY KEY (job_id, kind, value)
);
CREATE INDEX IF NOT EXISTS idx_reads_value ON run_reads(kind, value);
";

fn table_has_column(conn: &Connection, table: &str, expected: &str) -> Result<bool> {
    let mut stmt = conn
        .prepare(&format!("PRAGMA table_info({table})"))
        .map_err(|e| TrainError::other(format!("table_info({table}): {e}")))?;
    let columns = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|e| TrainError::other(format!("table_info rows: {e}")))?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("table_info collect: {e}")))?;
    Ok(columns.iter().any(|column| column == expected))
}

fn runs_has_column(conn: &Connection, expected: &str) -> Result<bool> {
    table_has_column(conn, "runs", expected)
}

/// Refuse a database that a later binary wrote.
fn refuse_newer_schema(conn: &Connection) -> Result<()> {
    let existing: i64 = conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .map_err(|e| TrainError::other(format!("read user_version: {e}")))?;
    if existing > SCHEMA_VERSION {
        return Err(TrainError::other(format!(
            "lineage.db schema v{existing} is newer than this binary (v{SCHEMA_VERSION}); \
             upgrade blut or `blut lineage reindex` a fresh db"
        )));
    }
    Ok(())
}

/// Whether an artifact or edge row spells a hash with capitals, as a row
/// written before ingest lowercased hashes (2026-06) may. Lookups match
/// lowercased hashes with `=`, so they never see such a row: a restricted
/// run's would not count as a producer, and the export boundary would judge
/// its bytes by the other runs and the dataset registry alone. False for a
/// table that does not exist yet.
fn has_mixed_case_hashes(conn: &Connection) -> Result<bool> {
    let exists = |sql: &str| {
        conn.query_row(sql, [], |r| r.get::<_, bool>(0))
            .map_err(|e| TrainError::other(format!("find mixed-case hashes: {e}")))
    };
    if table_has_column(conn, "artifacts", "content_hash")?
        && exists(
            "SELECT EXISTS(SELECT 1 FROM artifacts WHERE content_hash <> lower(content_hash))",
        )?
    {
        return Ok(true);
    }
    Ok(table_has_column(conn, "lineage_edges", "output_hash")?
        && exists(
            "SELECT EXISTS(SELECT 1 FROM lineage_edges
                 WHERE input_hash <> lower(input_hash) OR output_hash <> lower(output_hash))",
        )?)
}

/// Lowercase every hash in `artifacts` and `lineage_edges` ([`has_mixed_case_hashes`]),
/// in one transaction. Idempotent: a db with no hash in capitals is not
/// written to. An artifact's key does not hold its hash, so its rows never
/// collide. An edge's key holds its input hash: two edges of one job into one
/// node whose input hashes differ only in case collide once lowercased. When
/// they name the same output they are one edge, and one row is kept. When
/// they name different outputs the db is refused: dropping either row would
/// drop a run's claim to have produced those bytes, which the export
/// boundary judges, and the index is rebuilt from the job directories
/// instead.
fn lowercase_hashes(conn: &Connection, path: &Path) -> Result<()> {
    if !has_mixed_case_hashes(conn)? {
        return Ok(());
    }
    let tx = rusqlite::Transaction::new_unchecked(conn, TransactionBehavior::Immediate)
        .map_err(|e| TrainError::other(format!("lowercase hashes: begin: {e}")))?;
    let conflict: Option<(String, i64)> = tx
        .query_row(
            "SELECT a.job_id, a.to_idx FROM lineage_edges a JOIN lineage_edges b
                ON a.job_id = b.job_id AND a.to_idx = b.to_idx
               AND lower(a.input_hash) = lower(b.input_hash) AND a.rowid < b.rowid
             WHERE lower(a.output_hash) <> lower(b.output_hash)
             LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()
        .map_err(|e| TrainError::other(format!("lowercase hashes: find conflicts: {e}")))?;
    if let Some((job, node)) = conflict {
        return Err(TrainError::other(format!(
            "lineage.db at {} holds two edges of job {job} into node {node} whose input hashes \
             differ only in case and whose outputs differ; delete it and run \
             `blut lineage reindex` to rebuild it from the job directories",
            path.display()
        )));
    }
    tx.execute(
        "UPDATE artifacts SET content_hash = lower(content_hash)
         WHERE content_hash <> lower(content_hash)",
        [],
    )
    .map_err(|e| TrainError::other(format!("lowercase artifact hashes: {e}")))?;
    // OR REPLACE: a row that lowercases onto another's key replaces it. Both
    // are the same edge (checked above), so one is kept.
    tx.execute(
        "UPDATE OR REPLACE lineage_edges
         SET input_hash = lower(input_hash), output_hash = lower(output_hash)
         WHERE input_hash <> lower(input_hash) OR output_hash <> lower(output_hash)",
        [],
    )
    .map_err(|e| TrainError::other(format!("lowercase edge hashes: {e}")))?;
    tx.commit()
        .map_err(|e| TrainError::other(format!("lowercase hashes: commit: {e}")))
}

/// Switch the index to WAL, retrying for at most 5 s. Launches that start
/// at once each open the index to record their custody, and each switches a
/// new file. The switch needs the exclusive lock while the others hold the
/// shared one, so waiting could deadlock: SQLite then answers SQLITE_BUSY at
/// once and never calls the busy handler. One opener wins, and the retry
/// finds the file in WAL already.
fn set_wal(conn: &Connection) -> Result<()> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut pause = std::time::Duration::from_millis(5);
    loop {
        match conn.pragma_update(None, "journal_mode", "WAL") {
            Ok(()) => return Ok(()),
            Err(rusqlite::Error::SqliteFailure(error, _))
                if error.code == rusqlite::ErrorCode::DatabaseBusy
                    && std::time::Instant::now() < deadline =>
            {
                std::thread::sleep(pause);
                pause = (pause * 2).min(std::time::Duration::from_millis(100));
            }
            Err(error) => return Err(TrainError::other(format!("set WAL: {error}"))),
        }
    }
}

/// The embedded lineage index.
pub struct LineageDb {
    conn: Connection,
}

impl LineageDb {
    /// Default location: `<data_dir>/lineage.db` (honors `$LAMU_TRAIN_DATA_DIR`).
    pub fn open() -> Result<Self> {
        let dir = crate::paths::data_dir()?;
        std::fs::create_dir_all(&dir)
            .map_err(|e| TrainError::other(format!("mkdir lineage data dir: {e}")))?;
        Self::open_at(dir.join("lineage.db"))
    }

    /// Open (creating + migrating) at an explicit path. Tests pin a tempdir.
    pub fn open_at(path: impl AsRef<Path>) -> Result<Self> {
        let conn = Connection::open(path.as_ref())
            .map_err(|e| TrainError::other(format!("open lineage.db: {e}")))?;
        // WAL: concurrent CLI readers while the run loop writes. busy_timeout:
        // briefly block rather than error on a transient writer lock.
        conn.busy_timeout(std::time::Duration::from_secs(5))
            .map_err(|e| TrainError::other(format!("busy_timeout: {e}")))?;
        set_wal(&conn)?;
        // Migration guard: read the stored version BEFORE stamping. A new file
        // reports 0; a NEWER db (written by a future binary) must error loudly,
        // not get silently re-stamped to this (older) version. Older-than-current
        // is where future migrations would run before the version bump.
        refuse_newer_schema(&conn)?;
        conn.execute_batch(CREATE_SCHEMA)
            .map_err(|e| TrainError::other(format!("create lineage schema: {e}")))?;
        // The custody tables (docs/EXPORT_BOUNDARY.md §5.6): additive, so the
        // schema version is unchanged and an older binary still opens it.
        conn.execute_batch(crate::custody::schema::LINEAGE)
            .map_err(|e| TrainError::other(format!("create lineage custody schema: {e}")))?;
        // v2→v3 (ADR 0096): add `runs.tenant` to a pre-existing v2 db. CREATE
        // TABLE IF NOT EXISTS can't alter an extant table, so ADD COLUMN here.
        // Probe `PRAGMA table_info` for the column rather than string-matching the
        // "duplicate column name" error (locale/SQLite-version fragile).
        let has_tenant = runs_has_column(&conn, "tenant")?;
        if !has_tenant {
            conn.execute(
                "ALTER TABLE runs ADD COLUMN tenant TEXT NOT NULL DEFAULT 'default'",
                [],
            )
            .map_err(|e| TrainError::other(format!("migrate runs.tenant: {e}")))?;
        }
        // v3→v4 (ADR 0090): preserve canonical recipe args for experiment
        // comparisons. Legacy rows remain NULL and compare as "unknown".
        let has_args_json = runs_has_column(&conn, "args_json")?;
        if !has_args_json {
            conn.execute("ALTER TABLE runs ADD COLUMN args_json TEXT", [])
                .map_err(|e| TrainError::other(format!("migrate runs.args_json: {e}")))?;
        }
        if !runs_has_column(&conn, "experiment")? {
            conn.execute("ALTER TABLE runs ADD COLUMN experiment TEXT", [])
                .map_err(|e| TrainError::other(format!("migrate runs.experiment: {e}")))?;
        }
        // Pre-landing v5 development databases may have the additive table
        // without the later input fingerprint. Empty means unverifiable and is
        // therefore surfaced as stale until rematerialized.
        if !table_has_column(&conn, "partition_status", "input_fingerprint")? {
            conn.execute(
                "ALTER TABLE partition_status ADD COLUMN input_fingerprint TEXT NOT NULL DEFAULT ''",
                [],
            )
            .map_err(|e| {
                TrainError::other(format!("migrate partition_status.input_fingerprint: {e}"))
            })?;
        }
        // Additive: a file list an older scan recorded is scan 1, which the
        // export boundary does not trust (`bridge::SCAN_VERSION`).
        if !table_has_column(&conn, "artifact_digests_known", "scanner")? {
            conn.execute(
                "ALTER TABLE artifact_digests_known ADD COLUMN scanner INTEGER NOT NULL DEFAULT 1",
                [],
            )
            .map_err(|e| {
                TrainError::other(format!("migrate artifact_digests_known.scanner: {e}"))
            })?;
        }
        // Additive (EMIT-S1): a metric indexed before the mark was kept is
        // restricted (1) until a reindex folds it again; an export reads
        // only rows that are 0.
        if !table_has_column(&conn, "metrics", "restricted")? {
            conn.execute(
                "ALTER TABLE metrics ADD COLUMN restricted INTEGER NOT NULL DEFAULT 1",
                [],
            )
            .map_err(|e| TrainError::other(format!("migrate metrics.restricted: {e}")))?;
        }
        // Additive: rows indexed before it read as produced (0) until reindexed.
        if !table_has_column(&conn, "artifacts", "reused")? {
            conn.execute(
                "ALTER TABLE artifacts ADD COLUMN reused INTEGER NOT NULL DEFAULT 0",
                [],
            )
            .map_err(|e| TrainError::other(format!("migrate artifacts.reused: {e}")))?;
        }
        lowercase_hashes(&conn, path.as_ref())?;
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)
            .map_err(|e| TrainError::other(format!("set user_version: {e}")))?;
        Ok(Self { conn })
    }

    /// Mirror a job's custody record into the index's custody tables
    /// (docs/EXPORT_BOUNDARY.md §5.6): [`crate::custody::schema::mirror`].
    pub fn mirror_custody(
        &self,
        record: &crate::custody::CustodyRecordV2,
        record_digest: &str,
        effective: crate::custody::VerdictWord,
    ) -> Result<()> {
        crate::custody::schema::mirror(&self.conn, record, record_digest, effective)
    }

    /// The folder the index file lies in: the data directory its stores
    /// share (`export::Stores` keeps `lineage.db` in it), where the sweep
    /// writes `custody-validated.json`. `None` in memory.
    pub(crate) fn data_dir(&self) -> Option<std::path::PathBuf> {
        self.conn
            .path()
            .filter(|path| !path.is_empty())
            .and_then(|path| Path::new(path).parent().map(Path::to_path_buf))
    }

    /// An empty index in memory: what an export judges against when this host
    /// has no lineage index (nothing was produced, so only the registries
    /// speak).
    pub fn empty() -> Result<Self> {
        Self::open_at(":memory:")
    }

    /// Open the index at `path` for reading. `None` when there is no file; it is
    /// never created and never migrated. A newer schema is refused, as by
    /// [`open_at`](Self::open_at), and so is a db that still holds hashes in
    /// capitals, which only an open for writing lowercases: read as they are,
    /// a restricted run's rows would not count at the export boundary.
    pub fn open_read_only_at(path: impl AsRef<Path>) -> Result<Option<Self>> {
        let path = path.as_ref();
        let exists = path
            .try_exists()
            .map_err(|e| TrainError::other(format!("find {}: {e}", path.display())))?;
        if !exists {
            return Ok(None);
        }
        let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
            .map_err(|e| TrainError::other(format!("open lineage.db: {e}")))?;
        conn.busy_timeout(std::time::Duration::from_secs(5))
            .map_err(|e| TrainError::other(format!("busy_timeout: {e}")))?;
        refuse_newer_schema(&conn)?;
        if has_mixed_case_hashes(&conn)? {
            return Err(TrainError::other(format!(
                "lineage.db at {} holds hashes written before ingest lowercased them; \
                 `blut lineage reindex` migrates it",
                path.display()
            )));
        }
        Ok(Some(Self { conn }))
    }

    /// A run's provenance row by job id.
    ///
    /// Unfiltered, so a local view: export code reaches it only through
    /// [`crate::export::ExportBoundary`], which judges what it returns
    /// (docs/EXPORT_BOUNDARY.md).
    pub fn get_run(&self, job_id: &str) -> Result<Option<RunRow>> {
        self.conn
            .query_row(
                "SELECT job_id, recipe, config_fingerprint, git_sha, started_unix, ended_unix,
                        outcome, host, gpu_name, ram_gib, vram_mib, tenant, experiment, args_json
                 FROM runs WHERE job_id = ?1",
                params![job_id],
                row_to_run,
            )
            .optional()
            .map_err(|e| TrainError::other(format!("get_run {job_id}: {e}")))
    }

    /// All recorded runs (newest started first). Used by `blut schedule sla check` (ADR
    /// 0094) to evaluate SLA rules over every run's timing — a pure read.
    ///
    /// Unfiltered, so a local view: export code reaches it only through
    /// [`crate::export::ExportBoundary`], which judges what it returns
    /// (docs/EXPORT_BOUNDARY.md).
    pub fn all_runs(&self) -> Result<Vec<RunRow>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT job_id, recipe, config_fingerprint, git_sha, started_unix, ended_unix,
                        outcome, host, gpu_name, ram_gib, vram_mib, tenant, experiment, args_json
                 FROM runs ORDER BY started_unix DESC",
            )
            .map_err(|e| TrainError::other(format!("all_runs prepare: {e}")))?;
        let rows = stmt
            .query_map([], row_to_run)
            .map_err(|e| TrainError::other(format!("all_runs query: {e}")))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("all_runs collect: {e}")))
    }

    /// Newest runs for one explicit experiment in exactly one tenant. Legacy
    /// rows with no marker use their recipe name as the experiment key.
    /// The tenant predicate is part of the SQL, not a caller-side filter, so a
    /// restricted run cannot enter another tenant's comparison candidate set.
    pub fn runs_for_experiment_tenant(
        &self,
        experiment: &str,
        tenant: &str,
        limit: usize,
    ) -> Result<Vec<RunRow>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT job_id, recipe, config_fingerprint, git_sha, started_unix, ended_unix,
                        outcome, host, gpu_name, ram_gib, vram_mib, tenant, experiment, args_json
                 FROM runs
                 WHERE COALESCE(experiment, recipe) = ?1 AND tenant = ?2
                 ORDER BY COALESCE(started_unix, 0) DESC, job_id DESC
                 LIMIT ?3",
            )
            .map_err(|e| TrainError::other(format!("prepare experiment runs: {e}")))?;
        stmt.query_map(params![experiment, tenant, limit as i64], row_to_run)
            .map_err(|e| TrainError::other(format!("query experiment runs: {e}")))?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("collect experiment runs: {e}")))
    }

    /// Sorted unique input identities recorded for a run. Each input hash folds
    /// parent and data-source content identity per the lineage-edge contract.
    ///
    /// Unfiltered, so a local view: export code reaches it only through
    /// [`crate::export::ExportBoundary`], which judges what it returns
    /// (docs/EXPORT_BOUNDARY.md).
    pub fn input_hashes_for_run(&self, job_id: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT DISTINCT input_hash FROM lineage_edges
                 WHERE job_id = ?1 ORDER BY input_hash",
            )
            .map_err(|e| TrainError::other(format!("prepare run inputs: {e}")))?;
        stmt.query_map(params![job_id], |row| row.get::<_, String>(0))
            .map_err(|e| TrainError::other(format!("query run inputs: {e}")))?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("collect run inputs: {e}")))
    }

    /// The edges `job_id` recorded, each `(input, output)`, sorted: what an
    /// export's run diff draws its input hashes from, an edge at a time
    /// (docs/EXPORT_BOUNDARY.md §8).
    pub(crate) fn edges_of_run(&self, job_id: &str) -> Result<Vec<(String, String)>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT DISTINCT input_hash, output_hash FROM lineage_edges
                 WHERE job_id = ?1 ORDER BY input_hash, output_hash",
            )
            .map_err(|e| TrainError::other(format!("prepare run edges: {e}")))?;
        stmt.query_map(params![job_id], |row| Ok((row.get(0)?, row.get(1)?)))
            .map_err(|e| TrainError::other(format!("query run edges: {e}")))?
            .collect::<rusqlite::Result<Vec<_>>>()
            .map_err(|e| TrainError::other(format!("collect run edges: {e}")))
    }

    /// Number of indexed runs (for `reindex` reporting + tests).
    pub fn run_count(&self) -> Result<i64> {
        self.conn
            .query_row("SELECT COUNT(*) FROM runs", [], |r| r.get(0))
            .map_err(|e| TrainError::other(format!("run_count: {e}")))
    }
}

fn row_to_run(row: &rusqlite::Row) -> rusqlite::Result<RunRow> {
    Ok(RunRow {
        job_id: row.get(0)?,
        recipe: row.get(1)?,
        config_fingerprint: row.get(2)?,
        git_sha: row.get(3)?,
        started_unix: row.get(4)?,
        ended_unix: row.get(5)?,
        outcome: row.get(6)?,
        host: row.get(7)?,
        gpu_name: row.get(8)?,
        ram_gib: row.get(9)?,
        vram_mib: row.get(10)?,
        tenant: row.get(11)?,
        experiment: row.get(12)?,
        args_json: row.get(13)?,
    })
}

fn row_to_artifact(row: &rusqlite::Row) -> rusqlite::Result<ArtifactRow> {
    Ok(ArtifactRow {
        job_id: row.get(0)?,
        stage_idx: row.get(1)?,
        stage_name: row.get(2)?,
        content_hash: row.get(3)?,
        kind: row.get(4)?,
        schema_ver: row.get(5)?,
        sidecar_path: row.get(6)?,
        produced_unix: row.get(7)?,
    })
}

#[cfg(test)]
mod tests;
