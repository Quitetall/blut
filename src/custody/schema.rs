// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The custody DDL (docs/EXPORT_BOUNDARY.md §5.5, §5.6). Every statement is
//! `IF NOT EXISTS`, so it is idempotent, and additive: an older binary
//! still opens what this wrote, and this opens what an older binary wrote.
//!
//! - [`LINEAGE`]: the lineage index's custody tables, created by
//!   `LineageDb::open_at`, and [`mirror`], the one writer of their rows.
//! - [`install`]: the dataset registry's and the model registry's tables,
//!   and the triggers that bump a store's restriction epoch and write a
//!   change row on every insert, update and delete of a table the
//!   predicate reads, whoever writes it. [`restriction_epoch`] is unknown
//!   (`None`) while any of them is missing. Each store also holds the
//!   generation nonce its custody tables were created with
//!   ([`store_generation`]), and [`change_history`] digests its change rows
//!   up to an epoch: a store replaced in place, or restored from a backup,
//!   shows in one or the other (§5.7).

use rusqlite::{Connection, OptionalExtension as _, params};

use super::{CustodyRecordV2, Grant, Read, VerdictWord};
use crate::error::{Result, TrainError};

/// The lineage index's custody tables (§5.6): `custody_records`, and the
/// reads and grants of each record, indexed for prefix queries. [`mirror`]
/// writes a record's rows:
///
/// - `custody_reads.kind` is the read's kind (`path`, `write`, `record`,
///   `run`, `hash`, `model`, `url`); a write target's value is its ancestor
///   joined with the rest, so a prefix query finds it as a path.
/// - `custody_grants.kind` is `record` (the id) and `sha256` (its bytes)
///   for a record grant, `root`, `url`, `job`, `hash` and `job` (its
///   `via_job`) for a hash grant, and `self`.
/// - `custody_pending` holds each job the mirror stopped holding Open until
///   a sweep has re-judged what rests on it (§9).
pub const LINEAGE: &str = "
CREATE TABLE IF NOT EXISTS custody_records (
    job_id        TEXT PRIMARY KEY,
    schema        TEXT NOT NULL,
    judge         INTEGER NOT NULL,
    verdict       TEXT NOT NULL,
    effective     TEXT NOT NULL,
    tenant        TEXT NOT NULL,
    record_digest TEXT NOT NULL,
    inputs_digest TEXT NOT NULL,
    epoch         INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS custody_reads (
    job_id TEXT NOT NULL,
    kind   TEXT NOT NULL,
    value  TEXT NOT NULL,
    PRIMARY KEY (job_id, kind, value)
);
CREATE INDEX IF NOT EXISTS idx_custody_reads_value ON custody_reads(kind, value);
CREATE TABLE IF NOT EXISTS custody_grants (
    job_id TEXT NOT NULL,
    kind   TEXT NOT NULL,
    value  TEXT NOT NULL,
    PRIMARY KEY (job_id, kind, value)
);
CREATE INDEX IF NOT EXISTS idx_custody_grants_value ON custody_grants(kind, value);
CREATE TABLE IF NOT EXISTS custody_pending (
    job_id TEXT PRIMARY KEY
);
";

/// Mirror a job's custody record into the lineage index (§5.6): its row in
/// `custody_records`, with `record_digest` (the SHA-256 of its bytes) and
/// its `effective` custody, and its reads and grants. One transaction.
/// [`super::record::record_launch`] calls it before the run starts, so the
/// sweep's prefix queries see a running job (§9); ingest and reindex call
/// it again from the job directory. The index keeps one record per job: a
/// row with another record digest is refused. A job it stops holding Open
/// (an ingest of a log a runtime gate tightened) is left pending, in the
/// same transaction, for the sweep to reach what rests on it, and so is a
/// record new to the index that is not Open (a Restricted launch: the
/// jobs that read around the jobs root read its directory). It never
/// loosens a row that holds the job restricted: an owner's attestation or
/// rejudge opens it (`LineageDb::set_custody_effective`).
pub fn mirror(
    conn: &Connection,
    record: &CustodyRecordV2,
    record_digest: &str,
    effective: VerdictWord,
) -> Result<()> {
    let fail = |e: rusqlite::Error| TrainError::other(format!("mirror custody record: {e}"));
    let word = |verdict: VerdictWord| match verdict {
        VerdictWord::Open => "open",
        VerdictWord::Restricted => "restricted",
    };
    let text = |path: &std::path::Path| {
        path.to_str().map(str::to_string).ok_or_else(|| {
            TrainError::other(format!(
                "mirror custody record: {} is not UTF-8",
                path.display()
            ))
        })
    };
    // IMMEDIATE: the write lock is taken (waiting out the busy timeout) when
    // the transaction begins. A deferred one reads first, and its upgrade
    // to a writer fails at once with "database is locked" when launches
    // record their custody at the same time.
    let tx = rusqlite::Transaction::new_unchecked(conn, rusqlite::TransactionBehavior::Immediate)
        .map_err(fail)?;
    let held: Option<(String, String)> = tx
        .query_row(
            "SELECT record_digest, effective FROM custody_records WHERE job_id = ?1",
            params![record.job_id],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()
        .map_err(fail)?;
    if held.as_ref().is_some_and(|(held, _)| held != record_digest) {
        return Err(TrainError::other(format!(
            "mirror custody record: the index holds another record for job {}",
            record.job_id
        )));
    }
    // A mirror never loosens (G13): a reindex or an ingest that read the
    // log before a sweep revoked the job would write its stale Open over
    // the revocation. Only an owner's act opens a job the mirror holds
    // restricted, and it sets the word itself (`set_custody_effective`).
    let new_row = held.is_none();
    let effective = match held {
        Some((_, word)) if word != "open" => VerdictWord::Restricted,
        _ => effective,
    };
    leave_pending(&tx, &record.job_id, effective)?;
    // A record new to the index that is not Open is a job directory that
    // is not Open, new under the jobs root: an Open job whose reads lie at
    // or around the root reads it (§6.2 item 5), and the predicate
    // withholds that job from now on. It is left pending, so the next
    // sweep re-judges what reads around it (STATE-5).
    if new_row && effective != VerdictWord::Open {
        tx.execute(
            "INSERT OR IGNORE INTO custody_pending (job_id) VALUES (?1)",
            params![record.job_id],
        )
        .map_err(fail)?;
    }
    tx.execute(
        "INSERT OR REPLACE INTO custody_records (job_id, schema, judge, verdict, effective, \
         tenant, record_digest, inputs_digest, epoch) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
        params![
            record.job_id,
            record.schema,
            record.judge,
            word(record.verdict),
            word(effective),
            record.tenant,
            record_digest,
            record.inputs_digest,
            i64::try_from(record.restriction_epoch)
                .map_err(|_| TrainError::other("mirror custody record: epoch out of range"))?,
        ],
    )
    .map_err(fail)?;
    for table in ["custody_reads", "custody_grants"] {
        tx.execute(
            &format!("DELETE FROM {table} WHERE job_id = ?1"),
            params![record.job_id],
        )
        .map_err(fail)?;
    }
    for read in &record.reads {
        let (kind, value) = match read {
            Read::Path { value, .. } => ("path", text(value)?),
            Read::Write { value, rest } => ("write", text(&value.join(rest))?),
            Read::Record { value } => ("record", value.clone()),
            Read::Run { value } => ("run", value.clone()),
            Read::Hash { value } => ("hash", value.clone()),
            Read::Model { value } => ("model", value.clone()),
            Read::Url { value } => ("url", value.clone()),
        };
        tx.execute(
            "INSERT OR IGNORE INTO custody_reads (job_id, kind, value) VALUES (?1, ?2, ?3)",
            params![record.job_id, kind, value],
        )
        .map_err(fail)?;
    }
    for grant in &record.grants {
        let rows = match grant {
            Grant::Record { id, sha256 } => {
                vec![("record", id.clone()), ("sha256", sha256.clone())]
            }
            Grant::Root(root) => vec![("root", text(root)?)],
            Grant::Url(prefix) => vec![("url", prefix.clone())],
            Grant::Job(job) => vec![("job", job.clone())],
            Grant::Hash { h, via_job } => vec![("hash", h.clone()), ("job", via_job.clone())],
            Grant::OwnJob => vec![("self", String::new())],
        };
        for (kind, value) in rows {
            tx.execute(
                "INSERT OR IGNORE INTO custody_grants (job_id, kind, value) VALUES (?1, ?2, ?3)",
                params![record.job_id, kind, value],
            )
            .map_err(fail)?;
        }
    }
    tx.commit().map_err(fail)
}

/// Before `job`'s effective custody in the mirror is set to `effective`,
/// within the caller's transaction: when the mirror holds it Open and it
/// is set Restricted, leave it in `custody_pending`, which only a sweep
/// that has re-judged what rests on it clears (§9).
pub(crate) fn leave_pending(conn: &Connection, job: &str, effective: VerdictWord) -> Result<()> {
    if effective == VerdictWord::Open {
        return Ok(());
    }
    conn.execute(
        "INSERT OR IGNORE INTO custody_pending (job_id)
         SELECT job_id FROM custody_records WHERE job_id = ?1 AND effective = 'open'",
        params![job],
    )
    .map(drop)
    .map_err(|e| TrainError::other(format!("leave {job} pending: {e}")))
}

/// The epoch, generation and change tables every registry store carries.
const EPOCH: &str = "
CREATE TABLE IF NOT EXISTS blut_restriction_epoch (
    id    INTEGER PRIMARY KEY CHECK (id = 1),
    epoch INTEGER NOT NULL
);
INSERT OR IGNORE INTO blut_restriction_epoch (id, epoch) VALUES (1, 0);
CREATE TABLE IF NOT EXISTS blut_store_generation (
    id    INTEGER PRIMARY KEY CHECK (id = 1),
    nonce TEXT NOT NULL
);
INSERT OR IGNORE INTO blut_store_generation (id, nonce) VALUES (1, lower(hex(randomblob(16))));
CREATE TABLE IF NOT EXISTS blut_registry_changes (
    epoch  INTEGER NOT NULL,
    tbl    TEXT NOT NULL,
    row    TEXT NOT NULL,
    sha256 TEXT,
    path   TEXT,
    name   TEXT
);
CREATE INDEX IF NOT EXISTS idx_blut_registry_changes_epoch ON blut_registry_changes(epoch);
";

/// The dataset registry's own additions (§5.5).
const REGISTRY: &str = "
CREATE TABLE IF NOT EXISTS open_roots (
    kind     TEXT NOT NULL CHECK (kind IN ('path', 'url')),
    value    TEXT NOT NULL,
    note     TEXT,
    added_at INTEGER NOT NULL,
    PRIMARY KEY (kind, value)
);
CREATE TABLE IF NOT EXISTS judged_env (
    name TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS dataset_stat (
    sha256   TEXT PRIMARY KEY,
    dev      INTEGER NOT NULL,
    ino      INTEGER NOT NULL,
    size     INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL
);
";

/// A registry store the triggers watch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    /// The dataset registry (`datasets.db`): `datasets`, `dataset_refs`,
    /// `open_roots`, `judged_env`.
    Registry,
    /// The model registry (`registry.db`): `models`.
    Models,
}

/// A watched table, and how a change row names a row of it: its key, and
/// the content hash, path and name it carries (SQL over `{r}`, the row).
struct Watched {
    table: &'static str,
    row: &'static str,
    sha256: &'static str,
    path: &'static str,
    name: &'static str,
}

const REGISTRY_TABLES: &[Watched] = &[
    Watched {
        table: "datasets",
        row: "{r}.id",
        sha256: "{r}.sha256",
        path: "{r}.source_path",
        name: "{r}.name",
    },
    Watched {
        table: "dataset_refs",
        row: "{r}.tenant || '/' || {r}.name || '@' || {r}.version",
        sha256: "{r}.manifest_sha256",
        path: "NULL",
        name: "{r}.name",
    },
    Watched {
        table: "open_roots",
        row: "{r}.kind || ':' || {r}.value",
        sha256: "NULL",
        path: "CASE {r}.kind WHEN 'path' THEN {r}.value END",
        name: "NULL",
    },
    Watched {
        table: "judged_env",
        row: "{r}.name",
        sha256: "NULL",
        path: "NULL",
        name: "{r}.name",
    },
];

const MODEL_TABLES: &[Watched] = &[Watched {
    table: "models",
    row: "{r}.model_hash",
    sha256: "{r}.model_hash",
    path: "{r}.source",
    name: "{r}.name",
}];

/// The trigger version: a changed trigger body takes a new name, so
/// `IF NOT EXISTS` never keeps a stale one.
const TRIGGER_VERSION: u32 = 1;

impl Store {
    fn tables(self) -> &'static [Watched] {
        match self {
            Self::Registry => REGISTRY_TABLES,
            Self::Models => MODEL_TABLES,
        }
    }

    /// Every trigger the store must carry, by name and SQL.
    fn triggers(self) -> Vec<(String, String)> {
        let mut triggers = Vec::new();
        for watched in self.tables() {
            for (event, suffix, rows) in [
                ("INSERT", "ai", &["NEW"][..]),
                ("UPDATE", "au", &["OLD", "NEW"][..]),
                ("DELETE", "ad", &["OLD"][..]),
            ] {
                let name = format!("blut_epoch_v{TRIGGER_VERSION}_{}_{suffix}", watched.table);
                let mut body = String::from(
                    "UPDATE blut_restriction_epoch SET epoch = epoch + 1 WHERE id = 1;\n",
                );
                for r in rows {
                    let column = |sql: &str| sql.replace("{r}", r);
                    body.push_str(&format!(
                        "INSERT INTO blut_registry_changes (epoch, tbl, row, sha256, path, name) \
                         VALUES ((SELECT epoch FROM blut_restriction_epoch WHERE id = 1), '{}', \
                         COALESCE({}, ''), {}, {}, {});\n",
                        watched.table,
                        column(watched.row),
                        column(watched.sha256),
                        column(watched.path),
                        column(watched.name),
                    ));
                }
                let sql = format!(
                    "CREATE TRIGGER IF NOT EXISTS {name} AFTER {event} ON {table} \
                     FOR EACH ROW BEGIN\n{body}END;",
                    table = watched.table,
                );
                triggers.push((name, sql));
            }
        }
        triggers
    }
}

/// Create `store`'s custody tables and triggers on `conn`, and the tables
/// the triggers watch when they are missing (each by its owner's DDL).
///
/// A store installed before whose triggers are missing or not this build's
/// (a table rebuild drops the triggers on it) may have been written to
/// while nothing recorded the write: no epoch moved, no change row. Its
/// triggers are put back and its generation rotated in one transaction, so
/// every validation of it is stale and the next sweep is full (§9, R2.9);
/// a reader sees either the store without them (no epoch: it holds) or
/// the store with them and a new generation.
pub fn install(conn: &Connection, store: Store) -> Result<()> {
    let ddl = |sql: &str| {
        conn.execute_batch(sql)
            .map_err(|e| TrainError::other(format!("create custody schema: {e}")))
    };
    match store {
        Store::Registry => {
            ddl(crate::datasets_db::CREATE_SCHEMA)?;
            crate::dataset_registry::ensure_schema(conn)?;
            ddl(REGISTRY)?;
        }
        Store::Models => ddl(crate::model_registry::CREATE_SCHEMA)?,
    }
    let installed_before = in_schema(conn, "table", "blut_restriction_epoch")?;
    ddl(EPOCH)?;
    if !installed_before {
        for (_, sql) in store.triggers() {
            ddl(&sql)?;
        }
        return Ok(());
    }
    if triggers_hold(conn, store)? {
        return Ok(());
    }
    ddl("BEGIN IMMEDIATE")?;
    let repaired = (|| {
        for (name, sql) in store.triggers() {
            if trigger_sql(conn, &name)?.as_deref() != Some(stored_form(&sql).as_str()) {
                ddl(&format!("DROP TRIGGER IF EXISTS {name}"))?;
                ddl(&sql)?;
            }
        }
        ddl("UPDATE blut_store_generation SET nonce = lower(hex(randomblob(16))) WHERE id = 1")
    })();
    match repaired {
        Ok(()) => ddl("COMMIT"),
        Err(error) => {
            let _ = conn.execute_batch("ROLLBACK");
            Err(error)
        }
    }
}

/// Whether `sqlite_master` holds an entry of `kind` named `name`.
fn in_schema(conn: &Connection, kind: &str, name: &str) -> Result<bool> {
    conn.query_row(
        "SELECT 1 FROM sqlite_master WHERE type = ?1 AND name = ?2",
        params![kind, name],
        |_| Ok(()),
    )
    .optional()
    .map(|found| found.is_some())
    .map_err(|e| TrainError::other(format!("read custody schema: {e}")))
}

/// The SQL `sqlite_master` holds for the trigger `name`, if any.
fn trigger_sql(conn: &Connection, name: &str) -> Result<Option<String>> {
    conn.query_row(
        "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?1",
        params![name],
        |row| row.get::<_, Option<String>>(0),
    )
    .optional()
    .map(Option::flatten)
    .map_err(|e| TrainError::other(format!("read custody schema: {e}")))
}

/// The text SQLite keeps of a `CREATE TRIGGER IF NOT EXISTS` statement: the
/// statement without its `IF NOT EXISTS` and its closing `;`.
fn stored_form(sql: &str) -> String {
    sql.replacen("CREATE TRIGGER IF NOT EXISTS ", "CREATE TRIGGER ", 1)
        .trim_end()
        .trim_end_matches(';')
        .to_string()
}

/// Whether every trigger `store` must carry is present, as this build
/// writes it.
fn triggers_hold(conn: &Connection, store: Store) -> Result<bool> {
    for (name, sql) in store.triggers() {
        if trigger_sql(conn, &name)?.as_deref() != Some(stored_form(&sql).as_str()) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `store`'s restriction epoch: `None` (unknown) when its epoch table is
/// missing, or any of its triggers is missing or not as this build writes
/// it, so a reader holds (§9).
pub fn restriction_epoch(conn: &Connection, store: Store) -> Result<Option<u64>> {
    if !in_schema(conn, "table", "blut_restriction_epoch")? || !triggers_hold(conn, store)? {
        return Ok(None);
    }
    let epoch: Option<i64> = conn
        .query_row(
            "SELECT epoch FROM blut_restriction_epoch WHERE id = 1",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| TrainError::other(format!("read restriction epoch: {e}")))?;
    Ok(epoch.and_then(|epoch| u64::try_from(epoch).ok()))
}

/// The generation nonce the store's custody tables were created with:
/// another file in its place, even one at a later epoch, has another.
/// `None` for a store an older binary installed.
pub fn store_generation(conn: &Connection) -> Result<Option<String>> {
    let fail = |e: rusqlite::Error| TrainError::other(format!("read store generation: {e}"));
    let present = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'blut_store_generation'",
            [],
            |_| Ok(()),
        )
        .optional()
        .map_err(fail)?
        .is_some();
    if !present {
        return Ok(None);
    }
    conn.query_row(
        "SELECT nonce FROM blut_store_generation WHERE id = 1",
        [],
        |row| row.get(0),
    )
    .optional()
    .map_err(fail)
}

/// A digest of the store's change rows up to `epoch`, in a fixed order:
/// equal only while the store holds the history a validation at `epoch`
/// covered. A store restored from a backup of itself, then written to
/// until its epoch is back, holds another.
pub fn change_history(conn: &Connection, epoch: u64) -> Result<String> {
    use sha2::Digest as _;
    let fail = |e: rusqlite::Error| TrainError::other(format!("read registry changes: {e}"));
    let through = i64::try_from(epoch).map_err(|_| TrainError::other("epoch out of range"))?;
    let mut statement = conn
        .prepare(
            "SELECT epoch, tbl, row, sha256, path, name FROM blut_registry_changes \
             WHERE epoch <= ?1 ORDER BY epoch, tbl, row, sha256, path, name",
        )
        .map_err(fail)?;
    let mut rows = statement.query(params![through]).map_err(fail)?;
    let mut digest = sha2::Sha256::new();
    while let Some(row) = rows.next().map_err(fail)? {
        digest.update(row.get::<_, i64>(0).map_err(fail)?.to_le_bytes());
        for column in 1..6 {
            match row.get::<_, Option<String>>(column).map_err(fail)? {
                None => digest.update([0u8]),
                Some(text) => {
                    digest.update([1u8]);
                    digest.update((text.len() as u64).to_le_bytes());
                    digest.update(text.as_bytes());
                }
            }
        }
    }
    Ok(faster_hex::hex_string(&digest.finalize()))
}

/// One change row: what a watched table's write touched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Change {
    pub epoch: u64,
    pub table: String,
    pub row: String,
    pub sha256: Option<String>,
    pub path: Option<String>,
    pub name: Option<String>,
}

/// Every change row written after `epoch`, oldest first.
pub fn changes_since(conn: &Connection, epoch: u64) -> Result<Vec<Change>> {
    let fail = |e: rusqlite::Error| TrainError::other(format!("read registry changes: {e}"));
    let after = i64::try_from(epoch).map_err(|_| TrainError::other("epoch out of range"))?;
    let mut statement = conn
        .prepare(
            "SELECT epoch, tbl, row, sha256, path, name FROM blut_registry_changes \
             WHERE epoch > ?1 ORDER BY epoch, rowid",
        )
        .map_err(fail)?;
    let rows = statement
        .query_map(params![after], |row| {
            Ok(Change {
                epoch: u64::try_from(row.get::<_, i64>(0)?).unwrap_or(0),
                table: row.get(1)?,
                row: row.get(2)?,
                sha256: row.get(3)?,
                path: row.get(4)?,
                name: row.get(5)?,
            })
        })
        .map_err(fail)?;
    rows.collect::<std::result::Result<_, _>>().map_err(fail)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Load a dump an older binary wrote into a fresh file.
    fn load(path: &std::path::Path, dump: &str) {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(dump).unwrap();
    }

    fn tables(conn: &Connection) -> Vec<(String, String)> {
        let mut statement = conn
            .prepare("SELECT name, sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name")
            .unwrap();
        statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .map(std::result::Result::unwrap)
            .collect()
    }

    fn count(conn: &Connection, sql: &str) -> i64 {
        conn.query_row(sql, [], |row| row.get(0)).unwrap()
    }

    /// The DDL opens what an older binary wrote, keeps every row and
    /// object, is idempotent, and the triggers bump the epoch and write a
    /// change row on every write of a watched table, by any writer.
    #[test]
    fn schema_is_additive() {
        let dir = tempfile::tempdir().unwrap();

        // The lineage index an older binary wrote opens; its tables gain the
        // custody tables and lose nothing.
        let lineage = dir.path().join("lineage.db");
        load(
            &lineage,
            include_str!("../../tests/fixtures/stores/lineage_v5.sql"),
        );
        let before = tables(&Connection::open(&lineage).unwrap());
        let runs = count(
            &Connection::open(&lineage).unwrap(),
            "SELECT COUNT(*) FROM runs",
        );
        for _ in 0..2 {
            crate::lineage_db::LineageDb::open_at(&lineage).unwrap();
        }
        let conn = Connection::open(&lineage).unwrap();
        let after = tables(&conn);
        // Its own migrations may add columns; nothing goes.
        for (name, _) in &before {
            assert!(after.iter().any(|(n, _)| n == name), "{name} went");
        }
        for name in ["custody_records", "custody_reads", "custody_grants"] {
            assert!(after.iter().any(|(n, _)| n == name), "{name}");
        }
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM runs"), runs);
        assert_eq!(count(&conn, "PRAGMA user_version"), 5);

        // The model registry an older binary wrote.
        let models = dir.path().join("registry.db");
        load(
            &models,
            include_str!("../../tests/fixtures/stores/registry_v03.sql"),
        );
        let conn = Connection::open(&models).unwrap();
        let before = tables(&conn);
        let rows = count(&conn, "SELECT COUNT(*) FROM models");
        assert_eq!(restriction_epoch(&conn, Store::Models).unwrap(), None);
        install(&conn, Store::Models).unwrap();
        install(&conn, Store::Models).unwrap();
        let after = tables(&conn);
        for table in &before {
            assert!(after.contains(table), "{} changed", table.0);
        }
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM models"), rows);
        assert_eq!(restriction_epoch(&conn, Store::Models).unwrap(), Some(0));
        crate::model_registry::open_at(&models).unwrap();
        conn.execute(
            "INSERT INTO models (model_hash, name, tenant, source, created_at) \
             VALUES ('h1', 'm', 'research/dev', '/srv/m.gguf', 0)",
            [],
        )
        .unwrap();
        conn.execute("UPDATE models SET name = 'n' WHERE model_hash = 'h1'", [])
            .unwrap();
        conn.execute("DELETE FROM models WHERE model_hash = 'h1'", [])
            .unwrap();
        assert_eq!(restriction_epoch(&conn, Store::Models).unwrap(), Some(3));
        let changes = changes_since(&conn, 0).unwrap();
        let named: Vec<_> = changes
            .iter()
            .map(|c| (c.epoch, c.table.as_str(), c.row.as_str(), c.name.as_deref()))
            .collect();
        assert_eq!(
            named,
            [
                (1, "models", "h1", Some("m")),
                (2, "models", "h1", Some("m")),
                (2, "models", "h1", Some("n")),
                (3, "models", "h1", Some("n")),
            ]
        );
        assert_eq!(changes[0].path.as_deref(), Some("/srv/m.gguf"));

        // The dataset registry the previous release wrote, as a box that
        // never pinned has it (no `dataset_refs`): it keeps every row and
        // object, the install creates `dataset_refs`, and the current
        // binary opens it.
        let registry = dir.path().join("datasets.db");
        load(
            &registry,
            include_str!("../../tests/fixtures/stores/datasets_v04.sql"),
        );
        let conn = Connection::open(&registry).unwrap();
        let before = tables(&conn);
        assert!(!before.iter().any(|(name, _)| name == "dataset_refs"));
        let rows = count(&conn, "SELECT COUNT(*) FROM datasets");
        assert_eq!(rows, 2);
        assert_eq!(restriction_epoch(&conn, Store::Registry).unwrap(), None);
        install(&conn, Store::Registry).unwrap();
        let installed = tables(&conn);
        for table in &before {
            assert!(installed.contains(table), "{} changed", table.0);
        }
        assert!(installed.iter().any(|(name, _)| name == "dataset_refs"));
        install(&conn, Store::Registry).unwrap();
        assert_eq!(tables(&conn), installed);
        assert_eq!(count(&conn, "SELECT COUNT(*) FROM datasets"), rows);
        crate::datasets_db::open_at(&registry).unwrap();
        assert_eq!(restriction_epoch(&conn, Store::Registry).unwrap(), Some(0));
        // Raw SQL, as another writer of the database would.
        let writes = [
            "INSERT INTO datasets (id, name, kind, source_path, sha256, n_examples, created_at) \
             VALUES ('d1', 'ward', 'jsonl', '/srv/ward.jsonl', 'aa', 1, 0)",
            "UPDATE datasets SET metadata = '{\"clinical\":true}' WHERE id = 'd1'",
            "INSERT INTO dataset_refs VALUES ('research/dev', 'ward', 'v1', 'd1', 'aa', 0, 0)",
            "UPDATE dataset_refs SET clinical = 1",
            "DELETE FROM dataset_refs",
            "INSERT INTO open_roots VALUES ('path', '/srv/open', NULL, 0)",
            "UPDATE open_roots SET note = 'x'",
            "DELETE FROM open_roots",
            "INSERT INTO judged_env VALUES ('DATA_DIR')",
            "UPDATE judged_env SET name = 'DATA_ROOT'",
            "DELETE FROM judged_env",
            "DELETE FROM datasets WHERE id = 'd1'",
        ];
        for (i, sql) in writes.iter().enumerate() {
            conn.execute(sql, []).unwrap();
            assert_eq!(
                restriction_epoch(&conn, Store::Registry).unwrap(),
                Some(i as u64 + 1),
                "{sql}"
            );
        }
        let changes = changes_since(&conn, 0).unwrap();
        let mut touched: Vec<_> = changes.iter().map(|c| c.table.as_str()).collect();
        touched.dedup();
        assert_eq!(
            touched,
            [
                "datasets",
                "dataset_refs",
                "open_roots",
                "judged_env",
                "datasets"
            ]
        );
        assert_eq!(changes_since(&conn, 11).unwrap().len(), 1);
        let root = changes.iter().find(|c| c.table == "open_roots").unwrap();
        assert_eq!(
            (root.row.as_str(), root.path.as_deref()),
            ("path:/srv/open", Some("/srv/open"))
        );
        let pin = changes.iter().find(|c| c.table == "dataset_refs").unwrap();
        assert_eq!(pin.row, "research/dev/ward@v1");
        // The renamed variable is recorded under both names.
        let env: Vec<_> = changes
            .iter()
            .filter(|c| c.table == "judged_env")
            .map(|c| c.row.as_str())
            .collect();
        assert_eq!(env, ["DATA_DIR", "DATA_DIR", "DATA_ROOT", "DATA_ROOT"]);

        // A dropped trigger makes the epoch unknown.
        conn.execute_batch("DROP TRIGGER blut_epoch_v1_open_roots_ad")
            .unwrap();
        assert_eq!(restriction_epoch(&conn, Store::Registry).unwrap(), None);
        install(&conn, Store::Registry).unwrap();
        assert_eq!(restriction_epoch(&conn, Store::Registry).unwrap(), Some(12));
    }
}
