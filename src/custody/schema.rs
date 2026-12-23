// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The custody DDL (docs/EXPORT_BOUNDARY.md §5.5, §5.6). Every statement is
//! `IF NOT EXISTS`, so it is idempotent, and additive: an older binary
//! still opens what this wrote, and this opens what an older binary wrote.
//!
//! - [`LINEAGE`]: the lineage index's custody tables, created by
//!   `LineageDb::open_at`.
//! - [`install`]: the dataset registry's and the model registry's tables,
//!   and the triggers that bump a store's restriction epoch and write a
//!   change row on every insert, update and delete of a table the
//!   predicate reads, whoever writes it. [`restriction_epoch`] is unknown
//!   (`None`) while any of them is missing.

use rusqlite::{Connection, OptionalExtension as _, params};

use crate::error::{Result, TrainError};

/// The lineage index's custody tables (§5.6): `custody_records`, and the
/// reads and grants of each record, indexed for prefix queries.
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
";

/// The epoch and change tables every registry store carries.
const EPOCH: &str = "
CREATE TABLE IF NOT EXISTS blut_restriction_epoch (
    id    INTEGER PRIMARY KEY CHECK (id = 1),
    epoch INTEGER NOT NULL
);
INSERT OR IGNORE INTO blut_restriction_epoch (id, epoch) VALUES (1, 0);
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
    ddl(EPOCH)?;
    for (_, sql) in store.triggers() {
        ddl(&sql)?;
    }
    Ok(())
}

/// `store`'s restriction epoch: `None` (unknown) when its epoch table or
/// any of its triggers is missing, so a reader holds (§9).
pub fn restriction_epoch(conn: &Connection, store: Store) -> Result<Option<u64>> {
    let present = |kind: &str, name: &str| -> Result<bool> {
        conn.query_row(
            "SELECT 1 FROM sqlite_master WHERE type = ?1 AND name = ?2",
            params![kind, name],
            |_| Ok(()),
        )
        .optional()
        .map(|found| found.is_some())
        .map_err(|e| TrainError::other(format!("read custody schema: {e}")))
    };
    if !present("table", "blut_restriction_epoch")? {
        return Ok(None);
    }
    for (name, _) in store.triggers() {
        if !present("trigger", &name)? {
            return Ok(None);
        }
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

        // The dataset registry: as `datasets_db::open_at` makes it, with
        // `dataset_refs` created by the install when no pin made it yet.
        let registry = dir.path().join("datasets.db");
        let conn = crate::datasets_db::open_at(&registry).unwrap();
        assert_eq!(restriction_epoch(&conn, Store::Registry).unwrap(), None);
        install(&conn, Store::Registry).unwrap();
        let installed = tables(&conn);
        install(&conn, Store::Registry).unwrap();
        assert_eq!(tables(&conn), installed);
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
            "DELETE FROM datasets",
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
