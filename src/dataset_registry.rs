// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Immutable `dataset://<name>@<version>` bindings (ADR 0090 M2.2).
//!
//! The existing [`crate::datasets_db`] remains the source record and owns the
//! local path, manifest/content hash, kind, and ABIR metadata. This module adds
//! only the missing naming layer in that same SQLite file. A version binding is
//! append-only: pinning the identical tuple is idempotent; rebinding a version
//! to different bytes is refused and requires a new version.

use std::path::PathBuf;

use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use crate::config::launcher::LaunchTarget;
use crate::datasets_db::{self, DatasetRecord};
use crate::error::{Result, TrainError};
use crate::tenant::Tenant;

const CREATE_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS dataset_refs (
    tenant          TEXT NOT NULL,
    name            TEXT NOT NULL,
    version         TEXT NOT NULL,
    dataset_id      TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    clinical        INTEGER NOT NULL,
    pinned_at       INTEGER NOT NULL,
    PRIMARY KEY (tenant, name, version)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_dataset_refs_hash_owner
    ON dataset_refs(manifest_sha256);
";

/// A resolved immutable dataset binding. The URI resolves to a local source
/// path only after its live bytes still match `manifest_sha256`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetResolution {
    pub tenant: String,
    pub name: String,
    pub version: String,
    pub dataset_id: String,
    pub source_name: String,
    pub source_path: PathBuf,
    pub manifest_sha256: String,
    pub kind: String,
    pub clinical: bool,
    pub pinned_at: i64,
}

/// Parse `dataset://<name>@<version>`. Both components use the registry's safe
/// identifier grammar, so a URI cannot smuggle paths, whitespace, or another
/// delimiter into a log/DB key.
pub fn parse_dataset_uri(uri: &str) -> Option<(&str, &str)> {
    let rest = uri.strip_prefix("dataset://")?;
    let (name, version) = rest.split_once('@')?;
    if !safe_ident(name) || !safe_ident(version) || version.contains('@') {
        return None;
    }
    Some((name, version))
}

/// Bind an existing raw dataset record to an immutable tenant-scoped version.
/// Same binding is idempotent; changing a pinned version is refused.
pub fn pin(
    conn: &Connection,
    source_name: &str,
    uri: &str,
    tenant: &Tenant,
    now_unix: i64,
) -> Result<DatasetResolution> {
    ensure_schema(conn)?;
    let (name, version) = parse_dataset_uri(uri).ok_or_else(|| {
        TrainError::other(format!("not a `dataset://<name>@<version>` URI: {uri}"))
    })?;
    let source = datasets_db::get_by_name(conn, source_name)?.ok_or_else(|| {
        TrainError::other(format!(
            "dataset pin refused: no registered source dataset '{source_name}'"
        ))
    })?;
    verify_source(&source)?;
    let clinical = classify_source(&source, tenant)?;
    let tenant_key = tenant.to_string();

    // A manifest hash has one tenant owner, mirroring the model registry's
    // content-hash identity rule. Deliberate common data belongs in an explicit
    // `shared` tenant; silently pinning the same bytes into two namespaces would
    // bypass the default-no-cross-tenant provenance boundary.
    let existing_identity: Option<(String, String, String)> = conn
        .query_row(
            "SELECT tenant, name, version FROM dataset_refs
             WHERE manifest_sha256 = ?1 LIMIT 1",
            params![source.sha256],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()
        .map_err(|e| TrainError::other(format!("query dataset hash owner: {e}")))?;
    if let Some((owner, pinned_name, pinned_version)) = existing_identity {
        if owner != tenant_key {
            return Err(TrainError::other(format!(
                "dataset pin refused: manifest {} already belongs to another tenant",
                source.sha256
            )));
        }
        if pinned_name != name || pinned_version != version {
            return Err(TrainError::other(format!(
                "dataset pin refused: manifest {} is already dataset://{}@{} in tenant '{}'",
                source.sha256, pinned_name, pinned_version, tenant
            )));
        }
    }

    if let Some(existing) = query_resolution(conn, &tenant_key, name, version)? {
        if existing.dataset_id == source.id
            && existing.manifest_sha256 == source.sha256
            && existing.clinical == clinical
        {
            return Ok(existing);
        }
        return Err(TrainError::other(format!(
            "dataset pin refused: dataset://{name}@{version} is immutable and already points at {}",
            existing.manifest_sha256
        )));
    }

    match conn.execute(
        "INSERT INTO dataset_refs
            (tenant, name, version, dataset_id, manifest_sha256, clinical, pinned_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
            tenant_key,
            name,
            version,
            source.id,
            source.sha256,
            i64::from(clinical),
            now_unix,
        ],
    ) {
        Ok(_) => query_resolution(conn, &tenant_key, name, version)?.ok_or_else(|| {
            TrainError::other("dataset pin succeeded but the binding could not be read back")
        }),
        Err(rusqlite::Error::SqliteFailure(e, _))
            if e.code == rusqlite::ErrorCode::ConstraintViolation =>
        {
            let winner = query_resolution(conn, &tenant_key, name, version)?;
            match winner {
                Some(existing)
                    if existing.dataset_id == source.id
                        && existing.manifest_sha256 == source.sha256
                        && existing.clinical == clinical =>
                {
                    Ok(existing)
                }
                _ => Err(TrainError::other(format!(
                    "dataset pin refused: concurrent rebind of immutable dataset://{name}@{version}"
                ))),
            }
        }
        Err(e) => Err(TrainError::other(format!("pin dataset: {e}"))),
    }
}

/// Resolve a URI in exactly one tenant. Restricted/clinical bindings are
/// node-local: every non-local launcher is refused before a path is returned.
/// The source file is re-hashed so a pinned name never silently follows changed
/// bytes.
pub fn resolve_uri(
    conn: &Connection,
    uri: &str,
    tenant: &Tenant,
    launch_target: LaunchTarget,
) -> Result<DatasetResolution> {
    ensure_schema(conn)?;
    let (name, version) = parse_dataset_uri(uri).ok_or_else(|| {
        TrainError::other(format!("not a `dataset://<name>@<version>` URI: {uri}"))
    })?;
    let tenant_key = tenant.to_string();
    let resolved = query_resolution(conn, &tenant_key, name, version)?.ok_or_else(|| {
        // Do not reveal whether another tenant owns the same logical handle.
        TrainError::other(format!(
            "unresolved dataset handle dataset://{name}@{version} for tenant '{tenant}'"
        ))
    })?;
    if resolved.clinical && launch_target != LaunchTarget::Local {
        return Err(TrainError::other(format!(
            "dataset resolve refused: Restricted dataset://{name}@{version} must stay node-local"
        )));
    }
    let live = datasets_db::compute_file_sha256(&resolved.source_path)?;
    if live != resolved.manifest_sha256 {
        return Err(TrainError::other(format!(
            "dataset resolve refused: source bytes for dataset://{name}@{version} no longer match pinned sha256 {}",
            resolved.manifest_sha256
        )));
    }
    Ok(resolved)
}

/// The immutable bindings that point at the raw source record `dataset_id`,
/// as `dataset://<name>@<version> (tenant '<t>')` strings, oldest first.
/// `blut dataset ingest rm` refuses while this is non-empty: removing the
/// source row would leave every such version permanently unresolvable (the
/// binding names the row by id) and impossible to pin again.
pub(crate) fn pins_of_source(conn: &Connection, dataset_id: &str) -> Result<Vec<String>> {
    ensure_schema(conn)?;
    let mut stmt = conn
        .prepare(
            "SELECT tenant, name, version FROM dataset_refs
             WHERE dataset_id = ?1 ORDER BY pinned_at, name, version",
        )
        .map_err(|e| TrainError::other(format!("query dataset pins: {e}")))?;
    let rows = stmt
        .query_map(params![dataset_id], |row| {
            Ok(format!(
                "dataset://{}@{} (tenant '{}')",
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(0)?
            ))
        })
        .map_err(|e| TrainError::other(format!("query dataset pins: {e}")))?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("query dataset pins: {e}")))
}

/// The raw source name behind a pinned `dataset://<name>@<version>`, in any
/// tenant (the local catalog lists every tenant's sources already).
pub(crate) fn source_name_for_version(
    conn: &Connection,
    name: &str,
    version: &str,
) -> Result<Option<String>> {
    ensure_schema(conn)?;
    conn.query_row(
        "SELECT d.name FROM dataset_refs r JOIN datasets d ON d.id = r.dataset_id
         WHERE r.name = ?1 AND r.version = ?2 ORDER BY r.pinned_at LIMIT 1",
        params![name, version],
        |row| row.get(0),
    )
    .optional()
    .map_err(|e| TrainError::other(format!("resolve dataset version: {e}")))
}

fn ensure_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(CREATE_SCHEMA)
        .map_err(|e| TrainError::other(format!("create dataset registry schema: {e}")))
}

fn query_resolution(
    conn: &Connection,
    tenant: &str,
    name: &str,
    version: &str,
) -> Result<Option<DatasetResolution>> {
    conn.query_row(
        "SELECT r.tenant, r.name, r.version, r.dataset_id, d.name, d.source_path,
                r.manifest_sha256, d.kind, r.clinical, r.pinned_at
         FROM dataset_refs r
         JOIN datasets d ON d.id = r.dataset_id
         WHERE r.tenant = ?1 AND r.name = ?2 AND r.version = ?3",
        params![tenant, name, version],
        |row| {
            Ok(DatasetResolution {
                tenant: row.get(0)?,
                name: row.get(1)?,
                version: row.get(2)?,
                dataset_id: row.get(3)?,
                source_name: row.get(4)?,
                source_path: PathBuf::from(row.get::<_, String>(5)?),
                manifest_sha256: row.get(6)?,
                kind: row.get(7)?,
                clinical: row.get::<_, i64>(8)? != 0,
                pinned_at: row.get(9)?,
            })
        },
    )
    .optional()
    .map_err(|e| TrainError::other(format!("resolve dataset: {e}")))
}

fn classify_source(source: &DatasetRecord, tenant: &Tenant) -> Result<bool> {
    let meta: serde_json::Value = source
        .metadata
        .as_deref()
        .map(serde_json::from_str)
        .transpose()
        .map_err(|e| TrainError::other(format!("dataset metadata is not valid JSON: {e}")))?
        .unwrap_or(serde_json::Value::Null);
    let tenant_tag = match meta.get("tenant") {
        None => None,
        Some(serde_json::Value::String(tag)) => Some(tag.as_str()),
        Some(other) => {
            return Err(TrainError::other(format!(
                "dataset metadata field 'tenant' must be a string, got {other}"
            )));
        }
    };
    if let Some(tag) = tenant_tag {
        let tagged = Tenant::parse(tag).ok_or_else(|| {
            TrainError::other(format!("dataset metadata carries invalid tenant '{tag}'"))
        })?;
        if &tagged != tenant {
            return Err(TrainError::other(format!(
                "dataset pin refused: source tenant '{tagged}' does not match binding tenant '{tenant}'"
            )));
        }
    }
    let explicit_clinical = metadata_restricted_flag(&meta)?;
    if explicit_clinical && !tenant.is_restricted() {
        return Err(TrainError::other(format!(
            "dataset pin refused: a restricted source cannot enter non-restricted tenant '{tenant}'"
        )));
    }
    Ok(explicit_clinical || tenant.is_restricted())
}

/// Whether dataset metadata marks the source restricted: `restricted` is the
/// neutral spelling, `clinical` the older key; either set to `true` counts.
/// Strict: a non-boolean value is an error. Callers that must fail closed
/// (the cloud-surfaced catalog, a lineage export) use [`metadata_restricted`],
/// which counts the error as restricted.
pub(crate) fn metadata_restricted_flag(meta: &serde_json::Value) -> Result<bool> {
    let mut flagged = false;
    for key in ["restricted", "clinical"] {
        match meta.get(key) {
            None => {}
            Some(serde_json::Value::Bool(flag)) => flagged |= *flag,
            Some(other) => {
                return Err(TrainError::other(format!(
                    "dataset metadata field '{key}' must be a boolean, got {other}"
                )));
            }
        }
    }
    Ok(flagged)
}

/// Whether a record's `metadata` makes it restricted, failing closed: a
/// restricted `tenant` tag or `restricted`/`clinical: true`
/// ([`metadata_restricted_flag`]), and anything that cannot be classified:
/// metadata that is not valid JSON, a `tenant` tag that is not a string or
/// does not parse, a non-boolean marker. No metadata is not restricted.
pub(crate) fn metadata_restricted(metadata: Option<&str>) -> bool {
    let Some(raw) = metadata else {
        return false;
    };
    let Ok(meta) = serde_json::from_str::<serde_json::Value>(raw) else {
        return true;
    };
    let tenant_restricted = match meta.get("tenant") {
        None => false,
        Some(serde_json::Value::String(tag)) => {
            Tenant::parse(tag).is_none_or(|tenant| tenant.is_restricted())
        }
        Some(_) => true,
    };
    tenant_restricted || metadata_restricted_flag(&meta).unwrap_or(true)
}

/// Whether a lineage export withholds the bytes `sha256` when no indexed run
/// produced them (ADR 0061; [`crate::lineage_db::Visibility::Export`]).
/// `registry` is the datasets registry, `None` when there is no registry file.
///
/// Withheld, failing closed, when any record holding these bytes is
/// restricted (a restricted `tenant` tag, `restricted` or `clinical: true`) or
/// cannot be classified (metadata that is not valid JSON, a tenant tag that
/// does not parse, a non-boolean marker), when a record's metadata cannot be
/// read, or when an immutable binding of the bytes is clinical (a pin into a
/// restricted tenant, whatever the metadata says).
///
/// Bytes the registry does not hold are not withheld. They carry no tenant to
/// judge, and an export reaches them only as the root its caller named or as
/// an input of an artifact whose own run passed the boundary: that run, in a
/// tenant that may be exported, recorded them as its input. A query that fails
/// is an error, which refuses the whole export.
pub fn export_withholds(registry: Option<&Connection>, sha256: &str) -> Result<bool> {
    let Some(conn) = registry else {
        return Ok(false);
    };
    if table_exists(conn, "datasets")? {
        let mut stmt = conn
            .prepare("SELECT metadata FROM datasets WHERE sha256 = ?1")
            .map_err(|e| TrainError::other(format!("prepare export check: {e}")))?;
        let rows = stmt
            .query_map(params![sha256], |row| row.get::<_, Option<String>>(0))
            .map_err(|e| TrainError::other(format!("query export check: {e}")))?;
        for metadata in rows {
            match metadata {
                Ok(metadata) if !metadata_restricted(metadata.as_deref()) => {}
                // Restricted, or a record whose metadata cannot be read.
                _ => return Ok(true),
            }
        }
    }
    if table_exists(conn, "dataset_refs")? {
        let clinical: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM dataset_refs
                               WHERE manifest_sha256 = ?1 AND clinical != 0)",
                params![sha256],
                |row| row.get(0),
            )
            .map_err(|e| TrainError::other(format!("query export check bindings: {e}")))?;
        if clinical {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether `table` exists. A registry that is LAMU's memory database may not
/// have BLUT's tables yet, and a read-only connection cannot create them.
fn table_exists(conn: &Connection, table: &str) -> Result<bool> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
        params![table],
        |row| row.get(0),
    )
    .map_err(|e| TrainError::other(format!("look up table {table}: {e}")))
}

fn verify_source(source: &DatasetRecord) -> Result<()> {
    let live = datasets_db::compute_file_sha256(&source.source_path)?;
    if live != source.sha256 {
        return Err(TrainError::other(format!(
            "dataset pin refused: registered source '{}' drifted from sha256 {}",
            source.name, source.sha256
        )));
    }
    Ok(())
}

fn safe_ident(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        && !value.starts_with('.')
        && !value.starts_with('-')
        && !value.contains("..")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(conn: &Connection, dir: &std::path::Path, name: &str, body: &str) -> DatasetRecord {
        let path = dir.join(format!("{name}.jsonl"));
        std::fs::write(&path, body).unwrap();
        let rec = datasets_db::record_from_jsonl(name, &path, "jsonl", None).unwrap();
        datasets_db::add(conn, &rec).unwrap();
        rec
    }

    #[test]
    fn pins_of_source_lists_every_binding_of_the_row() {
        let td = tempfile::tempdir().unwrap();
        let conn = datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let rec = source(&conn, td.path(), "corpus", "{\"x\":1}\n");
        let other = source(&conn, td.path(), "other", "{\"x\":2}\n");
        assert!(pins_of_source(&conn, &rec.id).unwrap().is_empty());
        pin(
            &conn,
            "corpus",
            "dataset://corpus@v1",
            &Tenant::default(),
            1,
        )
        .unwrap();
        assert_eq!(
            pins_of_source(&conn, &rec.id).unwrap(),
            vec!["dataset://corpus@v1 (tenant 'default')".to_string()]
        );
        assert!(pins_of_source(&conn, &other.id).unwrap().is_empty());
    }

    #[test]
    fn source_name_for_version_follows_the_binding_not_the_uri_name() {
        let td = tempfile::tempdir().unwrap();
        let conn = datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        source(&conn, td.path(), "raw_tuh", "{\"x\":1}\n");
        pin(&conn, "raw_tuh", "dataset://tuh@v3", &Tenant::default(), 1).unwrap();
        assert_eq!(
            source_name_for_version(&conn, "tuh", "v3")
                .unwrap()
                .as_deref(),
            Some("raw_tuh")
        );
        assert_eq!(source_name_for_version(&conn, "tuh", "v4").unwrap(), None);
        assert_eq!(
            source_name_for_version(&conn, "raw_tuh", "v3").unwrap(),
            None
        );
    }

    #[test]
    fn metadata_that_cannot_be_classified_is_restricted() {
        for (metadata, restricted) in [
            (None, false),
            (Some("{}"), false),
            (Some(r#"{"restricted":false,"clinical":false}"#), false),
            (Some(r#"{"tenant":"research/dev"}"#), false),
            (Some(r#"{"restricted":true}"#), true),
            (Some(r#"{"clinical":true}"#), true),
            (Some(r#"{"tenant":"clinical/prod"}"#), true),
            (Some(r#"{"restricted":"yes"}"#), true),
            (Some(r#"{"clinical":1}"#), true),
            (Some(r#"{"tenant":"a/b/c"}"#), true),
            (Some(r#"{"tenant":7}"#), true),
            (Some("{\"restricted\":"), true),
        ] {
            assert_eq!(metadata_restricted(metadata), restricted, "{metadata:?}");
        }
    }

    #[test]
    fn export_withholds_bytes_pinned_into_a_restricted_tenant() {
        let td = tempfile::tempdir().unwrap();
        let conn = datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        // No marker in the metadata: only the binding says it is clinical.
        let clinical = source(&conn, td.path(), "ward", "{\"x\":1}\n");
        let research = source(&conn, td.path(), "public", "{\"x\":2}\n");
        let tenant = Tenant::parse("clinical/prod").unwrap();
        pin(&conn, "ward", "dataset://ward@v1", &tenant, 1).unwrap();
        let tenant = Tenant::parse("research/dev").unwrap();
        pin(&conn, "public", "dataset://public@v1", &tenant, 1).unwrap();
        assert!(export_withholds(Some(&conn), &clinical.sha256).unwrap());
        assert!(!export_withholds(Some(&conn), &research.sha256).unwrap());
        assert!(!export_withholds(Some(&conn), &"0".repeat(64)).unwrap());
    }

    #[test]
    fn export_withholds_a_record_whose_metadata_cannot_be_read() {
        let td = tempfile::tempdir().unwrap();
        let conn = datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let rec = source(&conn, td.path(), "corpus", "{\"x\":1}\n");
        assert!(!export_withholds(Some(&conn), &rec.sha256).unwrap());
        conn.execute(
            "UPDATE datasets SET metadata = x'00ff' WHERE name = 'corpus'",
            [],
        )
        .unwrap();
        assert!(export_withholds(Some(&conn), &rec.sha256).unwrap());
    }

    /// No registry file, or one BLUT never wrote its tables into, registers
    /// nothing; neither is created.
    #[test]
    fn export_withholds_nothing_without_a_registry() {
        let td = tempfile::tempdir().unwrap();
        let missing = td.path().join("datasets.db");
        assert!(datasets_db::open_read_only_at(&missing).unwrap().is_none());
        assert!(!export_withholds(None, "aa").unwrap());
        assert!(!missing.exists());

        let lamu = td.path().join("conversations.db");
        Connection::open(&lamu)
            .unwrap()
            .execute_batch("CREATE TABLE conversations (id TEXT PRIMARY KEY);")
            .unwrap();
        let conn = datasets_db::open_read_only_at(&lamu).unwrap().unwrap();
        assert!(!export_withholds(Some(&conn), "aa").unwrap());
    }
}
