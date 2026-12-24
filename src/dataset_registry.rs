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
        Ok(_) => {
            crate::custody::sweep::after_write(conn);
            query_resolution(conn, &tenant_key, name, version)?.ok_or_else(|| {
                TrainError::other("dataset pin succeeded but the binding could not be read back")
            })
        }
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
/// Whether a binding is restricted is derived again on every resolve, by
/// the one marker rule ([`crate::custody::markers::marked`]) over its source's metadata
/// as it is now, and by its tenant: a binding pinned with its clinical bit
/// clear is not trusted alone. The source file is re-hashed so a pinned name
/// never silently follows changed bytes.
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

pub(crate) fn ensure_schema(conn: &Connection) -> Result<()> {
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
                r.manifest_sha256, d.kind, r.clinical, r.pinned_at, d.metadata
         FROM dataset_refs r
         JOIN datasets d ON d.id = r.dataset_id
         WHERE r.tenant = ?1 AND r.name = ?2 AND r.version = ?3",
        params![tenant, name, version],
        |row| {
            let tenant: String = row.get(0)?;
            // The clinical bit, the binding's tenant and the source's
            // metadata now: any of them makes the binding restricted (a
            // metadata value that is not text cannot be classified).
            let metadata_now = match row.get::<_, rusqlite::types::Value>(10)? {
                rusqlite::types::Value::Null => false,
                rusqlite::types::Value::Text(text) => metadata_restricted(Some(&text)),
                _ => true,
            };
            let clinical = row.get::<_, i64>(8)? != 0
                || !crate::export::tenant_allowed(&tenant)
                || metadata_now;
            Ok(DatasetResolution {
                tenant,
                name: row.get(1)?,
                version: row.get(2)?,
                dataset_id: row.get(3)?,
                source_name: row.get(4)?,
                source_path: PathBuf::from(row.get::<_, String>(5)?),
                manifest_sha256: row.get(6)?,
                kind: row.get(7)?,
                clinical,
                pinned_at: row.get(9)?,
            })
        },
    )
    .optional()
    .map_err(|e| TrainError::other(format!("resolve dataset: {e}")))
}

/// Whether the bytes of `source` are restricted in `tenant`, refusing a pin
/// a tenant may not hold. Restricted by the one marker rule
/// ([`metadata_restricted`], which the export boundary judges the record's
/// bytes by: any key case, any depth, a class, metadata that is not JSON)
/// and by the tenant; restricted bytes enter only a restricted tenant. A
/// top-level `tenant` tag must name the binding's tenant.
fn classify_source(source: &DatasetRecord, tenant: &Tenant) -> Result<bool> {
    let restricted = metadata_restricted(source.metadata.as_deref());
    if restricted && !tenant.is_restricted() {
        return Err(TrainError::other(format!(
            "dataset pin refused: a restricted source cannot enter non-restricted tenant '{tenant}'"
        )));
    }
    let meta: serde_json::Value = source
        .metadata
        .as_deref()
        .map(serde_json::from_str)
        .transpose()
        .map_err(|e| TrainError::other(format!("dataset metadata is not valid JSON: {e}")))?
        .unwrap_or(serde_json::Value::Null);
    match meta.get("tenant") {
        None => {}
        Some(serde_json::Value::String(tag)) => {
            let tagged = Tenant::parse(tag).ok_or_else(|| {
                TrainError::other(format!("dataset metadata carries invalid tenant '{tag}'"))
            })?;
            if &tagged != tenant {
                return Err(TrainError::other(format!(
                    "dataset pin refused: source tenant '{tagged}' does not match binding tenant '{tenant}'"
                )));
            }
        }
        Some(other) => {
            return Err(TrainError::other(format!(
                "dataset metadata field 'tenant' must be a string, got {other}"
            )));
        }
    }
    Ok(restricted || tenant.is_restricted())
}

/// Whether a record's `metadata` makes it restricted, failing closed: by the
/// one marker rule recipe arguments are judged by
/// ([`crate::custody::markers::marked`], at any depth): a restricted,
/// unparseable or non-string (`null` included) `tenant` tag, `restricted` or
/// `clinical` set to anything but `false`, a restricted or unclassifiable
/// `classification`, `data_class`, `security_class` or `access_class`; and
/// metadata that is not valid JSON. No metadata is not restricted. Pinning
/// (into which tenant) and resolving (for which launcher) ask it too.
pub(crate) fn metadata_restricted(metadata: Option<&str>) -> bool {
    let Some(raw) = metadata else {
        return false;
    };
    let Ok(meta) = serde_json::from_str::<serde_json::Value>(raw) else {
        return true;
    };
    crate::export::args_marked(&meta)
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
            // The one marker rule recipe arguments are judged by: a null
            // marker cannot say "not restricted".
            (Some(r#"{"restricted":null}"#), true),
            (Some(r#"{"clinical":null}"#), true),
            (Some(r#"{"tenant":null}"#), true),
            (Some(r#"{"restricted":false,"data_class":null}"#), false),
            (Some(r#"{"Clinical":true}"#), true),
            (Some(r#"{"data_class":"PHI"}"#), true),
            (Some(r#"{"classification":["internal","clinical"]}"#), true),
            (Some(r#"{"access_class":{"level":"clinical"}}"#), true),
            (Some(r#"{"classification":"internal"}"#), false),
            (Some(r#"{"provenance":{"clinical":true}}"#), true),
        ] {
            assert_eq!(metadata_restricted(metadata), restricted, "{metadata:?}");
        }
    }

    /// A source the boundary calls restricted, by any spelling of the one
    /// marker rule, is never pinned into an open tenant, and a binding of
    /// it pinned before (its clinical bit clear) resolves for this node
    /// only: the bit is derived again from the metadata as it is now.
    /// X4, X15: pinning and resolving judge a source by its metadata as it
    /// is now, by the classifier the export boundary uses: a source marked
    /// restricted after it was pinned with its clinical bit clear resolves
    /// restricted (node-local only), metadata that is not text cannot be
    /// classified, and a restricted source is refused a pin into an open
    /// tenant.
    #[test]
    fn classify_source_and_resolve_uri_rederive_restriction() {
        let td = tempfile::tempdir().unwrap();
        let conn = datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let dev = Tenant::parse("research/dev").unwrap();
        let rec = source(&conn, td.path(), "eeg", "{\"x\":1}\n");
        let pinned = pin(&conn, "eeg", "dataset://eeg@v1", &dev, 1).unwrap();
        assert!(!pinned.clinical);
        // Marked after the pin: the old binding's clinical bit is not
        // trusted alone.
        conn.execute(
            "UPDATE datasets SET metadata = '{\"data_class\":\"phi\"}' WHERE id = ?1",
            params![rec.id],
        )
        .unwrap();
        let refused = resolve_uri(&conn, "dataset://eeg@v1", &dev, LaunchTarget::Slurm)
            .expect_err("restricted now, so node-local");
        assert!(refused.to_string().contains("node-local"), "{refused}");
        assert!(
            resolve_uri(&conn, "dataset://eeg@v1", &dev, LaunchTarget::Local)
                .unwrap()
                .clinical
        );
        // Metadata that is not text cannot be classified.
        conn.execute(
            "UPDATE datasets SET metadata = x'7b7d' WHERE id = ?1",
            params![rec.id],
        )
        .unwrap();
        assert!(
            resolve_uri(&conn, "dataset://eeg@v1", &dev, LaunchTarget::Local)
                .unwrap()
                .clinical
        );
        // The same classifier refuses a new pin into an open tenant; the
        // bytes keep their one owning tenant.
        conn.execute(
            "UPDATE datasets SET metadata = '{\"Clinical\":\"yes\"}' WHERE id = ?1",
            params![rec.id],
        )
        .unwrap();
        assert!(metadata_restricted(Some(r#"{"Clinical":"yes"}"#)));
        assert!(pin(&conn, "eeg", "dataset://eeg@v2", &dev, 2).is_err());
        let ward = Tenant::parse("clinical/icu").unwrap();
        assert!(
            pin(&conn, "eeg", "dataset://eeg@v1", &ward, 2).is_err(),
            "one owner per bytes"
        );
    }

    #[test]
    fn a_source_restricted_by_the_one_marker_rule_stays_on_the_node() {
        let td = tempfile::tempdir().unwrap();
        let conn = datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let dev = Tenant::parse("research/dev").unwrap();
        for (k, metadata) in [
            r#"{"Clinical":true}"#,
            r#"{"data_class":"PHI"}"#,
            r#"{"provenance":{"clinical":true}}"#,
            r#"{"restricted":null}"#,
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("src{k}");
            let path = td.path().join(format!("{name}.jsonl"));
            std::fs::write(&path, format!("{{\"x\":{k}}}\n")).unwrap();
            let rec = datasets_db::record_from_jsonl(&name, &path, "jsonl", Some(metadata.into()))
                .unwrap();
            datasets_db::add(&conn, &rec).unwrap();
            let err = pin(&conn, &name, &format!("dataset://{name}@v1"), &dev, 1)
                .expect_err("a restricted source enters no open tenant");
            assert!(
                err.to_string().contains("non-restricted tenant"),
                "{metadata}: {err}"
            );
            // A binding an older rule let through, its clinical bit clear.
            ensure_schema(&conn).unwrap();
            conn.execute(
                "INSERT INTO dataset_refs VALUES ('research/dev', ?1, 'old', ?2, ?3, 0, 1)",
                params![name, rec.id, rec.sha256],
            )
            .unwrap();
            let uri = format!("dataset://{name}@old");
            let refused = resolve_uri(&conn, &uri, &dev, LaunchTarget::Slurm)
                .expect_err("restricted bytes do not resolve off the node");
            assert!(
                refused.to_string().contains("node-local"),
                "{metadata}: {refused}"
            );
            assert!(
                resolve_uri(&conn, &uri, &dev, LaunchTarget::Local)
                    .unwrap()
                    .clinical
            );
        }
        // An open source pins into an open tenant and resolves anywhere.
        let open = source(&conn, td.path(), "open", "{\"x\":9}\n");
        let pinned = pin(&conn, "open", "dataset://open@v1", &dev, 1).unwrap();
        assert!(!pinned.clinical);
        assert_eq!(pinned.dataset_id, open.id);
        assert!(
            !resolve_uri(&conn, "dataset://open@v1", &dev, LaunchTarget::Slurm)
                .unwrap()
                .clinical
        );
    }
}
