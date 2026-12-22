// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Read-only dataset catalog (ADR 0100) — a PROJECTION over the datasets
//! registry (`datasets_db`) + the lineage DB, with a small persisted tags table
//! as the only authoritative state. No new storage, no hub, no blob copies.
//!
//! Each entry binds a dataset's `name[@version]` handle to its schema (modality,
//! sample rate, channels, dtype — read from the ABIR manifest via the dataset's
//! `metadata`, never re-derived), its artifact kind + content hash, its lineage
//! neighborhood (producing stage + downstream consumers, straight from
//! `lineage_db`), free-form tags, and a clinical flag. Because every field is
//! derived, the index rebuilds from scratch; tags persist across a rebuild.
//! Clinical/PHI entries (ADR 0061) are excluded from any cloud-surfaced view,
//! as is any entry whose bytes the export boundary withholds, and in such a
//! view the lineage neighborhood of the others passes the export boundary.

use rusqlite::{Connection, OpenFlags, params};
use serde::{Deserialize, Serialize};

use crate::datasets_db::DatasetRecord;
use crate::error::{Result, TrainError};
use crate::lineage_db::{LineageDb, Visibility};

/// A dataset's schema, read from its ABIR manifest (the dataset `metadata` JSON).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Schema {
    pub modality: Option<String>,
    /// Sample rate (Hz). Read from `fs` or `sample_rate`.
    pub fs: Option<f64>,
    pub channels: Option<i64>,
    pub dtype: Option<String>,
}

impl Schema {
    /// Project a schema from a dataset's `metadata` JSON (the ABIR manifest
    /// projection). Missing/invalid JSON ⇒ an all-`None` schema (not an error;
    /// a dataset may predate schema capture).
    pub fn from_metadata(meta: Option<&str>) -> Schema {
        let v: serde_json::Value = meta
            .and_then(|m| serde_json::from_str(m).ok())
            .unwrap_or(serde_json::Value::Null);
        Schema {
            modality: v.get("modality").and_then(|x| x.as_str()).map(String::from),
            fs: v
                .get("fs")
                .and_then(|x| x.as_f64())
                .or_else(|| v.get("sample_rate").and_then(|x| x.as_f64())),
            channels: v.get("channels").and_then(|x| x.as_i64()),
            dtype: v.get("dtype").and_then(|x| x.as_str()).map(String::from),
        }
    }
}

/// One catalog entry — a projection (holds no authoritative state but tags).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub name: String,
    pub version: Option<String>,
    pub kind: String,
    pub hash: String,
    pub schema: Schema,
    /// Clinical/PHI (ADR 0061) — excluded from any cloud-surfaced view. Set
    /// by the record's own metadata and, in a cloud-surfaced view
    /// ([`Visibility::Export`]), when the export boundary withholds the
    /// entry's bytes ([`project`]).
    pub clinical: bool,
    /// The stage that produced this artifact (lineage neighborhood).
    pub produced_by: Option<String>,
    /// Downstream consumer artifact hashes (lineage neighborhood).
    pub consumers: Vec<String>,
    pub ingest_unix: i64,
}

/// Project a catalog entry from a dataset record + the lineage DB. Schema comes
/// from the ABIR manifest (`metadata`); the lineage neighborhood from the
/// dataset's content hash, through `visibility`.
///
/// Under [`Visibility::Export`] (a cloud-surfaced view) the entry's own bytes
/// are judged first. They are withheld when `blut lineage graph` would
/// withhold them (a run that produced them is restricted, has a tenant that
/// does not parse or is missing from the index; bytes no run produced go to
/// the registry), and when the registry withholds them even though an
/// indexed run produced them (another record holding them is restricted, or
/// a pin bound them into a restricted tenant), since the entry names the
/// registry's record. A withheld entry is `clinical`, which [`search`]
/// leaves out of a cloud view, and keeps no neighborhood. Of an entry that
/// is shown, the producing stage and each consumer are judged as the graph
/// judges them. A judgement that fails withholds what it judged, so an
/// error never shows a hash.
pub fn project(
    record: &DatasetRecord,
    lineage: &LineageDb,
    visibility: Visibility<'_>,
) -> Result<CatalogEntry> {
    let meta: serde_json::Value = record
        .metadata
        .as_deref()
        .and_then(|m| serde_json::from_str(m).ok())
        .unwrap_or(serde_json::Value::Null);
    let shown = |hash: &str| matches!(lineage.shows(hash, visibility), Ok(true));
    // The entry's own bytes. The cloud view kept an entry whose bytes the
    // export withheld (pinned into a restricted tenant, held by another,
    // restricted record, or produced by a restricted run) and showed its
    // name, hash and schema.
    let withheld = match visibility {
        Visibility::All => false,
        Visibility::Export(registry_withholds) => {
            !matches!(
                registry_withholds_record(registry_withholds, &record.sha256),
                Ok(false)
            ) || !shown(&record.sha256)
        }
    };
    // Restricted: a restricted tenant tag, or `restricted`/`clinical: true`.
    // Fail closed: metadata that cannot be classified (not JSON, a tenant tag
    // that does not parse, a non-boolean marker) counts as restricted.
    let clinical =
        crate::dataset_registry::metadata_restricted(record.metadata.as_deref()) || withheld;
    let (name, version) = match record.name.split_once('@') {
        Some((n, v)) => (n.to_string(), Some(v.to_string())),
        None => (
            record.name.clone(),
            meta.get("version")
                .and_then(|x| x.as_str())
                .map(String::from),
        ),
    };
    // Withheld bytes keep no neighborhood: the graph drops every edge that
    // touches them. Otherwise the stage of the newest run that produced the
    // bytes (every such run passed the boundary), and the consumers it shows.
    let (produced_by, consumers) = if withheld {
        (None, Vec::new())
    } else {
        let consumers = lineage
            .consumers_of(&record.sha256)?
            .into_iter()
            .filter(|consumer| shown(consumer))
            .collect();
        (lineage.producing_stage(&record.sha256)?, consumers)
    };
    Ok(CatalogEntry {
        name,
        version,
        kind: record.kind.clone(),
        hash: record.sha256.clone(),
        schema: Schema::from_metadata(record.metadata.as_deref()),
        clinical,
        produced_by,
        consumers,
        ingest_unix: record.created_at,
    })
}

/// Whether `registry_withholds` withholds a record's bytes `sha256`, asked
/// under the spelling the record stores and, when that differs, the
/// lowercase one the graph asks under.
fn registry_withholds_record(
    registry_withholds: &dyn Fn(&str) -> Result<bool>,
    sha256: &str,
) -> Result<bool> {
    let lower = sha256.to_lowercase();
    Ok(registry_withholds(sha256)? || (lower != sha256 && registry_withholds(&lower)?))
}

/// A materialized entry must still AGREE with its live source (the dataset's
/// ABIR manifest). A drift — the source schema changed under a stale catalog row
/// — is a hard error (ADR 0100), never a served stale field.
pub fn verify_consistency(entry: &CatalogEntry, record: &DatasetRecord) -> Result<()> {
    let fresh = Schema::from_metadata(record.metadata.as_deref());
    if fresh != entry.schema {
        return Err(TrainError::other(format!(
            "catalog schema for '{}' disagrees with its source manifest (rebuild the catalog)",
            entry.name
        )));
    }
    Ok(())
}

// ── query grammar (`modality: fs: kind: tag: hash:`) ───────────────

/// A parsed catalog query — a conjunction of `key:value` terms.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CatalogQuery {
    pub modality: Option<String>,
    pub fs: Option<f64>,
    pub kind: Option<String>,
    pub tag: Option<String>,
    pub hash: Option<String>,
}

impl CatalogQuery {
    /// Parse `"modality:eeg fs:256 tag:sleep kind:x hash:ab"`. Fail-loud on an
    /// unknown key or a malformed term (fail-closed: a bad query never silently
    /// matches everything).
    pub fn parse(q: &str) -> std::result::Result<CatalogQuery, String> {
        let mut out = CatalogQuery::default();
        for term in q.split_whitespace() {
            let (k, v) = term
                .split_once(':')
                .ok_or_else(|| format!("bad term '{term}' (expected key:value)"))?;
            match k {
                "modality" => out.modality = Some(v.to_lowercase()),
                "fs" => {
                    out.fs = Some(
                        v.parse()
                            .map_err(|_| format!("fs must be numeric: '{v}'"))?,
                    )
                }
                "kind" => out.kind = Some(v.to_string()),
                "tag" => out.tag = Some(v.to_string()),
                "hash" => out.hash = Some(v.to_lowercase()),
                _ => {
                    return Err(format!(
                        "unknown query key '{k}' (modality/fs/kind/tag/hash)"
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Whether an entry (with its resolved `tags`) satisfies EVERY term.
    pub fn matches(&self, e: &CatalogEntry, tags: &[String]) -> bool {
        if let Some(m) = &self.modality
            && e.schema
                .modality
                .as_deref()
                .map(str::to_lowercase)
                .as_deref()
                != Some(m.as_str())
        {
            return false;
        }
        if let Some(f) = self.fs {
            // bit-compare (no float-cmp lint); fs:256 matches a stored 256.0.
            if e.schema.fs.map(f64::to_bits) != Some(f.to_bits()) {
                return false;
            }
        }
        if let Some(k) = &self.kind
            && &e.kind != k
        {
            return false;
        }
        if let Some(h) = &self.hash
            && !e.hash.to_lowercase().starts_with(h)
        {
            return false;
        }
        if let Some(t) = &self.tag
            && !tags.iter().any(|x| x == t)
        {
            return false;
        }
        true
    }
}

/// Filter `entries` by `query`. `cloud_surfaced` = a view that may leave the box
/// (ADR 0061): clinical entries are excluded fail-closed. `tags_of` resolves an
/// entry name to its persisted tags.
pub fn search<'a>(
    entries: &'a [CatalogEntry],
    tags_of: impl Fn(&str) -> Vec<String>,
    query: &CatalogQuery,
    cloud_surfaced: bool,
) -> Vec<&'a CatalogEntry> {
    entries
        .iter()
        .filter(|e| {
            if cloud_surfaced && e.clinical {
                return false;
            }
            query.matches(e, &tags_of(&e.name))
        })
        .collect()
}

// ── tags (the only persisted, authoritative state) ─────────────────

const CREATE_TAGS: &str = "
CREATE TABLE IF NOT EXISTS catalog_tags (
    name TEXT NOT NULL,
    tag  TEXT NOT NULL,
    PRIMARY KEY (name, tag)
);";

/// Path to the catalog tags store (`~/.local/share/blut/catalog.db`; `$BLUT_CATALOG_DB`
/// override, else `$LAMU_TRAIN_DATA_DIR/catalog.db`).
pub fn catalog_db_path() -> Result<std::path::PathBuf> {
    if let Some(p) = std::env::var_os("BLUT_CATALOG_DB") {
        return Ok(std::path::PathBuf::from(p));
    }
    if let Some(root) = crate::paths::state_root() {
        std::fs::create_dir_all(&root).map_err(|e| TrainError::Io {
            path: root.clone(),
            source: e,
        })?;
        return Ok(root.join("catalog.db"));
    }
    let path = crate::paths::store_default(crate::paths::Store::Catalog)
        .ok_or_else(|| TrainError::other("data directory unknown; set $BLUT_CATALOG_DB"))?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| TrainError::Io {
            path: dir.to_path_buf(),
            source: e,
        })?;
    }
    Ok(path)
}

/// Project the whole catalog index from the datasets registry + lineage DB (the
/// `rebuild` projection). Entries are derived; only tags persist.
/// `cloud_surfaced` = a view that may leave the box (ADR 0061): each entry,
/// and the lineage neighborhood of each entry that is shown, passes the
/// export boundary ([`project`]), with `datasets` judging the raw data
/// sources, as `blut lineage graph` does. A withheld entry comes back
/// `clinical`, for [`search`] to leave out.
pub fn build_index(
    datasets: &Connection,
    lineage: &LineageDb,
    cloud_surfaced: bool,
) -> Result<Vec<CatalogEntry>> {
    let withholds =
        |sha256: &str| crate::dataset_registry::export_withholds(Some(datasets), sha256);
    let visibility = if cloud_surfaced {
        Visibility::Export(&withholds)
    } else {
        Visibility::All
    };
    crate::datasets_db::list(datasets)?
        .iter()
        .map(|r| project(r, lineage, visibility))
        .collect()
}

/// Open (create-if-absent) the catalog tags store.
pub fn open_tags(path: &std::path::Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
    )
    .map_err(|e| TrainError::other(format!("open {}: {e}", path.display())))?;
    // Concurrent CLI invocations (two `dataset catalog tag`s, or a tag racing a
    // reader) must WAIT for the writer lock, not fail with a raw
    // "database is locked": without a busy timeout SQLite returns SQLITE_BUSY
    // immediately, so two writers fail instead of taking turns.
    conn.busy_timeout(std::time::Duration::from_secs(10))
        .map_err(|e| TrainError::other(format!("busy_timeout: {e}")))?;
    // WAL — a future `blut-web` sidecar may `tag` concurrently with a CLI reader;
    // best-effort (a failure just leaves the default journal mode).
    let _ =
        conn.query_row::<rusqlite::types::Value, _, _>("PRAGMA journal_mode=WAL", [], |r| r.get(0));
    conn.execute_batch(CREATE_TAGS)
        .map_err(|e| TrainError::other(format!("create catalog_tags: {e}")))?;
    Ok(conn)
}

/// Append a tag to a dataset (idempotent). Tags survive a catalog rebuild — they
/// are the catalog's only authoritative state.
pub fn add_tag(conn: &Connection, name: &str, tag: &str) -> Result<()> {
    conn.execute(
        "INSERT OR IGNORE INTO catalog_tags (name, tag) VALUES (?1, ?2)",
        params![name, tag],
    )
    .map_err(|e| TrainError::other(format!("add tag: {e}")))?;
    Ok(())
}

/// The tags for a dataset name (sorted).
pub fn tags_for(conn: &Connection, name: &str) -> Result<Vec<String>> {
    let mut stmt = conn
        .prepare("SELECT tag FROM catalog_tags WHERE name = ?1 ORDER BY tag")
        .map_err(|e| TrainError::other(format!("tags_for prepare: {e}")))?;
    let rows = stmt
        .query_map(params![name], |r| r.get::<_, String>(0))
        .map_err(|e| TrainError::other(format!("tags_for query: {e}")))?;
    rows.collect::<rusqlite::Result<Vec<_>>>()
        .map_err(|e| TrainError::other(format!("tags_for collect: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(name: &str, kind: &str, hash: &str, meta: serde_json::Value) -> DatasetRecord {
        DatasetRecord {
            id: name.to_string(),
            name: name.to_string(),
            kind: kind.to_string(),
            source_path: std::path::PathBuf::from("/x"),
            sha256: hash.to_string(),
            n_examples: 1,
            n_tokens: None,
            created_at: 1000,
            metadata: Some(meta.to_string()),
        }
    }

    fn eeg_meta(fs: f64) -> serde_json::Value {
        serde_json::json!({ "modality": "eeg", "fs": fs, "channels": 21, "dtype": "i16" })
    }

    fn lineage() -> (LineageDb, tempfile::TempDir) {
        let td = tempfile::tempdir().unwrap();
        let db = LineageDb::open_at(td.path().join("l.db")).unwrap();
        (db, td)
    }

    #[test]
    fn query_parse_is_fail_loud() {
        let q = CatalogQuery::parse("modality:eeg fs:256 tag:sleep").unwrap();
        assert_eq!(q.modality.as_deref(), Some("eeg"));
        assert_eq!(q.fs, Some(256.0));
        assert_eq!(q.tag.as_deref(), Some("sleep"));
        assert!(CatalogQuery::parse("bogus:x").is_err()); // unknown key
        assert!(CatalogQuery::parse("noKeyValue").is_err()); // malformed term
        assert!(CatalogQuery::parse("fs:notanum").is_err()); // bad number
    }

    #[test]
    fn search_returns_only_matching_entries() {
        let (db, _td) = lineage();
        let entries = vec![
            project(
                &rec("tuh@v3", "abir", "aa", eeg_meta(256.0)),
                &db,
                Visibility::All,
            )
            .unwrap(),
            project(
                &rec(
                    "emg@v1",
                    "abir",
                    "bb",
                    serde_json::json!({"modality":"emg","fs":256.0}),
                ),
                &db,
                Visibility::All,
            )
            .unwrap(),
            project(
                &rec("sleep@v1", "abir", "cc", eeg_meta(128.0)),
                &db,
                Visibility::All,
            )
            .unwrap(),
        ];
        let q = CatalogQuery::parse("modality:eeg fs:256").unwrap();
        let hits = search(&entries, |_| vec![], &q, false);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].name, "tuh");
        assert_eq!(hits[0].version.as_deref(), Some("v3"));
    }

    #[test]
    fn clinical_entry_absent_from_cloud_view() {
        let (db, _td) = lineage();
        let mut clin_meta = eeg_meta(256.0);
        clin_meta["tenant"] = serde_json::json!("clinical/prod");
        let entries = vec![
            project(
                &rec("tuh@v3", "abir", "aa", eeg_meta(256.0)),
                &db,
                Visibility::All,
            )
            .unwrap(),
            project(
                &rec("phi@v1", "abir", "dd", clin_meta),
                &db,
                Visibility::All,
            )
            .unwrap(),
        ];
        assert!(entries[1].clinical);
        let q = CatalogQuery::parse("modality:eeg").unwrap();
        // Local view sees both; a cloud-surfaced view excludes the clinical one.
        assert_eq!(search(&entries, |_| vec![], &q, false).len(), 2);
        let cloud = search(&entries, |_| vec![], &q, true);
        assert_eq!(cloud.len(), 1);
        assert!(cloud.iter().all(|e| !e.clinical));
    }

    #[test]
    fn restricted_flag_hides_from_cloud_view() {
        let (db, _td) = lineage();
        let mut restricted = eeg_meta(256.0);
        restricted["restricted"] = serde_json::json!(true);
        let mut malformed = eeg_meta(256.0);
        malformed["restricted"] = serde_json::json!("yes");
        let mut clinical_num = eeg_meta(256.0);
        clinical_num["clinical"] = serde_json::json!(1);
        let mut explicit_false = eeg_meta(256.0);
        explicit_false["restricted"] = serde_json::json!(false);
        let entries = vec![
            project(
                &rec("ok@v1", "abir", "aa", explicit_false),
                &db,
                Visibility::All,
            )
            .unwrap(),
            project(&rec("r@v1", "abir", "bb", restricted), &db, Visibility::All).unwrap(),
            project(&rec("m@v1", "abir", "cc", malformed), &db, Visibility::All).unwrap(),
            project(
                &rec("c@v1", "abir", "dd", clinical_num),
                &db,
                Visibility::All,
            )
            .unwrap(),
        ];
        assert!(!entries[0].clinical);
        assert!(entries[1].clinical && entries[2].clinical && entries[3].clinical);
        let q = CatalogQuery::parse("modality:eeg").unwrap();
        assert_eq!(search(&entries, |_| vec![], &q, false).len(), 4);
        let cloud = search(&entries, |_| vec![], &q, true);
        assert_eq!(cloud.len(), 1);
        assert_eq!(cloud[0].name, "ok");
    }

    /// Metadata the catalog cannot classify counted as unrestricted: JSON that
    /// does not parse, or a tenant tag that is not a tenant.
    #[test]
    fn unclassifiable_metadata_hides_from_cloud_view() {
        let (db, _td) = lineage();
        let mut not_json = rec("j@v1", "abir", "aa", eeg_meta(256.0));
        not_json.metadata = Some("{\"modality\": \"eeg\"".into());
        let mut bad_tag = eeg_meta(256.0);
        bad_tag["tenant"] = serde_json::json!("a/b/c");
        let mut number_tag = eeg_meta(256.0);
        number_tag["tenant"] = serde_json::json!(7);
        let mut research = eeg_meta(256.0);
        research["tenant"] = serde_json::json!("research/dev");
        let entries = [
            project(&not_json, &db, Visibility::All).unwrap(),
            project(&rec("t@v1", "abir", "bb", bad_tag), &db, Visibility::All).unwrap(),
            project(&rec("n@v1", "abir", "cc", number_tag), &db, Visibility::All).unwrap(),
            project(&rec("ok@v1", "abir", "dd", research), &db, Visibility::All).unwrap(),
        ];
        assert!(entries[0].clinical && entries[1].clinical && entries[2].clinical);
        assert!(!entries[3].clinical);
    }

    #[test]
    fn tags_persist_and_filter() {
        let td = tempfile::tempdir().unwrap();
        let conn = open_tags(&td.path().join("c.db")).unwrap();
        add_tag(&conn, "tuh", "sleep").unwrap();
        add_tag(&conn, "tuh", "sleep").unwrap(); // idempotent
        assert_eq!(tags_for(&conn, "tuh").unwrap(), vec!["sleep"]);

        let (db, _l) = lineage();
        let entries = vec![
            project(
                &rec("tuh@v3", "abir", "aa", eeg_meta(256.0)),
                &db,
                Visibility::All,
            )
            .unwrap(),
        ];
        let q = CatalogQuery::parse("tag:sleep").unwrap();
        let tags_of = |n: &str| tags_for(&conn, n).unwrap();
        assert_eq!(search(&entries, tags_of, &q, false).len(), 1);
        let q2 = CatalogQuery::parse("tag:awake").unwrap();
        assert_eq!(
            search(&entries, |n: &str| tags_for(&conn, n).unwrap(), &q2, false).len(),
            0
        );
    }

    #[test]
    fn schema_drift_fails_consistency() {
        let (db, _td) = lineage();
        let entry = project(
            &rec("tuh@v3", "abir", "aa", eeg_meta(256.0)),
            &db,
            Visibility::All,
        )
        .unwrap();
        // Same record ⇒ consistent.
        assert!(verify_consistency(&entry, &rec("tuh@v3", "abir", "aa", eeg_meta(256.0))).is_ok());
        // The source manifest changed (fs 256 → 512) under the stale entry ⇒ fail.
        assert!(verify_consistency(&entry, &rec("tuh@v3", "abir", "aa", eeg_meta(512.0))).is_err());
    }

    #[test]
    fn lineage_neighborhood_is_projected() {
        use crate::lineage_db::{ArtifactRow, EdgeRow};
        let (db, _td) = lineage();
        // tuh(aa) → produced by "ingest"; consumed by an "encode" output "bb".
        db.record_artifact(&ArtifactRow {
            job_id: "j".into(),
            stage_idx: 0,
            stage_name: "ingest".into(),
            content_hash: "aa".into(),
            kind: "abir".into(),
            schema_ver: 1,
            sidecar_path: None,
            produced_unix: Some(1),
        })
        .unwrap();
        db.record_edge(&EdgeRow {
            job_id: "j".into(),
            to_idx: 1,
            input_hash: "aa".into(),
            output_hash: "bb".into(),
        })
        .unwrap();
        let e = project(
            &rec("tuh@v3", "abir", "aa", eeg_meta(256.0)),
            &db,
            Visibility::All,
        )
        .unwrap();
        assert_eq!(e.produced_by.as_deref(), Some("ingest"));
        assert_eq!(e.consumers, vec!["bb".to_string()]);
    }

    fn run_in(db: &LineageDb, job: &str, tenant: &str) {
        db.record_run(&crate::lineage_db::RunRow {
            job_id: job.into(),
            recipe: "r".into(),
            tenant: tenant.into(),
            ..Default::default()
        })
        .unwrap();
    }

    /// `job` produced `hash` at `at`, which is also the stage's index (a
    /// job holds one artifact per stage).
    fn produced(db: &LineageDb, job: &str, stage: &str, hash: &str, at: i64) {
        db.record_artifact(&crate::lineage_db::ArtifactRow {
            job_id: job.into(),
            stage_idx: at,
            stage_name: stage.into(),
            content_hash: hash.into(),
            kind: "abir".into(),
            schema_ver: 1,
            sidecar_path: None,
            produced_unix: Some(at),
        })
        .unwrap();
    }

    fn consumed(db: &LineageDb, job: &str, input: &str, output: &str) {
        db.record_edge(&crate::lineage_db::EdgeRow {
            job_id: job.into(),
            to_idx: 1,
            input_hash: input.into(),
            output_hash: output.into(),
        })
        .unwrap();
    }

    /// A cloud view kept the whole lineage neighborhood of an unrestricted
    /// dataset, so it named what restricted runs made of it: the hashes of
    /// their outputs. The consumers now pass the export boundary; the stage
    /// that produced the bytes still shows when every run that produced them
    /// passes it.
    #[test]
    fn cloud_view_shows_only_the_exportable_neighborhood() {
        let (db, _td) = lineage();
        run_in(&db, "job-open", "research/dev");
        run_in(&db, "job-clinical", "clinical/prod");
        run_in(&db, "job-badtenant", "a/b/c");
        produced(&db, "job-open", "ingest", "aa", 1);
        // Its consumers. `job-orphan` has no run in the index.
        for (job, output) in [
            ("job-open", "open-out"),
            ("job-clinical", "phi-out"),
            ("job-orphan", "orphan-out"),
            ("job-badtenant", "badtenant-out"),
        ] {
            consumed(&db, job, "aa", output);
        }
        let td = tempfile::tempdir().unwrap();
        let datasets = crate::datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        crate::datasets_db::add(&datasets, &rec("tuh@v3", "abir", "aa", eeg_meta(256.0))).unwrap();

        let local = build_index(&datasets, &db, false).unwrap();
        assert_eq!(local[0].produced_by.as_deref(), Some("ingest"));
        assert_eq!(
            local[0].consumers,
            ["badtenant-out", "open-out", "orphan-out", "phi-out"]
        );

        let cloud = build_index(&datasets, &db, true).unwrap();
        assert!(!cloud[0].clinical, "the dataset itself is exportable");
        assert_eq!(cloud[0].produced_by.as_deref(), Some("ingest"));
        assert_eq!(cloud[0].consumers, ["open-out"]);
        let q = CatalogQuery::parse("modality:eeg").unwrap();
        let hits = search(&cloud, |_| vec![], &q, true);
        assert_eq!(hits.len(), 1);
        let shown = serde_json::to_string(&hits).unwrap();
        for hidden in ["phi-out", "orphan-out", "badtenant-out"] {
            assert!(!shown.contains(hidden), "{hidden} in a cloud view: {shown}");
        }
    }

    /// A cloud view judged an entry only by its own record's metadata, so it
    /// listed the name, hash and schema of bytes `blut lineage graph`
    /// withholds: bytes pinned into a restricted tenant, bytes another,
    /// restricted record holds, and bytes a restricted run produced. Each
    /// such entry is now left out.
    #[test]
    fn cloud_view_leaves_out_an_entry_whose_bytes_the_export_withholds() {
        let (db, _td) = lineage();
        run_in(&db, "job-open", "research/dev");
        run_in(&db, "job-clinical", "clinical/prod");
        let td = tempfile::tempdir().unwrap();
        let datasets = crate::datasets_db::open_at(&td.path().join("datasets.db")).unwrap();
        let add = |record: &DatasetRecord| crate::datasets_db::add(&datasets, record).unwrap();

        // Exportable: an open run produced it, and its consumer is open.
        add(&rec("open@v1", "abir", "open-bytes", eeg_meta(256.0)));
        produced(&db, "job-open", "ingest", "open-bytes", 1);
        consumed(&db, "job-open", "open-bytes", "open-out");
        // A clinical run produced the same bytes as an open one.
        add(&rec("mixed@v1", "abir", "mixed-bytes", eeg_meta(256.0)));
        produced(&db, "job-open", "ingest", "mixed-bytes", 2);
        produced(&db, "job-clinical", "phi-ingest", "mixed-bytes", 3);
        consumed(&db, "job-open", "mixed-bytes", "mixed-out");
        // Two records of the same bytes, one restricted; an open run made them.
        add(&rec("twin-open@v1", "abir", "twin-bytes", eeg_meta(256.0)));
        let mut restricted = eeg_meta(256.0);
        restricted["restricted"] = serde_json::json!(true);
        add(&rec("twin-restricted@v1", "abir", "twin-bytes", restricted));
        produced(&db, "job-open", "ingest", "twin-bytes", 4);
        consumed(&db, "job-open", "twin-bytes", "twin-out");
        // A raw source with unrestricted metadata, pinned into a clinical
        // tenant: `dataset ingest` has no tenant flag, so this is how data
        // becomes clinical.
        let file = td.path().join("pinned.jsonl");
        std::fs::write(&file, "{\"x\":1}\n").unwrap();
        let mut pinned = rec(
            "pinned",
            "jsonl",
            &crate::datasets_db::compute_file_sha256(&file).unwrap(),
            serde_json::json!({ "modality": "eeg", "fs": 256 }),
        );
        pinned.source_path = file;
        add(&pinned);
        let clinical = crate::tenant::Tenant::parse("clinical/prod").unwrap();
        let binding =
            crate::dataset_registry::pin(&datasets, "pinned", "dataset://pinned@v1", &clinical, 1)
                .unwrap();
        assert!(binding.clinical);

        let q = CatalogQuery::parse("modality:eeg").unwrap();
        let local = build_index(&datasets, &db, false).unwrap();
        let listed = |entries: &[CatalogEntry], cloud: bool| -> Vec<String> {
            let mut names: Vec<String> = search(entries, |_| vec![], &q, cloud)
                .iter()
                .map(|e| e.name.clone())
                .collect();
            names.sort();
            names
        };
        assert_eq!(
            listed(&local, false),
            ["mixed", "open", "pinned", "twin-open", "twin-restricted"],
            "a local view lists every record"
        );
        assert!(!local.iter().find(|e| e.name == "pinned").unwrap().clinical);

        let cloud = build_index(&datasets, &db, true).unwrap();
        assert_eq!(listed(&cloud, true), ["open"]);
        for entry in cloud.iter().filter(|e| e.name != "open") {
            assert!(entry.clinical, "{}", entry.name);
            assert_eq!(entry.produced_by, None, "{}", entry.name);
            assert!(entry.consumers.is_empty(), "{}", entry.name);
        }
        let open = cloud.iter().find(|e| e.name == "open").unwrap();
        assert_eq!(open.produced_by.as_deref(), Some("ingest"));
        assert_eq!(open.consumers, ["open-out"]);
        let shown = serde_json::to_string(&search(&cloud, |_| vec![], &q, true)).unwrap();
        for hidden in ["mixed", "twin", "pinned", pinned.sha256.as_str()] {
            assert!(!shown.contains(hidden), "{hidden} in a cloud view: {shown}");
        }
    }

    /// A registry that cannot judge the entry's bytes withholds them, with
    /// the stage that produced them and every consumer: an error never shows
    /// a hash.
    #[test]
    fn a_registry_error_leaves_the_entry_out_of_a_cloud_view() {
        let (db, _td) = lineage();
        run_in(&db, "job-open", "research/dev");
        produced(&db, "job-open", "ingest", "aa", 1);
        consumed(&db, "job-open", "aa", "open-out");
        let record = rec("tuh@v3", "abir", "aa", eeg_meta(256.0));

        let open = |_: &str| -> Result<bool> { Ok(false) };
        let entry = project(&record, &db, Visibility::Export(&open)).unwrap();
        assert!(!entry.clinical);
        assert_eq!(entry.produced_by.as_deref(), Some("ingest"));
        assert_eq!(entry.consumers, ["open-out"]);

        let broken = |_: &str| -> Result<bool> { Err(TrainError::other("registry unreadable")) };
        let entry = project(&record, &db, Visibility::Export(&broken)).unwrap();
        assert!(
            entry.clinical,
            "an entry the registry cannot judge is withheld"
        );
        assert_eq!(entry.produced_by, None);
        assert!(entry.consumers.is_empty(), "{:?}", entry.consumers);
    }

    /// A lineage index that cannot judge a hash (here, its runs table is
    /// gone) withholds that hash: the entry's own bytes with its producing
    /// stage, or a consumer.
    #[test]
    fn a_lineage_error_withholds_what_it_judged() {
        let (db, td) = lineage();
        run_in(&db, "job-open", "research/dev");
        // `made`: an open run produced it. `raw`: no run did; the registry
        // judges it. Each has a consumer an open run made.
        produced(&db, "job-open", "ingest", "made", 1);
        consumed(&db, "job-open", "made", "made-out");
        consumed(&db, "job-open", "raw", "raw-out");
        let made = rec("made@v1", "abir", "made", eeg_meta(256.0));
        let raw = rec("raw@v1", "abir", "raw", eeg_meta(256.0));
        let open = |_: &str| -> Result<bool> { Ok(false) };

        let entry = project(&made, &db, Visibility::Export(&open)).unwrap();
        assert_eq!(
            (entry.clinical, entry.produced_by.as_deref()),
            (false, Some("ingest"))
        );
        assert_eq!(entry.consumers, ["made-out"]);
        let entry = project(&raw, &db, Visibility::Export(&open)).unwrap();
        assert_eq!(entry.consumers, ["raw-out"]);

        Connection::open(td.path().join("l.db"))
            .unwrap()
            .execute_batch("ALTER TABLE runs RENAME TO runs_unreadable")
            .unwrap();
        let entry = project(&made, &db, Visibility::Export(&open)).unwrap();
        assert!(entry.clinical, "bytes whose producer cannot be judged");
        assert_eq!(entry.produced_by, None);
        assert!(entry.consumers.is_empty(), "{:?}", entry.consumers);
        let entry = project(&raw, &db, Visibility::Export(&open)).unwrap();
        assert!(!entry.clinical, "the registry judged the raw bytes");
        assert!(
            entry.consumers.is_empty(),
            "a consumer whose run cannot be judged: {:?}",
            entry.consumers
        );
    }
}
