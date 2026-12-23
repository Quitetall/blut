// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The registries an export reads, loaded once per boundary, read-only.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, params};

use crate::datasets_db::DatasetRecord;
use crate::error::{Result, TrainError};

/// One record of the dataset registry, as the boundary judges it.
pub(super) struct RegistryRecord {
    pub(super) record: DatasetRecord,
    /// Its metadata makes it restricted, or cannot be read (fail closed).
    pub(super) restricted: bool,
    /// `source_path`, canonical when it exists.
    pub(super) path: PathBuf,
    /// `source_path` as registered, `.` and `..` folded away.
    pub(super) given: PathBuf,
}

/// One `dataset://` binding of some bytes.
pub(super) struct Pin {
    pub(super) tenant: String,
    pub(super) clinical: bool,
}

impl Pin {
    /// A pin into a restricted or unparseable tenant, or one whose clinical
    /// bit is set: the bit is not trusted alone, the tenant re-derives it.
    pub(super) fn restricted(&self) -> bool {
        self.clinical || !super::judge::tenant_label_internal(&self.tenant)
    }
}

/// The dataset registry: every record and every binding, by lowercase
/// SHA-256 and by canonical path.
#[derive(Default)]
pub(super) struct RegistrySnapshot {
    /// A registry file exists.
    pub(super) present: bool,
    pub(super) records: Vec<RegistryRecord>,
    by_sha: HashMap<String, Vec<usize>>,
    pins: HashMap<String, Vec<Pin>>,
    /// Each `dataset://<name>@<version>` binding by `(tenant, name,
    /// version)`: the bytes it pins and the id of their record.
    bindings: HashMap<(String, String, String), (String, String)>,
    /// Each record by its id.
    by_id: HashMap<String, usize>,
    /// Each record by every string that names it: its name, the name before
    /// `@`, its id, its paths as written and canonical, its declared source
    /// ids.
    by_string: HashMap<String, Vec<usize>>,
    /// Each record by its path, lexical and canonical.
    by_path: HashMap<PathBuf, Vec<usize>>,
}

impl RegistrySnapshot {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let Some(conn) = crate::datasets_db::open_read_only_at(path)? else {
            return Ok(Self::default());
        };
        let mut snap = Self {
            present: true,
            ..Self::default()
        };
        if table_exists(&conn, "datasets")? {
            let mut stmt = conn
                .prepare(
                    "SELECT id, name, kind, source_path, sha256, n_examples, n_tokens, created_at,
                            metadata
                     FROM datasets ORDER BY created_at DESC, name ASC",
                )
                .map_err(|e| TrainError::other(format!("registry prepare: {e}")))?;
            let rows = stmt
                .query_map([], |row| {
                    // A metadata value that is not text (a blob) cannot be
                    // classified: the record is restricted.
                    let metadata: rusqlite::types::Value = row.get(8)?;
                    let (metadata, unreadable) = match metadata {
                        rusqlite::types::Value::Null => (None, false),
                        rusqlite::types::Value::Text(text) => (Some(text), false),
                        _ => (None, true),
                    };
                    Ok((
                        DatasetRecord {
                            id: row.get(0)?,
                            name: row.get(1)?,
                            kind: row.get(2)?,
                            source_path: PathBuf::from(row.get::<_, String>(3)?),
                            sha256: row.get(4)?,
                            n_examples: row.get(5)?,
                            n_tokens: row.get(6)?,
                            created_at: row.get(7)?,
                            metadata,
                        },
                        unreadable,
                    ))
                })
                .map_err(|e| TrainError::other(format!("registry query: {e}")))?;
            for row in rows {
                let (record, unreadable) =
                    row.map_err(|e| TrainError::other(format!("registry row: {e}")))?;
                let restricted = unreadable
                    || crate::dataset_registry::metadata_restricted(record.metadata.as_deref());
                let path = canonical(&record.source_path);
                let index = snap.records.len();
                snap.by_sha
                    .entry(record.sha256.to_ascii_lowercase())
                    .or_default()
                    .push(index);
                snap.by_id.entry(record.id.clone()).or_insert(index);
                let mut names = vec![
                    record.name.clone(),
                    record.id.clone(),
                    record.source_path.display().to_string(),
                    path.display().to_string(),
                ];
                if let Some((base, _)) = record.name.split_once('@') {
                    names.push(base.to_string());
                }
                if let Ok(Some(sources)) =
                    crate::dataset_sources::from_metadata(record.metadata.as_deref())
                {
                    names.extend(sources.into_iter().map(|s| s.id));
                }
                names.retain(|n| !n.is_empty());
                names.sort();
                names.dedup();
                for name in names {
                    snap.by_string.entry(name).or_default().push(index);
                }
                let given = super::judge::lexical(&record.source_path);
                for at in [given.clone(), path.clone()] {
                    let slot = snap.by_path.entry(at).or_default();
                    if !slot.contains(&index) {
                        slot.push(index);
                    }
                }
                snap.records.push(RegistryRecord {
                    record,
                    restricted,
                    path,
                    given,
                });
            }
        }
        if table_exists(&conn, "dataset_refs")? {
            let mut stmt = conn
                .prepare(
                    "SELECT tenant, manifest_sha256, clinical, name, version, dataset_id
                     FROM dataset_refs",
                )
                .map_err(|e| TrainError::other(format!("bindings prepare: {e}")))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)? != 0,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, String>(5)?,
                    ))
                })
                .map_err(|e| TrainError::other(format!("bindings query: {e}")))?;
            for row in rows {
                let (tenant, sha, clinical, name, version, dataset_id) =
                    row.map_err(|e| TrainError::other(format!("bindings row: {e}")))?;
                let sha = sha.to_ascii_lowercase();
                snap.bindings
                    .insert((tenant.clone(), name, version), (sha.clone(), dataset_id));
                snap.pins
                    .entry(sha)
                    .or_default()
                    .push(Pin { tenant, clinical });
            }
        }
        Ok(snap)
    }

    /// The index of `record` in the snapshot: the record with its id and
    /// name.
    pub(super) fn index_of(&self, record: &DatasetRecord) -> Option<usize> {
        self.by_id
            .get(&record.id)
            .copied()
            .filter(|&i| self.records[i].record.name == record.name)
    }

    /// The records a whole string names (a name, an id, a path, a declared
    /// source id).
    pub(super) fn records_named(&self, text: &str) -> &[usize] {
        self.by_string.get(text).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The records whose path is exactly `path`.
    pub(super) fn records_at(&self, path: &Path) -> &[usize] {
        self.by_path.get(path).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The SHA-256s of the records that start with the lowercase hex
    /// `prefix`.
    pub(super) fn shas_with_prefix(&self, prefix: &str) -> Vec<String> {
        self.by_sha
            .keys()
            .chain(self.pins.keys())
            .filter(|sha| sha.starts_with(prefix))
            .cloned()
            .collect()
    }

    /// The records holding the bytes `sha256` (any case).
    pub(super) fn records_with_sha(&self, sha256: &str) -> impl Iterator<Item = &RegistryRecord> {
        self.by_sha
            .get(&sha256.to_ascii_lowercase())
            .into_iter()
            .flatten()
            .map(|&i| &self.records[i])
    }

    /// Whether a record holding the bytes `sha256` has restricted metadata.
    pub(super) fn metadata_restricted(&self, sha256: &str) -> bool {
        self.records_with_sha(sha256).any(|r| r.restricted)
    }

    /// Whether a binding of the bytes `sha256` is restricted.
    pub(super) fn pin_restricted(&self, sha256: &str) -> bool {
        self.pins
            .get(&sha256.to_ascii_lowercase())
            .is_some_and(|pins| pins.iter().any(Pin::restricted))
    }

    /// What `dataset://<name>@<version>` names in `tenant`: the bytes it
    /// pins and their record, when the binding exists.
    pub(super) fn binding(
        &self,
        tenant: &str,
        name: &str,
        version: &str,
    ) -> Option<(&str, Option<&RegistryRecord>)> {
        let (sha, id) =
            self.bindings
                .get(&(tenant.to_string(), name.to_string(), version.to_string()))?;
        Some((sha, self.by_id.get(id).map(|&i| &self.records[i])))
    }

    /// The records a path read names, given in each of its `forms` (as
    /// written, and canonical): those whose path, as registered or
    /// canonical, is the read's path, lies inside it or contains it; and,
    /// since a read may run on past its path into the rest of its argument
    /// (`/srv/EEG Exports/rec.edf --epochs 3`), those whose path the read's
    /// text starts with at a boundary ([`text_names`]).
    pub(super) fn records_near_path<'s>(
        &'s self,
        forms: &'s [PathBuf],
    ) -> impl Iterator<Item = &'s RegistryRecord> + 's {
        self.records.iter().filter(move |r| {
            forms.iter().any(|path| {
                [&r.path, &r.given].into_iter().any(|at| {
                    at.starts_with(path)
                        || path.starts_with(at)
                        || text_names(
                            path.as_os_str().as_encoded_bytes(),
                            at.as_os_str().as_encoded_bytes(),
                        )
                })
            })
        })
    }

    /// The records a relative path `rel` names wherever the folder it is
    /// relative to is: those whose path, as registered or canonical, holds
    /// it as two or more whole components ([`relative_names`]):
    /// `ward/rec.edf` names `/srv/ward/rec.edf` and a file in the folder
    /// `/srv/site/ward`, and the folder `site/ward` names
    /// `/srv/site/ward/rec.edf`.
    pub(super) fn records_holding<'s>(
        &'s self,
        rel: &'s str,
    ) -> impl Iterator<Item = &'s RegistryRecord> + 's {
        self.records.iter().filter(move |r| {
            [&r.path, &r.given]
                .into_iter()
                .any(|at| relative_names(rel.as_bytes(), at.as_os_str().as_encoded_bytes()))
        })
    }

    /// The records whose path lies inside `dir`.
    pub(super) fn records_inside<'s>(
        &'s self,
        dir: &'s Path,
    ) -> impl Iterator<Item = &'s RegistryRecord> + 's {
        self.records.iter().filter(move |r| r.path.starts_with(dir))
    }

    /// Every restricted record's bytes: restricted metadata or a restricted
    /// binding.
    pub(super) fn withheld_shas(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .records
            .iter()
            .filter(|r| r.restricted)
            .map(|r| r.record.sha256.to_ascii_lowercase())
            .chain(
                self.pins
                    .iter()
                    .filter(|(_, pins)| pins.iter().any(Pin::restricted))
                    .map(|(sha, _)| sha.clone()),
            )
            .collect();
        out.sort();
        out.dedup();
        out
    }
}

/// Whether the path text `text`, which may run on past its path into the
/// rest of its argument, names the registered path `record` or a path in it
/// (`text` starts with `record`, then ends, or goes on with `/` or a
/// delimiter), or a folder `record` is in (`text` stops, or reaches a
/// delimiter, where `record` goes on with `/`). The root alone names nothing.
pub(super) fn text_names(text: &[u8], record: &[u8]) -> bool {
    let ends = |at: usize| {
        text.get(at)
            .is_none_or(|&b| crate::lineage_db::bridge::ends_path_byte(b))
    };
    let shared = text.iter().zip(record).take_while(|(a, b)| a == b).count();
    if shared == record.len() {
        return shared > 1 && (ends(shared) || text[shared] == b'/');
    }
    shared > 1 && ends(shared) && (record[shared] == b'/' || record[shared - 1] == b'/')
}

/// Whether the relative path text `rel` (it may run on past its path into
/// the rest of its argument) names the registered path `record` wherever the
/// folder it is relative to is: from the start of one of `record`'s
/// components, `record` goes on as `rel` does, over two or more whole
/// components, until one of them ends. Either `rel` holds the rest of
/// `record` (`record` is what `rel` names, or a folder it lies in: `rel`
/// ends there, or goes on with `/` or a delimiter), or `rel` ends, or
/// reaches a delimiter, where `record` goes on with `/` (`rel` names a folder
/// `record` lies in). One component alone (`rec.edf`, `ward`) would name
/// every file or folder of that name anywhere.
pub(super) fn relative_names(rel: &[u8], record: &[u8]) -> bool {
    let ends = |text: &[u8], at: usize| {
        text.get(at)
            .is_none_or(|&b| crate::lineage_db::bridge::ends_path_byte(b))
    };
    let components = |text: &[u8]| text.split(|&b| b == b'/').filter(|c| !c.is_empty()).count();
    record
        .iter()
        .enumerate()
        .filter(|&(_, &b)| b == b'/')
        .map(|(i, _)| &record[i + 1..])
        .any(|tail| {
            let shared = rel.iter().zip(tail).take_while(|(a, b)| a == b).count();
            if shared == tail.len() {
                components(tail) >= 2 && (ends(rel, shared) || rel[shared] == b'/')
            } else {
                shared > 0
                    && ends(rel, shared)
                    && (tail[shared] == b'/' || tail[shared - 1] == b'/')
                    && components(&rel[..shared]) >= 2
            }
        })
}

/// The model registry's tenant of each model hash.
#[derive(Default)]
pub(super) struct ModelSnapshot {
    tenants: HashMap<String, Vec<String>>,
    /// Each `model://<name>@<alias>` pointer by `(tenant, name, alias)`.
    pointers: HashMap<(String, String, String), String>,
}

impl ModelSnapshot {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let Some(conn) = crate::model_registry::open_read_only(path)? else {
            return Ok(Self::default());
        };
        let mut snap = Self::default();
        if !table_exists(&conn, "models")? {
            return Ok(snap);
        }
        let mut stmt = conn
            .prepare("SELECT model_hash, tenant FROM models")
            .map_err(|e| TrainError::other(format!("models prepare: {e}")))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })
            .map_err(|e| TrainError::other(format!("models query: {e}")))?;
        for row in rows {
            let (hash, tenant) = row.map_err(|e| TrainError::other(format!("models row: {e}")))?;
            snap.tenants
                .entry(super::judge::normal_hash(&hash))
                .or_default()
                .push(tenant);
        }
        if table_exists(&conn, "model_pointers")? {
            let mut stmt = conn
                .prepare("SELECT tenant, name, alias, model_hash FROM model_pointers")
                .map_err(|e| TrainError::other(format!("pointers prepare: {e}")))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        (row.get::<_, String>(0)?, row.get(1)?, row.get(2)?),
                        row.get::<_, String>(3)?,
                    ))
                })
                .map_err(|e| TrainError::other(format!("pointers query: {e}")))?;
            for row in rows {
                let (key, hash) =
                    row.map_err(|e| TrainError::other(format!("pointers row: {e}")))?;
                snap.pointers.insert(key, super::judge::normal_hash(&hash));
            }
        }
        Ok(snap)
    }

    /// The checkpoint `model://<name>@<alias>` names in `tenant`.
    pub(super) fn pointer(&self, tenant: &str, name: &str, alias: &str) -> Option<&str> {
        self.pointers
            .get(&(tenant.to_string(), name.to_string(), alias.to_string()))
            .map(String::as_str)
    }

    /// The tenants `hash` is registered under (any case, with or without
    /// `sha256:`).
    pub(super) fn tenants_of(&self, hash: &str) -> &[String] {
        self.tenants
            .get(&super::judge::normal_hash(hash))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// The registered hashes that start with the lowercase hex `prefix`.
    pub(super) fn hashes_with_prefix(&self, prefix: &str) -> Vec<String> {
        self.tenants
            .keys()
            .filter(|hash| hash.starts_with(prefix))
            .cloned()
            .collect()
    }
}

/// `path` canonical when it exists, else as given.
pub(super) fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn table_exists(conn: &Connection, table: &str) -> Result<bool> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
        params![table],
        |row| row.get(0),
    )
    .map_err(|e| TrainError::other(format!("look up table {table}: {e}")))
}
