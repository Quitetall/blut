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
}

/// How a string names a registry record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Naming {
    /// A string another record may share: the name before `@` (`tuh` of
    /// `tuh@v1`), a declared source id.
    Alias,
    /// The record's own name, id or path.
    Identity,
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
    /// Each record by its id.
    by_id: HashMap<String, usize>,
    /// Each record by every string that names it, and how: its name, its
    /// id and its paths (as written, lexical and canonical) are its own; the
    /// name before `@` and its declared source ids it may share with other
    /// records ([`Naming::Alias`]). Each also as the backstop reads text
    /// (`super::redact::projected`).
    by_string: HashMap<String, Vec<(usize, Naming)>>,
    /// Each string of [`by_string`](Self::by_string) that is not one token
    /// (a path, a name with a space): by the first token it holds, longest
    /// first, so running text is searched only for those it could hold.
    phrases: HashMap<String, Vec<String>>,
    /// Such strings that hold no token at all.
    bare_phrases: Vec<String>,
    /// Each record by its path, lexical, canonical and as the backstop
    /// reads text.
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
                let lexical = super::judge::lexical(&record.source_path);
                let mut names = vec![
                    (record.name.clone(), Naming::Identity),
                    (record.id.clone(), Naming::Identity),
                    (record.source_path.display().to_string(), Naming::Identity),
                    (lexical.display().to_string(), Naming::Identity),
                    (path.display().to_string(), Naming::Identity),
                ];
                if let Some((base, _)) = record.name.split_once('@') {
                    names.push((base.to_string(), Naming::Alias));
                }
                if let Ok(Some(sources)) =
                    crate::dataset_sources::from_metadata(record.metadata.as_deref())
                {
                    names.extend(sources.into_iter().map(|s| (s.id, Naming::Alias)));
                }
                // Each also as the backstop reads text (a name or a path that
                // holds `%20` or `\ ` literally): text is read so.
                let names = names.into_iter().flat_map(|(name, naming)| {
                    [(super::redact::projected(&name), naming), (name, naming)]
                });
                for (name, naming) in names {
                    if name.trim().is_empty() {
                        continue;
                    }
                    let slot = snap.by_string.entry(name).or_default();
                    match slot.iter_mut().find(|(i, _)| *i == index) {
                        // A string that is both: the record's own.
                        Some((_, was)) => *was = (*was).max(naming),
                        None => slot.push((index, naming)),
                    }
                }
                let read = PathBuf::from(super::redact::projected(&lexical.display().to_string()));
                for at in [lexical, path.clone(), read] {
                    let slot = snap.by_path.entry(at).or_default();
                    if !slot.contains(&index) {
                        slot.push(index);
                    }
                }
                snap.records.push(RegistryRecord {
                    record,
                    restricted,
                    path,
                });
            }
        }
        snap.index_phrases();
        if table_exists(&conn, "dataset_refs")? {
            let mut stmt = conn
                .prepare("SELECT tenant, manifest_sha256, clinical FROM dataset_refs")
                .map_err(|e| TrainError::other(format!("bindings prepare: {e}")))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)? != 0,
                    ))
                })
                .map_err(|e| TrainError::other(format!("bindings query: {e}")))?;
            for row in rows {
                let (tenant, sha, clinical) =
                    row.map_err(|e| TrainError::other(format!("bindings row: {e}")))?;
                snap.pins
                    .entry(sha.to_ascii_lowercase())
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
    /// source id), and how.
    pub(super) fn records_named(&self, text: &str) -> &[(usize, Naming)] {
        self.by_string.get(text).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The record strings that are not one token and begin with the token
    /// `token` (their first), longest first.
    pub(super) fn phrases_from(&self, token: &str) -> &[String] {
        self.phrases.get(token).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The record strings that hold no token at all.
    pub(super) fn bare_phrases(&self) -> &[String] {
        &self.bare_phrases
    }

    /// Index every record string that is not one token by its first token.
    fn index_phrases(&mut self) {
        let is_token = super::redact::is_token_char;
        for text in self.by_string.keys() {
            if text.chars().all(is_token) {
                continue;
            }
            match text.split(|c: char| !is_token(c)).find(|t| !t.is_empty()) {
                Some(first) => self
                    .phrases
                    .entry(first.to_string())
                    .or_default()
                    .push(text.clone()),
                None => self.bare_phrases.push(text.clone()),
            }
        }
        let longest_first = |list: &mut Vec<String>| {
            list.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        };
        self.phrases.values_mut().for_each(longest_first);
        longest_first(&mut self.bare_phrases);
    }

    /// The records whose path is exactly `path`.
    pub(super) fn records_at(&self, path: &Path) -> &[usize] {
        self.by_path.get(path).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The SHA-256s of the records and bindings whose first 8 characters
    /// occur in the lowercase hex run `hex`.
    pub(super) fn shas_in(&self, hex: &str) -> Vec<String> {
        self.by_sha
            .keys()
            .chain(self.pins.keys())
            .filter(|sha| head_in(sha, hex))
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

    /// The records whose path is `path`, lies inside it, or contains it.
    pub(super) fn records_near_path<'s>(
        &'s self,
        path: &'s Path,
    ) -> impl Iterator<Item = &'s RegistryRecord> + 's {
        self.records
            .iter()
            .filter(move |r| r.path.starts_with(path) || path.starts_with(&r.path))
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

/// The model registry's tenant of each model hash.
#[derive(Default)]
pub(super) struct ModelSnapshot {
    tenants: HashMap<String, Vec<String>>,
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
        Ok(snap)
    }

    /// The tenants `hash` is registered under (any case, with or without
    /// `sha256:`).
    pub(super) fn tenants_of(&self, hash: &str) -> &[String] {
        self.tenants
            .get(&super::judge::normal_hash(hash))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// The registered hashes whose first 8 characters occur in the
    /// lowercase hex run `hex`.
    pub(super) fn hashes_in(&self, hex: &str) -> Vec<String> {
        self.tenants
            .keys()
            .filter(|hash| head_in(hash, hex))
            .cloned()
            .collect()
    }
}

/// Whether the first 8 characters of `hash` occur in the hex run `hex`.
pub(super) fn head_in(hash: &str, hex: &str) -> bool {
    hash.get(..8).is_some_and(|head| hex.contains(head))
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
