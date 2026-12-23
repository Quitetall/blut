// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The registries an export reads, loaded once per boundary, read-only.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Bound;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, params};

use crate::datasets_db::DatasetRecord;
use crate::error::{Result, TrainError};

/// One record of the dataset registry, as the boundary judges it.
pub(super) struct RegistryRecord {
    pub(super) record: DatasetRecord,
    /// Its metadata makes it restricted, or cannot be read (fail closed).
    pub(super) restricted: bool,
    /// Its bytes are, or hold, restricted data (`RegistrySnapshot::load`):
    /// a pin of them, an artifact holding them and a read of its path all
    /// read restricted data.
    pub(super) bytes_restricted: bool,
    /// `source_path`, canonical when it exists.
    pub(super) path: PathBuf,
    /// `path` is a directory: another version at its path holds what it
    /// holds. A file version is its own bytes, which a pin checks against
    /// the live file.
    pub(super) dir: bool,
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
    /// Each record by every string that names it: its name, the name before
    /// `@`, its id, its paths as written and canonical, its declared source
    /// ids.
    by_string: HashMap<String, Vec<usize>>,
    /// Each record by its path, lexical and canonical.
    by_path: HashMap<PathBuf, Vec<usize>>,
    /// The paths of the records whose bytes are restricted data whole (their
    /// metadata is restricted, they lie inside such a record, they are a
    /// directory at its path, or they are its bytes under another name), in
    /// path order: the paths inside one sort together, right after it.
    restricted_paths: BTreeSet<PathBuf>,
    /// The paths of the records whose bytes are, or hold, restricted data:
    /// `restricted_paths`, and each record that holds one of these inside
    /// it, or is a directory at one, or holds its bytes under another name.
    holding_paths: BTreeSet<PathBuf>,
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
                let lexical = super::judge::lexical(&record.source_path);
                for at in [lexical, path.clone()] {
                    let slot = snap.by_path.entry(at).or_default();
                    if !slot.contains(&index) {
                        slot.push(index);
                    }
                }
                let dir = path.is_dir();
                snap.records.push(RegistryRecord {
                    record,
                    restricted,
                    bytes_restricted: false,
                    path,
                    dir,
                });
            }
            snap.judge_bytes();
        }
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

    /// Whether a record holding the bytes `sha256` holds restricted bytes:
    /// its metadata is restricted, or a restricted record lies inside or
    /// around its path.
    pub(super) fn bytes_restricted(&self, sha256: &str) -> bool {
        self.records_with_sha(sha256).any(|r| r.bytes_restricted)
    }

    /// Whether a binding of the bytes `sha256` is restricted.
    pub(super) fn pin_restricted(&self, sha256: &str) -> bool {
        self.pins
            .get(&sha256.to_ascii_lowercase())
            .is_some_and(|pins| pins.iter().any(Pin::restricted))
    }

    /// Which records' bytes are, or hold, restricted data, by the path rule
    /// and by their bytes: `restricted_paths`, `holding_paths` and each
    /// record's `bytes_restricted`.
    ///
    /// Restricted data whole: a record with restricted metadata, a record
    /// inside one whose bytes are, a directory at its path (the same
    /// directory), and a record of the same bytes under another name or
    /// path. Holding it: each of those, a record around one that holds it
    /// (an open directory that holds a clinical record), a directory at its
    /// path, and a record of the same bytes. A file at the path of a
    /// restricted record is another version of what is there: its own bytes,
    /// which a pin checks against the live file.
    ///
    /// Only paths of the first kind make what lies inside them restricted:
    /// an open file beside a clinical directory, in an open directory that
    /// holds both, stays open.
    fn judge_bytes(&mut self) {
        let records = &self.records;
        let mut by_path: BTreeMap<&Path, Vec<usize>> = BTreeMap::new();
        for (index, record) in records.iter().enumerate() {
            by_path.entry(&record.path).or_default().push(index);
        }
        let same_bytes = |index: usize| {
            self.by_sha
                .get(&records[index].record.sha256.to_ascii_lowercase())
                .into_iter()
                .flatten()
                .copied()
        };
        let directories_at = |path: &Path| {
            by_path
                .get(path)
                .into_iter()
                .flatten()
                .copied()
                .filter(|&j| records[j].dir)
                .collect::<Vec<_>>()
        };
        // Restricted data whole, from the records with restricted metadata.
        let mut whole = vec![false; records.len()];
        let mut pending: Vec<usize> = (0..records.len())
            .filter(|&i| records[i].restricted)
            .collect();
        while let Some(index) = pending.pop() {
            if std::mem::replace(&mut whole[index], true) {
                continue;
            }
            let path = records[index].path.as_path();
            pending.extend(same_bytes(index));
            pending.extend(directories_at(path));
            pending.extend(
                by_path
                    .range::<Path, _>((Bound::Excluded(path), Bound::Unbounded))
                    .take_while(|(inside, _)| inside.starts_with(path))
                    .flat_map(|(_, indices)| indices.iter().copied()),
            );
        }
        // Holding it, from those.
        let mut holding = vec![false; records.len()];
        let mut pending: Vec<usize> = (0..records.len()).filter(|&i| whole[i]).collect();
        while let Some(index) = pending.pop() {
            if std::mem::replace(&mut holding[index], true) {
                continue;
            }
            let path = records[index].path.as_path();
            pending.extend(same_bytes(index));
            pending.extend(directories_at(path));
            pending.extend(
                around(path).flat_map(|around| by_path.get(around).into_iter().flatten().copied()),
            );
        }
        let (mut restricted_paths, mut holding_paths) = (BTreeSet::new(), BTreeSet::new());
        for (index, record) in records.iter().enumerate() {
            if whole[index] {
                restricted_paths.insert(record.path.clone());
            }
            if holding[index] {
                holding_paths.insert(record.path.clone());
            }
        }
        self.restricted_paths = restricted_paths;
        self.holding_paths = holding_paths;
        for (record, holding) in self.records.iter_mut().zip(holding) {
            record.bytes_restricted = holding;
        }
    }

    /// Whether reading `path` reads restricted data (path components
    /// compared, as `Path::starts_with` does): a record whose bytes are, or
    /// hold, restricted data lies at or inside it, or one whose bytes are
    /// restricted data whole lies around it. The rule a read of a path, and
    /// an artifact directory, are judged by.
    pub(super) fn restricted_near(&self, path: &Path) -> bool {
        self.restricted_around(path) || first_inside(&self.holding_paths, path, true)
    }

    /// Whether `path` lies inside a record whose bytes are restricted data
    /// whole, not at it: its bytes are part of them.
    pub(super) fn restricted_around(&self, path: &Path) -> bool {
        around(path).any(|around| self.restricted_paths.contains(around))
    }

    /// Whether a record whose bytes are, or hold, restricted data lies
    /// inside `path`, not at it: what is at `path` holds it.
    pub(super) fn holds_restricted(&self, path: &Path) -> bool {
        first_inside(&self.holding_paths, path, false)
    }

    /// Whether the bytes of a record at `path` (a directory when `dir`) are,
    /// or hold, restricted data by where it lies, its own bytes and metadata
    /// aside: inside a record whose bytes are restricted data whole, around
    /// one whose bytes hold it, or a directory at its path. The rule a record
    /// the registry does not hold is judged by.
    pub(super) fn path_holds_restricted(&self, path: &Path, dir: bool) -> bool {
        self.restricted_around(path)
            || self.holds_restricted(path)
            || (dir && self.holding_paths.contains(path))
    }

    /// The records whose path lies inside `dir`.
    pub(super) fn records_inside<'s>(
        &'s self,
        dir: &'s Path,
    ) -> impl Iterator<Item = &'s RegistryRecord> + 's {
        self.records.iter().filter(move |r| r.path.starts_with(dir))
    }

    /// Every restricted record's bytes: restricted bytes or a restricted
    /// binding.
    pub(super) fn withheld_shas(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .records
            .iter()
            .filter(|r| r.bytes_restricted)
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

    /// The registered hashes that start with the lowercase hex `prefix`.
    pub(super) fn hashes_with_prefix(&self, prefix: &str) -> Vec<String> {
        self.tenants
            .keys()
            .filter(|hash| hash.starts_with(prefix))
            .cloned()
            .collect()
    }
}

/// The paths around `path`: each ancestor but itself, and the empty path,
/// which every other path starts with.
fn around(path: &Path) -> impl Iterator<Item = &Path> {
    let empty = Path::new("");
    path.ancestors()
        .skip(1)
        .chain((path != empty).then_some(empty))
}

/// Whether a path of `set` lies inside `path`, or at it too when `at`:
/// paths are ordered component by component, so those that start with
/// `path` follow it, together.
fn first_inside(set: &BTreeSet<PathBuf>, path: &Path, at: bool) -> bool {
    let from = if at {
        Bound::Included(path)
    } else {
        Bound::Excluded(path)
    };
    set.range::<Path, _>((from, Bound::Unbounded))
        .next()
        .is_some_and(|first| first.starts_with(path))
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
