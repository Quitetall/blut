// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The registries the allow predicate reads, loaded once per boundary,
//! read-only (docs/EXPORT_BOUNDARY.md §6.1): the dataset registry with its
//! bindings, open roots and stat cache, and the model registry.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Bound;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, params};

use crate::custody::StatIdentity;
use crate::datasets_db::DatasetRecord;
use crate::error::{Result, TrainError};

/// One record of the dataset registry, as the predicate judges it.
pub(super) struct RegistryRecord {
    pub(super) record: DatasetRecord,
    /// Its metadata makes it restricted under the one classifier, or cannot
    /// be read (fail closed).
    pub(super) restricted: bool,
    /// Its bytes are restricted data whole (`RegistrySnapshot::judge_bytes`):
    /// what lies inside it is part of them.
    pub(super) whole: bool,
    /// Its bytes are, or hold, restricted data: `whole`, or it holds such a
    /// record inside it, or is a directory at one, or is its bytes.
    pub(super) bytes_restricted: bool,
    /// `source_path`, canonical when it exists.
    pub(super) path: PathBuf,
    /// `path` is a directory.
    pub(super) dir: bool,
    /// `source_path` as registered.
    pub(super) given: PathBuf,
}

/// How a spelling names a registry record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Naming {
    /// A spelling another record may share: the name before `@`, a declared
    /// source id, the base name of its path.
    Alias,
    /// The record's own name, id or path.
    Identity,
}

/// The dataset registry: every record, binding and open root.
#[derive(Default)]
pub(super) struct RegistrySnapshot {
    /// A registry file exists.
    pub(super) present: bool,
    pub(super) records: Vec<RegistryRecord>,
    by_sha: HashMap<String, Vec<usize>>,
    /// Every SHA-256 a record or a binding holds, sorted, for a prefix.
    shas: BTreeSet<String>,
    /// Whether each binding of some bytes is restricted, re-derived now
    /// from its tenant and its record's current metadata (X4, X15).
    pins: HashMap<String, Vec<bool>>,
    /// Each `dataset://<name>@<version>` binding by `(tenant, name,
    /// version)`: the bytes it pins and the id of their record.
    bindings: HashMap<(String, String, String), (String, String)>,
    by_id: HashMap<String, usize>,
    /// Each record by every spelling that names it in running text
    /// ([`crate::custody::record_spellings`]), folded ([`fold`]).
    spelled: HashMap<String, Vec<(usize, Naming)>>,
    /// Each record by its path, as registered and canonical, in path order:
    /// the paths inside one sort together, right after it.
    by_path: BTreeMap<PathBuf, Vec<usize>>,
    /// The paths of the records whose bytes are restricted data whole.
    restricted_paths: BTreeSet<PathBuf>,
    /// The paths of the records whose bytes are, or hold, restricted data.
    holding_paths: BTreeSet<PathBuf>,
    /// The owner's open roots (`blut export open-root`): paths, canonical
    /// when they exist, and URL prefixes.
    pub(super) roots: Vec<PathBuf>,
    pub(super) urls: Vec<String>,
    /// The owner's `judged_env` list (§5.5).
    pub(super) judged_env: BTreeSet<String>,
    /// The stat identity each file record's bytes were registered with.
    stat: HashMap<String, StatIdentity>,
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
            snap.load_records(&conn)?;
        }
        if table_exists(&conn, "dataset_refs")? {
            snap.load_bindings(&conn)?;
        }
        if table_exists(&conn, "open_roots")? {
            let mut stmt = conn
                .prepare("SELECT kind, value FROM open_roots ORDER BY kind, value")
                .map_err(|e| TrainError::other(format!("open roots prepare: {e}")))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })
                .map_err(|e| TrainError::other(format!("open roots query: {e}")))?;
            for row in rows {
                let (kind, value) =
                    row.map_err(|e| TrainError::other(format!("open roots row: {e}")))?;
                match kind.as_str() {
                    "path" => snap.roots.push(canonical(Path::new(&value))),
                    _ => snap.urls.push(value),
                }
            }
        }
        if table_exists(&conn, "judged_env")? {
            let mut stmt = conn
                .prepare("SELECT name FROM judged_env")
                .map_err(|e| TrainError::other(format!("judged_env prepare: {e}")))?;
            let names = stmt
                .query_map([], |row| row.get::<_, String>(0))
                .map_err(|e| TrainError::other(format!("judged_env query: {e}")))?;
            for name in names {
                snap.judged_env
                    .insert(name.map_err(|e| TrainError::other(format!("judged_env row: {e}")))?);
            }
        }
        if table_exists(&conn, "dataset_stat")? {
            let mut stmt = conn
                .prepare("SELECT sha256, dev, ino, size, mtime_ns FROM dataset_stat")
                .map_err(|e| TrainError::other(format!("stat cache prepare: {e}")))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        StatIdentity {
                            dev: row.get::<_, i64>(1)? as u64,
                            ino: row.get::<_, i64>(2)? as u64,
                            size: row.get::<_, i64>(3)? as u64,
                            mtime_ns: row.get(4)?,
                        },
                    ))
                })
                .map_err(|e| TrainError::other(format!("stat cache query: {e}")))?;
            for row in rows {
                let (sha, stat) =
                    row.map_err(|e| TrainError::other(format!("stat cache row: {e}")))?;
                snap.stat.insert(sha.to_ascii_lowercase(), stat);
            }
        }
        Ok(snap)
    }

    fn load_records(&mut self, conn: &Connection) -> Result<()> {
        let mut stmt = conn
            .prepare(
                "SELECT id, name, kind, source_path, sha256, n_examples, n_tokens, created_at,
                        metadata
                 FROM datasets ORDER BY created_at ASC, name ASC",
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
            let given = record.source_path.clone();
            let index = self.records.len();
            let sha = record.sha256.to_ascii_lowercase();
            self.by_sha.entry(sha.clone()).or_default().push(index);
            self.shas.insert(sha);
            self.by_id.entry(record.id.clone()).or_insert(index);
            for spelling in crate::custody::record_spellings(&record) {
                let naming = if spelling == record.name || spelling == record.id {
                    Naming::Identity
                } else {
                    Naming::Alias
                };
                let slot = self.spelled.entry(fold(&spelling)).or_default();
                match slot.iter_mut().find(|(i, _)| *i == index) {
                    Some((_, was)) => *was = (*was).max(naming),
                    None => slot.push((index, naming)),
                }
            }
            for at in [given.clone(), path.clone()] {
                let slot = self.by_path.entry(at).or_default();
                if !slot.contains(&index) {
                    slot.push(index);
                }
            }
            let dir = path.is_dir();
            self.records.push(RegistryRecord {
                record,
                restricted,
                whole: false,
                bytes_restricted: false,
                path,
                dir,
                given,
            });
        }
        self.judge_bytes();
        Ok(())
    }

    fn load_bindings(&mut self, conn: &Connection) -> Result<()> {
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
            // The stored bit is not trusted alone: the tenant and the pinned
            // record's metadata as they are now re-derive it, and a pin
            // whose record is gone cannot be classified.
            let metadata_restricted = match self.by_id.get(&dataset_id) {
                Some(&i) => self.records[i].restricted,
                None => true,
            };
            let restricted =
                clinical || !super::judge::tenant_label_internal(&tenant) || metadata_restricted;
            self.bindings
                .insert((tenant, name, version), (sha.clone(), dataset_id));
            self.pins.entry(sha.clone()).or_default().push(restricted);
            self.shas.insert(sha);
        }
        Ok(())
    }

    /// The index of `record` in the snapshot: the record with its id and
    /// name.
    pub(super) fn index_of(&self, record: &DatasetRecord) -> Option<usize> {
        self.by_id
            .get(&record.id)
            .copied()
            .filter(|&i| self.records[i].record.name == record.name)
    }

    /// The record with the id `id`.
    pub(super) fn by_id(&self, id: &str) -> Option<usize> {
        self.by_id.get(id).copied()
    }

    /// The records a whole string names: a spelling (any case), or a path
    /// as registered or canonical.
    pub(super) fn records_named(&self, text: &str) -> Vec<(usize, Naming)> {
        let mut out = self.spelled.get(&fold(text)).cloned().unwrap_or_default();
        for &index in self.records_at(Path::new(text)) {
            match out.iter_mut().find(|(i, _)| *i == index) {
                Some((_, was)) => *was = Naming::Identity,
                None => out.push((index, Naming::Identity)),
            }
        }
        out
    }

    /// Every span of `text` that names a record by a spelling, matched
    /// without case at word boundaries (§3.3 item 5): `(start, end, index)`.
    pub(super) fn names_in(&self, text: &str) -> Vec<(usize, usize, usize)> {
        let (folded, starts) = fold_mapped(text);
        let mut out = Vec::new();
        for (spelling, records) in &self.spelled {
            if spelling.is_empty() {
                continue;
            }
            for (at, _) in folded.match_indices(spelling.as_str()) {
                let end = at + spelling.len();
                let (Some(&start), Some(&stop)) = (starts.get(&at), starts.get(&end)) else {
                    continue;
                };
                if !word_boundary(text, start, true) || !word_boundary(text, stop, false) {
                    continue;
                }
                out.extend(records.iter().map(|&(index, _)| (start, stop, index)));
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The records whose path is exactly `path`.
    pub(super) fn records_at(&self, path: &Path) -> &[usize] {
        self.by_path.get(path).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The records whose path lies inside `path`, not at it.
    pub(super) fn records_inside<'s>(&'s self, path: &'s Path) -> impl Iterator<Item = usize> + 's {
        self.by_path
            .range::<Path, _>((Bound::Excluded(path), Bound::Unbounded))
            .take_while(move |(inside, _)| inside.starts_with(path))
            .flat_map(|(_, indices)| indices.iter().copied())
    }

    /// The records whose path lies around `path`: an ancestor of it.
    pub(super) fn records_around<'s>(&'s self, path: &'s Path) -> impl Iterator<Item = usize> + 's {
        around(path).flat_map(|at| self.records_at(at).iter().copied())
    }

    /// The records holding the bytes `sha256` (any case).
    pub(super) fn records_with_sha(&self, sha256: &str) -> impl Iterator<Item = &RegistryRecord> {
        self.indices_with_sha(sha256).map(|i| &self.records[i])
    }

    /// The indices of the records holding the bytes `sha256` (any case).
    pub(super) fn indices_with_sha(&self, sha256: &str) -> impl Iterator<Item = usize> + '_ {
        self.by_sha
            .get(&sha256.to_ascii_lowercase())
            .into_iter()
            .flatten()
            .copied()
    }

    /// Every SHA-256 a record or a binding holds that begins with the
    /// lowercase hex `prefix`.
    pub(super) fn shas_with_prefix(&self, prefix: &str) -> Vec<String> {
        self.shas
            .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
            .take_while(|sha| sha.starts_with(prefix))
            .cloned()
            .collect()
    }

    /// Whether a record holding the bytes `sha256` is restricted data whole.
    pub(super) fn whole_restricted(&self, sha256: &str) -> bool {
        self.records_with_sha(sha256).any(|r| r.whole)
    }

    /// Whether a binding of the bytes `sha256` is restricted.
    pub(super) fn pin_restricted(&self, sha256: &str) -> bool {
        self.pins
            .get(&sha256.to_ascii_lowercase())
            .is_some_and(|pins| pins.iter().any(|&restricted| restricted))
    }

    /// The stat identity the file bytes `sha256` were registered with.
    pub(super) fn stat_of(&self, sha256: &str) -> Option<StatIdentity> {
        self.stat.get(&sha256.to_ascii_lowercase()).copied()
    }

    /// Which records' bytes are, or hold, restricted data, by the path rule
    /// and by their bytes: `restricted_paths`, `holding_paths` and each
    /// record's `whole` and `bytes_restricted`.
    ///
    /// Restricted data whole: a record with restricted metadata, a record
    /// inside one whose bytes are, a directory at its path (the same
    /// directory), and a record of the same bytes under another name or
    /// path. Holding it: each of those, a record around one that holds it
    /// (an open directory that holds a clinical record), a directory at its
    /// path, and a record of the same bytes. A file at the path of a
    /// restricted record is another version of what is there: its own bytes.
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
                restricted_paths.insert(record.given.clone());
            }
            if holding[index] {
                holding_paths.insert(record.path.clone());
                holding_paths.insert(record.given.clone());
            }
        }
        self.restricted_paths = restricted_paths;
        self.holding_paths = holding_paths;
        for ((record, whole), holding) in self.records.iter_mut().zip(whole).zip(holding) {
            record.whole = whole;
            record.bytes_restricted = holding;
        }
    }

    /// Whether reading `path` reads restricted data by the registry alone
    /// (path components compared): a record whose bytes are, or hold,
    /// restricted data lies at or inside it, or one whose bytes are
    /// restricted data whole lies around it.
    pub(super) fn restricted_near(&self, path: &Path) -> bool {
        self.restricted_around(path) || at_or_inside(&self.holding_paths, path)
    }

    /// Whether `path` lies inside a record whose bytes are restricted data
    /// whole, not at it.
    pub(super) fn restricted_around(&self, path: &Path) -> bool {
        around(path).any(|around| self.restricted_paths.contains(around))
    }

    /// What `dataset://<name>@<version>` names in `tenant`: the bytes it
    /// pins and their record's index, when the binding exists.
    pub(super) fn binding(
        &self,
        tenant: &str,
        name: &str,
        version: &str,
    ) -> Option<(&str, Option<usize>)> {
        let (sha, id) =
            self.bindings
                .get(&(tenant.to_string(), name.to_string(), version.to_string()))?;
        Some((sha, self.by_id.get(id).copied()))
    }

    /// Every binding name in `tenant`, as `name@version`.
    pub(super) fn binding_names(&self, tenant: &str) -> impl Iterator<Item = String> + '_ {
        let tenant = tenant.to_string();
        self.bindings
            .keys()
            .filter(move |(t, _, _)| *t == tenant)
            .map(|(_, name, version)| format!("{name}@{version}"))
    }
}

/// The model registry's tenant of each model hash, and its pointers.
#[derive(Default)]
pub(super) struct ModelSnapshot {
    tenants: BTreeMap<String, Vec<String>>,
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

    /// Every pointer name in `tenant`, as `name@alias`.
    pub(super) fn pointer_names(&self, tenant: &str) -> impl Iterator<Item = String> + '_ {
        let tenant = tenant.to_string();
        self.pointers
            .keys()
            .filter(move |(t, _, _)| *t == tenant)
            .map(|(_, name, alias)| format!("{name}@{alias}"))
    }

    /// The tenants `hash` is registered under (any case, with or without
    /// `sha256:`).
    pub(super) fn tenants_of(&self, hash: &str) -> &[String] {
        self.tenants
            .get(&super::judge::normal_hash(hash))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// The registered hashes that begin with the lowercase hex `prefix`.
    pub(super) fn hashes_with_prefix(&self, prefix: &str) -> Vec<String> {
        self.tenants
            .range::<str, _>((Bound::Included(prefix), Bound::Unbounded))
            .take_while(|(hash, _)| hash.starts_with(prefix))
            .map(|(hash, _)| hash.clone())
            .collect()
    }
}

/// `text` folded for a match without case: lowercase, `ß` as `ss`.
pub(super) fn fold(text: &str) -> String {
    fold_mapped(text).0
}

/// `text` folded ([`fold`]), with the byte offset in `text` of each byte
/// boundary of the folded text that begins a character of `text` (and its
/// end); a byte inside a character's folding maps to none.
fn fold_mapped(text: &str) -> (String, HashMap<usize, usize>) {
    let mut folded = String::with_capacity(text.len());
    let mut starts = HashMap::with_capacity(text.len() + 1);
    for (at, c) in text.char_indices() {
        starts.insert(folded.len(), at);
        if c == 'ß' || c == 'ẞ' {
            folded.push_str("ss");
        } else {
            folded.extend(c.to_lowercase());
        }
    }
    starts.insert(folded.len(), text.len());
    (folded, starts)
}

/// Whether `text` spells `spelling`, without case, at word boundaries: the
/// rule [`RegistrySnapshot::names_in`] matches by.
pub(crate) fn spelled_in(text: &str, spelling: &str) -> bool {
    let spelling = fold(spelling);
    if spelling.is_empty() {
        return false;
    }
    let (folded, starts) = fold_mapped(text);
    folded.match_indices(spelling.as_str()).any(|(at, _)| {
        match (starts.get(&at), starts.get(&(at + spelling.len()))) {
            (Some(&start), Some(&stop)) => {
                word_boundary(text, start, true) && word_boundary(text, stop, false)
            }
            _ => false,
        }
    })
}

/// Whether byte `at` of `text` is a word boundary on the side a match
/// begins (`start`) or ends: the match's own character there is not a
/// letter or digit, or the one beyond it is not.
fn word_boundary(text: &str, at: usize, start: bool) -> bool {
    let word = |c: char| c.is_alphanumeric();
    let (inner, outer) = if start {
        (text[at..].chars().next(), text[..at].chars().next_back())
    } else {
        (text[..at].chars().next_back(), text[at..].chars().next())
    };
    !inner.is_some_and(word) || !outer.is_some_and(word)
}

/// The paths around `path`: each ancestor but itself, and the empty path,
/// which every other path starts with.
pub(super) fn around(path: &Path) -> impl Iterator<Item = &Path> {
    let empty = Path::new("");
    path.ancestors()
        .skip(1)
        .chain((path != empty).then_some(empty))
}

/// Whether a path of `set` lies at or inside `path`.
fn at_or_inside(set: &BTreeSet<PathBuf>, path: &Path) -> bool {
    set.range::<Path, _>((Bound::Included(path), Bound::Unbounded))
        .next()
        .is_some_and(|first| first.starts_with(path))
}

/// `path` canonical: resolved when it exists; when it does not, its
/// deepest existing ancestor resolved, with the rest as given, so a record
/// registered through a symlinked folder before its own folder exists is
/// found at its real path. A relative path, or a rest that names `.` or
/// `..`, stays as given.
pub(super) fn canonical(path: &Path) -> PathBuf {
    if let Ok(real) = std::fs::canonicalize(path) {
        return real;
    }
    if !path.is_absolute() {
        return path.to_path_buf();
    }
    for ancestor in path.ancestors().skip(1) {
        let Ok(real) = std::fs::canonicalize(ancestor) else {
            continue;
        };
        return match path.strip_prefix(ancestor) {
            Ok(rest)
                if rest
                    .components()
                    .all(|c| matches!(c, std::path::Component::Normal(_))) =>
            {
                real.join(rest)
            }
            _ => path.to_path_buf(),
        };
    }
    path.to_path_buf()
}

fn table_exists(conn: &Connection, table: &str) -> Result<bool> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
        params![table],
        |row| row.get(0),
    )
    .map_err(|e| TrainError::other(format!("look up table {table}: {e}")))
}
