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
    /// `source_path` as registered, `.` and `..` folded away.
    pub(super) given: PathBuf,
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
    /// Each `dataset://<name>@<version>` binding by `(tenant, name,
    /// version)`: the bytes it pins and the id of their record.
    bindings: HashMap<(String, String, String), (String, String)>,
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
                let given = lexical;
                for at in [given.clone(), path.clone(), read] {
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
                    given,
                });
            }
            snap.judge_bytes();
        }
        snap.index_phrases();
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
        // Each by its path canonical and as registered: a read that names
        // the registered path is judged by it when the two differ.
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

    /// Whether a path read, given in each of its `forms` (as written, and
    /// with the symlinks of its longest existing ancestor resolved), reads
    /// restricted data by the path rule ([`restricted_near`](Self::restricted_near)).
    /// A read may run on past its path into the rest of its argument
    /// (`/srv/EEG Exports/rec.edf --epochs 3`), so each prefix of its text
    /// that ends before a delimiter is a path it may name too
    /// ([`text_prefixes`]).
    pub(super) fn read_restricted_near(&self, forms: &[PathBuf]) -> bool {
        forms.iter().any(|form| {
            self.restricted_near(form) || text_prefixes(form).any(|at| self.restricted_near(at))
        })
    }

    /// Whether a relative path `rel` reads restricted data wherever the
    /// folder it is relative to is: a record whose path, as registered or
    /// canonical, holds it as two or more whole components
    /// ([`relative_names`]), and whose bytes are, or hold, restricted data
    /// when `rel` names it or a folder it lies in, or are restricted data
    /// whole when `rel` lies inside it (the path rule of
    /// [`restricted_near`](Self::restricted_near)). `ward/rec.edf` names
    /// `/srv/ward/rec.edf` and a file in the folder `/srv/site/ward`, and
    /// the folder `site/ward` names `/srv/site/ward/rec.edf`.
    pub(super) fn relative_restricted(&self, rel: &str) -> bool {
        self.records.iter().any(|r| {
            [&r.path, &r.given].into_iter().any(|at| {
                match relative_names(rel.as_bytes(), at.as_os_str().as_encoded_bytes()) {
                    Some(Named::AtOrAround) => r.bytes_restricted,
                    Some(Named::Inside) => self.restricted_paths.contains(at.as_path()),
                    None => false,
                }
            })
        })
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

/// The prefixes of the path text `path` that end where a path may end,
/// before a delimiter ([`crate::lineage_db::bridge::ends_path_byte`]): the
/// paths a read whose text runs on past its path into the rest of its
/// argument may name. The root alone names nothing; a path that is not text
/// has none.
fn text_prefixes(path: &Path) -> impl Iterator<Item = &Path> {
    let text = path.to_str().unwrap_or_default();
    text.bytes()
        .enumerate()
        .skip(2)
        .filter(|&(_, b)| crate::lineage_db::bridge::ends_path_byte(b))
        .map(move |(at, _)| Path::new(&text[..at]))
}

/// How a relative path names a registered path ([`relative_names`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Named {
    /// The registered path, or a folder it lies in.
    AtOrAround,
    /// A path inside the registered path.
    Inside,
}

/// How the relative path text `rel` (it may run on past its path into the
/// rest of its argument) names the registered path `record` wherever the
/// folder it is relative to is: from the start of one of `record`'s
/// components, `record` goes on as `rel` does, over two or more whole
/// components, until one of them ends. Either `rel` holds the rest of
/// `record` (`record` is what `rel` names, [`Named::AtOrAround`], when `rel`
/// ends there, or goes on with a delimiter or only `/`; or a folder it lies
/// in, [`Named::Inside`], when `rel` goes on with `/` and more), or `rel`
/// ends, or reaches a delimiter, where `record` goes on with `/` (`rel` names
/// a folder `record` lies in, [`Named::AtOrAround`]). One component alone
/// (`rec.edf`, `ward`) would name every file or folder of that name
/// anywhere. Named both ways, it is [`Named::AtOrAround`].
pub(super) fn relative_names(rel: &[u8], record: &[u8]) -> Option<Named> {
    let ends = |text: &[u8], at: usize| {
        text.get(at)
            .is_none_or(|&b| crate::lineage_db::bridge::ends_path_byte(b))
    };
    let components = |text: &[u8]| text.split(|&b| b == b'/').filter(|c| !c.is_empty()).count();
    let mut named = None;
    for tail in record
        .iter()
        .enumerate()
        .filter(|&(_, &b)| b == b'/')
        .map(|(i, _)| &record[i + 1..])
    {
        let shared = rel.iter().zip(tail).take_while(|(a, b)| a == b).count();
        let how = if shared == tail.len() {
            let past = shared + rel[shared..].iter().take_while(|&&b| b == b'/').count();
            (components(tail) >= 2 && (ends(rel, shared) || rel[shared] == b'/')).then_some(
                if ends(rel, past) {
                    Named::AtOrAround
                } else {
                    Named::Inside
                },
            )
        } else {
            (shared > 0
                && ends(rel, shared)
                && (tail[shared] == b'/' || tail[shared - 1] == b'/')
                && components(&rel[..shared]) >= 2)
                .then_some(Named::AtOrAround)
        };
        match how {
            Some(Named::AtOrAround) => return how,
            Some(Named::Inside) => named = how,
            None => {}
        }
    }
    named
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
