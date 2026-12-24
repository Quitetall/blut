// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The catalog an export shows (`dataset catalog search --cloud`,
//! docs/EXPORT_BOUNDARY.md §8): one entry per registry record the boundary
//! allows, each with every field of its local catalog entry
//! (`crate::catalog::CatalogEntry`), `clinical: false` included.
//!
//! An entry's words (name, version, kind, modality, dtype, the producing
//! stage) are those its admitted record and artifact rows recorded; its
//! hash, consumers and producer are admitted. A record whose own name, kind
//! or hash cannot be shown is left out. A withheld sibling version, or
//! another record declaring the same source, changes nothing in an entry:
//! nothing is matched against text.

use std::collections::BTreeSet;

use blut_types::cloud::{Classified, Measure};
use serde::Serialize;

use super::{Judge, Produced, Recorded, Term};
use crate::catalog::CatalogQuery;
use crate::datasets_db::DatasetRecord;
use crate::error::Result;
use crate::export::admit::Admissible;
use crate::export::token::{Hash, Open};
use crate::export::{Subject, refused};

/// A catalog entry an export shows.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct CatalogEntry {
    /// The record's name, before any `@`.
    pub name: Term,
    /// Its version: after the `@`, or its metadata's `version`.
    pub version: Option<Term>,
    /// Its kind.
    pub kind: Term,
    /// Its bytes' SHA-256.
    pub hash: Open<Hash>,
    /// Its schema.
    pub schema: Schema,
    /// Whether its metadata marks it clinical: always `false` in an export,
    /// which shows no clinical record.
    pub clinical: Measure<bool>,
    /// The stage that produced the newest admitted artifact holding its
    /// bytes.
    pub produced_by: Option<Term>,
    /// The admitted consumers of the admitted artifacts holding its bytes.
    pub consumers: Vec<Open<Hash>>,
    /// When it was registered, in Unix seconds.
    pub ingest_unix: Measure<i64>,
}

/// A record's schema (`crate::catalog::Schema`).
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
pub struct Schema {
    /// Its modality.
    pub modality: Option<Term>,
    /// Its sample rate, in Hz.
    pub fs: Option<Measure<f64>>,
    /// Its channel count.
    pub channels: Option<Measure<i64>>,
    /// Its sample type.
    pub dtype: Option<Term>,
}

/// An entry and the record it projects: a caller matches a query against
/// the entry ([`Projected::matches`]) and reads the record's tags by its
/// full name.
#[derive(Clone, Debug)]
pub struct Projected {
    /// The record.
    pub record: DatasetRecord,
    /// Its entry.
    pub entry: CatalogEntry,
}

impl Projected {
    /// Whether the shown entry, with its record's `tags`, satisfies every
    /// term of `query` ([`CatalogQuery::matches`], over what is shown only).
    pub fn matches(&self, query: &CatalogQuery, tags: &[String]) -> bool {
        let e = &self.entry;
        if let Some(m) = &query.modality
            && e.schema
                .modality
                .as_ref()
                .map(|t| t.as_str().to_lowercase())
                .as_deref()
                != Some(m.as_str())
        {
            return false;
        }
        if let Some(f) = query.fs
            && e.schema.fs.map(|fs| fs.get().to_bits()) != Some(f.to_bits())
        {
            return false;
        }
        if let Some(k) = &query.kind
            && e.kind.as_str() != k
        {
            return false;
        }
        if let Some(h) = &query.hash
            && !e.hash.as_str().to_lowercase().starts_with(h)
        {
            return false;
        }
        if let Some(t) = &query.tag
            && !tags.iter().any(|x| x == t)
        {
            return false;
        }
        true
    }
}

/// A registry record: about itself.
struct Held {
    record: DatasetRecord,
    /// `(name, version)`: the name before `@`, the version after it or in
    /// the metadata.
    name: (String, Option<String>),
    schema: crate::catalog::Schema,
    clinical: bool,
}

impl Admissible for Held {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Dataset(&self.record)]
    }
}

impl Held {
    fn of(record: DatasetRecord) -> Self {
        let meta: serde_json::Value = record
            .metadata
            .as_deref()
            .and_then(|m| serde_json::from_str(m).ok())
            .unwrap_or(serde_json::Value::Null);
        let name = match record.name.split_once('@') {
            Some((n, v)) => (n.to_string(), Some(v.to_string())),
            None => (
                record.name.clone(),
                meta.get("version")
                    .and_then(|x| x.as_str())
                    .map(String::from),
            ),
        };
        Self {
            schema: crate::catalog::Schema::from_metadata(record.metadata.as_deref()),
            clinical: crate::dataset_registry::metadata_restricted(record.metadata.as_deref()),
            name,
            record,
        }
    }

    /// The words the record recorded.
    fn words(row: &Self) -> Vec<&str> {
        let mut out = vec![row.name.0.as_str(), row.record.kind.as_str()];
        out.extend(row.name.1.as_deref());
        out.extend(row.schema.modality.as_deref());
        out.extend(row.schema.dtype.as_deref());
        out
    }
}

/// The entry of `record`, when the boundary allows it and its name, kind
/// and hash can be shown.
pub fn project<J: Judge>(judge: &J, record: &DatasetRecord) -> Result<Option<CatalogEntry>> {
    let Some(hash) = judge.admit_hash(&record.sha256)? else {
        return Ok(None);
    };
    let Some(row) = judge.admit(Held::of(record.clone()))? else {
        return Ok(None);
    };
    let words = Recorded::of(&row, Held::words);
    let held = row.row();
    let (Some(name), Some(kind)) = (words.label(&held.name.0), words.label(&held.record.kind))
    else {
        return Ok(None);
    };
    let (produced_by, consumers) = neighbourhood(judge, record)?;
    Ok(Some(CatalogEntry {
        name,
        version: held.name.1.as_deref().and_then(|v| words.label(v)),
        kind,
        hash,
        schema: Schema {
            modality: held.schema.modality.as_deref().and_then(|m| words.label(m)),
            fs: held
                .schema
                .fs
                .map(|_| row.measure(|h| h.schema.fs.unwrap_or(0.0))),
            channels: held
                .schema
                .channels
                .map(|_| row.measure(|h| h.schema.channels.unwrap_or(0))),
            dtype: held.schema.dtype.as_deref().and_then(|d| words.label(d)),
        },
        clinical: row.measure(|h| h.clinical),
        produced_by,
        consumers,
        ingest_unix: row.measure(|h| h.record.created_at),
    }))
}

/// The stage that produced the newest admitted artifact holding `record`'s
/// bytes, and the admitted consumers of every admitted such artifact.
fn neighbourhood<J: Judge>(
    judge: &J,
    record: &DatasetRecord,
) -> Result<(Option<Term>, Vec<Open<Hash>>)> {
    let db = judge.lineage();
    let mut produced_by: Option<(i64, Option<Term>)> = None;
    let mut consumers: BTreeSet<Open<Hash>> = BTreeSet::new();
    for holder in judge.content_ids_of(record)? {
        if judge.admit_hash(&holder)?.is_none() {
            continue;
        }
        for artifact in db.artifact_rows(&holder).map_err(refused)? {
            let at = artifact.produced_unix.unwrap_or(0);
            if produced_by.as_ref().is_some_and(|(t, _)| at <= *t) {
                continue;
            }
            let Some((row, _)) = Produced::admitted(judge, artifact)? else {
                continue;
            };
            let words = Recorded::of(&row, Produced::words);
            produced_by = Some((at, words.label(&row.row().0.stage_name)));
        }
        for consumer in db.consumers_of(&holder).map_err(refused)? {
            if let Some(open) = judge.admit_hash(&consumer)? {
                consumers.insert(open);
            }
        }
    }
    Ok((
        produced_by.and_then(|(_, stage)| stage),
        consumers.into_iter().collect(),
    ))
}

/// Every entry an export shows, in the registry's order.
pub fn entries<J: Judge>(judge: &J) -> Result<Vec<Projected>> {
    let mut out = Vec::new();
    for record in judge.records() {
        if let Some(entry) = project(judge, &record)? {
            out.push(Projected { record, entry });
        }
    }
    Ok(out)
}
