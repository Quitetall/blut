// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export views, typed (docs/EXPORT_BOUNDARY.md §7, §8): the lineage
//! graph, the trace, the model card, the run diff, the catalog and an Open
//! run's arguments.
//!
//! Each view has one builder here, which the CLI, the web sidecar and the
//! experiment views share. A builder reads the local data with the
//! unfiltered walkers of the lineage index and the registry, and asks the
//! boundary ([`Judge`]) to admit each id, row and number it would show. What
//! it returns is a [`Classified`] type made only of admitted ids
//! ([`Open`]), code words, names a grammar admits, measures and aggregates
//! of admitted rows, digests and fixed text. Nothing is scrubbed after the
//! fact: what is not admitted is not built.
//!
//! - A walk (graph, trace) ends at the first hop the boundary withholds,
//!   and draws no placeholder for it.
//! - A card is built from admitted content and the licences of allowed
//!   records, then hashed once, on the shape that is emitted, in the local
//!   card's hash domain ([`card`]).
//! - Unknown and withheld answer alike: [`Found::NotFound`].

pub mod args;
pub mod card;
pub mod catalog;
pub mod diff;
pub mod graph;
pub mod trace;
pub mod vocab;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

use blut_types::cloud::{Admitted, Classified, Fingerprinted, Label};
use serde::Serialize;

use super::admit::Admissible;
use super::token::{self, Open};
use super::{ExportBoundary, Found, Subject, refused};
use crate::datasets_db::DatasetRecord;
use crate::error::Result;
use crate::lineage_db::{ArtifactRow, LineageDb, RunRow};

pub use args::CloudArgs;
pub use card::{Card, exported_card_hash};
pub use catalog::CatalogEntry;
pub use diff::Diff;
pub use graph::Graph;
pub use trace::Trace;
pub use vocab::{Recorded, RunTokens};

/// A word an admitted row recorded: a stage, kind, recipe or outcome, a
/// record's name, version, kind, modality or dtype ([`Recorded`]).
pub type Term = Label<Recorded>;

/// What a builder asks of the boundary: its admissions, and the stores it
/// reads (docs/EXPORT_BOUNDARY.md §6.1). [`ExportBoundary`] is the one
/// implementation that ships; the tests' fake boundary withholds chosen
/// subjects.
pub trait Judge {
    /// The lineage index the boundary judges.
    fn lineage(&self) -> &LineageDb;
    /// The job `job`, when an export may name it.
    fn admit_job(&self, job: &str) -> Result<Option<Open<token::Job>>>;
    /// The hash `hash`, when an export may name it.
    fn admit_hash(&self, hash: &str) -> Result<Option<Open<token::Hash>>>;
    /// The registry record `record`, when an export may name it.
    fn admit_record(&self, record: &DatasetRecord) -> Result<Option<Open<token::Record>>>;
    /// The model `hash` registered under `tenant`, when an export may name
    /// it.
    fn admit_model(&self, tenant: &str, hash: &str) -> Result<Option<Open<token::Model>>>;
    /// The tenant label `label`, when it may leave the box.
    fn admit_tenant(&self, label: &str) -> Option<Open<token::Tenant>>;
    /// The experiment `name` of `tenant`, when an export may name it.
    fn admit_experiment(&self, tenant: &str, name: &str) -> Option<Open<token::Experiment>>;
    /// The path `path`, when an export may name it.
    fn admit_path(&self, path: &Path) -> Result<Option<Open<token::Path>>>;
    /// `row`, when an export may name every subject it is about.
    fn admit<R: Admissible>(&self, row: R) -> Result<Option<Admitted<R>>>;
    /// Every record of the registry, newest first, judged or not: what a
    /// builder asks the boundary about.
    fn records(&self) -> Vec<DatasetRecord>;
    /// The registry records that hold the bytes of the content id `hash`.
    fn records_of_content(&self, hash: &str) -> Result<Vec<DatasetRecord>>;
    /// The content ids whose files or artifact directory hold `record`'s
    /// bytes.
    fn content_ids_of(&self, record: &DatasetRecord) -> Result<Vec<String>>;
    /// The job directory of `job`, when it has one here.
    fn job_dir(&self, job: &str) -> Option<PathBuf>;
    /// Whether `prefix` (lowercase hex) begins a hash any store holds,
    /// admitted or not: the index's content ids and digests
    /// (`LineageDb::names_hash_prefix`), the registry's records and pins,
    /// and the model registry's checkpoints. A token that does is withheld
    /// (§7.2).
    fn names_a_hash(&self, prefix: &str) -> Result<bool>;
}

/// The job `job`, when an export may name it and its run is not hidden
/// ([`args::hidden`]: the index's arguments are none of its custody
/// inputs). Every view that names a job, or shows a row drawn from one,
/// asks this first, so a hidden run is in none of them.
pub(crate) fn admit_run<J: Judge>(judge: &J, job: &str) -> Result<Option<Open<token::Job>>> {
    let Some(open) = judge.admit_job(job)? else {
        return Ok(None);
    };
    if args::hidden(judge, job)? {
        return Ok(None);
    }
    Ok(Some(open))
}

impl Judge for ExportBoundary<'_> {
    fn lineage(&self) -> &LineageDb {
        self.lineage
    }

    fn admit_job(&self, job: &str) -> Result<Option<Open<token::Job>>> {
        ExportBoundary::admit_job(self, job)
    }

    fn admit_hash(&self, hash: &str) -> Result<Option<Open<token::Hash>>> {
        ExportBoundary::admit_hash(self, hash)
    }

    fn admit_record(&self, record: &DatasetRecord) -> Result<Option<Open<token::Record>>> {
        ExportBoundary::admit_record(self, record)
    }

    fn admit_model(&self, tenant: &str, hash: &str) -> Result<Option<Open<token::Model>>> {
        ExportBoundary::admit_model(self, tenant, hash)
    }

    fn admit_tenant(&self, label: &str) -> Option<Open<token::Tenant>> {
        ExportBoundary::admit_tenant(self, label)
    }

    fn admit_experiment(&self, tenant: &str, name: &str) -> Option<Open<token::Experiment>> {
        ExportBoundary::admit_experiment(self, tenant, name)
    }

    fn admit_path(&self, path: &Path) -> Result<Option<Open<token::Path>>> {
        ExportBoundary::admit_path(self, path)
    }

    fn admit<R: Admissible>(&self, row: R) -> Result<Option<Admitted<R>>> {
        ExportBoundary::admit(self, row)
    }

    fn records(&self) -> Vec<DatasetRecord> {
        self.registry
            .records
            .iter()
            .map(|record| record.record.clone())
            .collect()
    }

    fn records_of_content(&self, hash: &str) -> Result<Vec<DatasetRecord>> {
        let (shas, _) = self.bytes_of(hash)?;
        let mut out: Vec<DatasetRecord> = Vec::new();
        for sha in &shas {
            for record in self.registry.records_with_sha(sha) {
                if !out.iter().any(|r| r.id == record.record.id) {
                    out.push(record.record.clone());
                }
            }
        }
        Ok(out)
    }

    fn content_ids_of(&self, record: &DatasetRecord) -> Result<Vec<String>> {
        ExportBoundary::content_ids_of(self, record)
    }

    fn job_dir(&self, job: &str) -> Option<PathBuf> {
        ExportBoundary::job_dir(self, job)
    }

    fn names_a_hash(&self, prefix: &str) -> Result<bool> {
        if self.lineage.names_hash_prefix(prefix).map_err(refused)? {
            return Ok(true);
        }
        let begins = |hash: &str| super::judge::normal_hash(hash).starts_with(prefix);
        Ok(self
            .registry
            .records
            .iter()
            .any(|r| begins(&r.record.sha256))
            || self.registry.pinned().any(begins)
            || self.models.hashes().any(begins))
    }
}

/// An artifact row of the index: about its hash and the job that wrote it.
pub(crate) struct Produced(pub(crate) ArtifactRow);

impl Admissible for Produced {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![
            Subject::Hash(&self.0.content_hash),
            Subject::Job(&self.0.job_id),
        ]
    }
}

impl Produced {
    /// `artifact`'s row, when the boundary admits it and the run that wrote
    /// it is not hidden ([`admit_run`]), with that run's job.
    pub(crate) fn admitted<J: Judge>(
        judge: &J,
        artifact: ArtifactRow,
    ) -> Result<Option<(Admitted<Self>, Open<token::Job>)>> {
        let Some(job) = admit_run(judge, &artifact.job_id)? else {
            return Ok(None);
        };
        Ok(judge.admit(Self(artifact))?.map(|row| (row, job)))
    }

    /// The words the row recorded: its stage and its kind.
    fn words(row: &Self) -> Vec<&str> {
        vec![row.0.stage_name.as_str(), row.0.kind.as_str()]
    }
}

/// A run row of the index: about its job and its tenant.
pub(crate) struct Ran(pub(crate) RunRow);

impl Admissible for Ran {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![
            Subject::Job(&self.0.job_id),
            Subject::Tenant(&self.0.tenant),
        ]
    }
}

impl Fingerprinted for Ran {
    fn fingerprint(&self) -> Option<&str> {
        self.0.config_fingerprint.as_deref()
    }
}

impl Ran {
    /// The words the row recorded: its recipe and its outcome.
    fn words(row: &Self) -> Vec<&str> {
        let mut out = vec![row.0.recipe.as_str()];
        out.extend(row.0.outcome.as_deref());
        out
    }
}

/// A final metric of a run: about its job.
pub(crate) struct Metric {
    pub(crate) job: String,
    pub(crate) value: f64,
}

impl Admissible for Metric {
    fn subjects(&self) -> Vec<Subject<'_>> {
        vec![Subject::Job(&self.job)]
    }
}

/// An admitted value, or the fixed word `withheld` where a view must keep
/// a place (an input hash of a diff, a read of an Open run's arguments,
/// §7.2): never a count, and never the withheld value.
#[derive(Clone, Debug, PartialEq, Serialize, Classified)]
#[serde(untagged)]
pub enum Slot<T> {
    /// What the boundary admitted.
    Shown(T),
    /// What it did not: `withheld`.
    Withheld(blut_types::cloud::Template),
}

impl<T> Slot<T> {
    /// `value`, or `withheld`.
    pub fn of(value: Option<T>) -> Self {
        match value {
            Some(value) => Self::Shown(value),
            None => Self::Withheld(blut_types::cloud::Template::WITHHELD),
        }
    }
}

/// Text drawn from a classified value by a renderer that captures nothing
/// (a function pointer): what the CLI prints for an export without
/// `--json`, and the web's HTML (docs/EXPORT_BOUNDARY.md §7.1). The text
/// holds the value's classes and the renderer's own literals only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered(String);

impl Rendered {
    /// `value`, rendered by `render`.
    pub fn of<T: Classified + ?Sized>(value: &T, render: fn(&T) -> String) -> Self {
        Self(render(value))
    }

    /// The text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Whether `q` can be a content-hash prefix: 1 to 64 hex characters.
fn hex_query(q: &str) -> Option<String> {
    let q = q.trim().to_ascii_lowercase();
    (!q.is_empty() && q.len() <= 64 && q.bytes().all(|b| b.is_ascii_hexdigit())).then_some(q)
}

/// The admitted indexed hashes `q` (a hash, or a prefix of one, any case)
/// names: of artifact rows and of edge outputs. Anything that is not hex
/// matches nothing.
pub(crate) fn candidates<J: Judge>(judge: &J, q: &str) -> Result<Vec<Open<token::Hash>>> {
    let Some(q) = hex_query(q) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for hash in judge.lineage().hashes_with_prefix(&q).map_err(refused)? {
        if let Some(open) = judge.admit_hash(&hash)? {
            out.push(open);
        }
    }
    Ok(out)
}

/// The one admitted indexed hash `q` names. Several are an ambiguity,
/// listed by their 16-character prefixes; what is withheld is neither
/// listed nor counted.
pub fn resolve<J: Judge>(judge: &J, q: &str) -> Result<Found<Open<token::Hash>>> {
    let mut hashes = candidates(judge, q)?;
    Ok(match hashes.len() {
        0 => Found::NotFound,
        1 => Found::Shown(hashes.remove(0)),
        _ => Found::Ambiguous(
            hashes
                .iter()
                .map(|h| h.as_str().get(..16).unwrap_or(h.as_str()).to_string())
                .collect(),
        ),
    })
}

impl ExportBoundary<'_> {
    /// The upstream provenance graph of what `q` names (`lineage graph`,
    /// `GET /api/lineage/graph`, [`graph::build`]).
    pub fn graph(&self, q: &str) -> Result<Found<Graph>> {
        graph::build(self, q)
    }

    /// The model card of what `q` names, with the licences declared
    /// upstream (`lineage card`, `GET /api/lineage/card`, [`card::build`]).
    pub fn card(&self, q: &str) -> Result<Found<Card>> {
        card::build(self, q)
    }

    /// The provenance chain of the most recent admitted artifact `q` names
    /// (`lineage trace`, [`trace::build`]).
    pub fn trace(&self, q: &str) -> Result<Found<Trace>> {
        trace::build(self, q)
    }

    /// The difference of runs `a` and `b` (`GET /api/lineage/diff`,
    /// [`diff::build`]).
    pub fn diff(&self, a: &str, b: &str) -> Result<Found<Diff>> {
        diff::build(self, a, b)
    }

    /// The catalog entries an export may name, newest first
    /// (`dataset catalog search --cloud`, [`catalog::entries`]).
    pub fn catalog(&self) -> Result<Vec<catalog::Projected>> {
        catalog::entries(self)
    }
}
