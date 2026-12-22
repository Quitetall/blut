// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export views: each exists once, here, and the CLI, the web sidecar and
//! the experiment views share it.

use super::{ExportBoundary, Found, Subject, refused};
use crate::catalog::CatalogEntry;
use crate::datasets_db::DatasetRecord;
use crate::error::Result;
use crate::lineage_db::{TraceStep, Visibility};
use crate::lineage_report::{LicensedModelCard, ProvenanceGraph, RunDiff};

/// What `lineage trace` shows: how many exportable artifacts the query
/// matched, and the chain of the most recent.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct TraceView {
    /// Exportable artifacts the query matched; withheld ones are not counted.
    pub matched: usize,
    /// The chain upstream of the most recent match.
    pub chain: Vec<TraceStep>,
}

/// Whether `q` can be a content-hash prefix: 1 to 64 hex characters.
fn hex_query(q: &str) -> Option<String> {
    let q = q.trim().to_ascii_lowercase();
    (!q.is_empty() && q.len() <= 64 && q.bytes().all(|b| b.is_ascii_hexdigit())).then_some(q)
}

/// The 16-character prefix a candidate list shows.
fn short(hash: &str) -> String {
    hash.get(..16).unwrap_or(hash).to_string()
}

impl ExportBoundary<'_> {
    /// The exportable indexed hashes `q` (a hash, or a prefix of one, any
    /// case) names: of artifact rows and of edge outputs. Anything that is
    /// not hex matches nothing, so no `LIKE` pattern reaches the index.
    fn candidates(&self, q: &str) -> Result<Vec<String>> {
        let Some(q) = hex_query(q) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for hash in self.lineage.hashes_with_prefix(&q).map_err(refused)? {
            if self.allows(Subject::Hash(&hash))? {
                out.push(hash);
            }
        }
        Ok(out)
    }

    /// The one exportable indexed hash `q` names.
    pub fn resolve(&self, q: &str) -> Result<Found<String>> {
        let mut hashes = self.candidates(q)?;
        Ok(match hashes.len() {
            0 => Found::NotFound,
            1 => Found::Shown(hashes.remove(0)),
            _ => Found::Ambiguous(hashes.iter().map(|h| short(h)).collect()),
        })
    }

    /// The upstream provenance graph of what `q` names (`lineage graph`,
    /// `GET /api/lineage/graph`).
    pub fn graph(&self, q: &str) -> Result<Found<ProvenanceGraph>> {
        let hash = match self.resolve(q)? {
            Found::Shown(hash) => hash,
            Found::Ambiguous(list) => return Ok(Found::Ambiguous(list)),
            Found::NotFound => return Ok(Found::NotFound),
        };
        let graph = self
            .lineage
            .graph_upstream(&hash, Visibility::Export(self))
            .map_err(refused)?;
        let root_known = graph
            .nodes
            .iter()
            .any(|n| n.content_hash == hash && (n.stage_name.is_some() || !graph.edges.is_empty()));
        Ok(if root_known {
            Found::Shown(graph)
        } else {
            Found::NotFound
        })
    }

    /// The model card of what `q` names, with the licences declared upstream
    /// (`lineage card`, `GET /api/lineage/card`): one builder for both.
    pub fn card(&self, q: &str) -> Result<Found<LicensedModelCard>> {
        let hash = match self.resolve(q)? {
            Found::Shown(hash) => hash,
            Found::Ambiguous(list) => return Ok(Found::Ambiguous(list)),
            Found::NotFound => return Ok(Found::NotFound),
        };
        match crate::dataset_sources::licensed_card(self.lineage, &hash, Visibility::Export(self))
            .map_err(refused)?
        {
            Some(card) => Ok(Found::Shown(card)),
            None => Ok(Found::NotFound),
        }
    }

    /// The provenance chain of the most recent exportable artifact `q`
    /// names (`lineage trace`). Each run's arguments pass through
    /// [`redact`](Self::redact).
    pub fn trace(&self, q: &str) -> Result<Found<TraceView>> {
        let candidates = self.candidates(q)?;
        // The most recent: produced last, artifact rows only (an edge output
        // with no artifact row has nothing to trace).
        let mut best: Option<(i64, String)> = None;
        let mut matched = 0usize;
        for hash in candidates {
            let Some(at) = self.lineage.newest_produced(&hash).map_err(refused)? else {
                continue;
            };
            matched += 1;
            if best
                .as_ref()
                .is_none_or(|(t, h)| at > *t || (at == *t && hash < *h))
            {
                best = Some((at, hash));
            }
        }
        let Some((_, hash)) = best else {
            return Ok(Found::NotFound);
        };
        let mut chain = self
            .lineage
            .trace(&hash, Visibility::Export(self))
            .map_err(refused)?;
        if chain.is_empty() {
            return Ok(Found::NotFound);
        }
        for step in &mut chain {
            if let Some(run) = &mut step.run
                && let Some(raw) = &run.args_json
            {
                let mut args: serde_json::Value = serde_json::from_str(raw).map_err(refused)?;
                self.redact(&mut args)?;
                run.args_json = Some(args.to_string());
            }
        }
        Ok(Found::Shown(TraceView { matched, chain }))
    }

    /// The difference of runs `a` and `b` (`GET /api/lineage/diff`): both
    /// must pass the boundary.
    pub fn diff(&self, a: &str, b: &str) -> Result<Found<RunDiff>> {
        if !self.allows(Subject::Job(a))? || !self.allows(Subject::Job(b))? {
            return Ok(Found::NotFound);
        }
        if self.lineage.get_run(a).map_err(refused)?.is_none()
            || self.lineage.get_run(b).map_err(refused)?.is_none()
        {
            return Ok(Found::NotFound);
        }
        Ok(
            match self.lineage.run_diff(a, b, Visibility::Export(self)) {
                Ok(diff) => Found::Shown(diff),
                Err(_) => Found::NotFound,
            },
        )
    }

    /// The registry records an export may name, newest first, each with its
    /// catalog entry (`dataset catalog search --cloud`).
    pub fn catalog_records(&self) -> Result<Vec<(DatasetRecord, CatalogEntry)>> {
        let mut out = Vec::new();
        for record in &self.registry.records {
            let record = &record.record;
            if !self.allows(Subject::Dataset(record))? {
                continue;
            }
            let entry = crate::catalog::project(record, self.lineage, Visibility::Export(self))
                .map_err(refused)?;
            out.push((record.clone(), entry));
        }
        Ok(out)
    }

    /// The catalog entries an export may name, newest first.
    pub fn catalog(&self) -> Result<Vec<CatalogEntry>> {
        Ok(self
            .catalog_records()?
            .into_iter()
            .map(|(_, entry)| entry)
            .collect())
    }

    /// The registry records that hold the bytes of the content id `hash`
    /// (through its files, or its artifact directory), for licences.
    pub(crate) fn records_of_content(&self, hash: &str) -> Result<Vec<DatasetRecord>> {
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

    /// The content ids an entry of `record` neighbours: those whose files
    /// or artifact directory hold its bytes.
    pub(crate) fn neighbours(&self, record: &DatasetRecord) -> Result<Vec<String>> {
        self.content_ids_of(record)
    }
}
