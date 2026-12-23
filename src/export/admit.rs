// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The boundary's admissions (docs/EXPORT_BOUNDARY.md §6.1, §7.1): the only
//! way to an `Open<K>` or an [`Admitted`] row. Each asks the predicate
//! ([`ExportBoundary::allows`]) first and mints only what it allows.

use std::path::Path;

use super::snapshot::canonical;
use super::token::{self, Admitted, Open};
use super::{ExportBoundary, Subject, judge};
use crate::datasets_db::DatasetRecord;
use crate::error::Result;

impl ExportBoundary<'_> {
    /// The job `job`, when an export may name it.
    pub fn admit_job(&self, job: &str) -> Result<Option<Open<token::Job>>> {
        Ok(self
            .allows(Subject::Job(job))?
            .then(|| Open::mint(job.to_string())))
    }

    /// The hash `hash` as the boundary keys it (trimmed, without a
    /// `sha256:` prefix, lowercase), when an export may name it.
    pub fn admit_hash(&self, hash: &str) -> Result<Option<Open<token::Hash>>> {
        let hash = judge::normal_hash(hash);
        Ok(self.allows(Subject::Hash(&hash))?.then(|| Open::mint(hash)))
    }

    /// The registry record `record`, by its id, when an export may name it.
    pub fn admit_record(&self, record: &DatasetRecord) -> Result<Option<Open<token::Record>>> {
        Ok(self
            .allows(Subject::Dataset(record))?
            .then(|| Open::mint(record.id.clone())))
    }

    /// The model `hash` registered under `tenant`, when an export may name
    /// it.
    pub fn admit_model(&self, tenant: &str, hash: &str) -> Result<Option<Open<token::Model>>> {
        Ok(self
            .allows(Subject::Model { tenant, hash })?
            .then(|| Open::mint(hash.to_string())))
    }

    /// The tenant label `label`, when it may leave the box.
    pub fn admit_tenant(&self, label: &str) -> Option<Open<token::Tenant>> {
        judge::tenant_label_internal(label).then(|| Open::mint(label.to_string()))
    }

    /// The experiment `name` declared under `tenant`, when an export may
    /// name its tenant.
    pub fn admit_experiment(&self, tenant: &str, name: &str) -> Option<Open<token::Experiment>> {
        judge::tenant_label_internal(tenant).then(|| Open::mint(name.to_string()))
    }

    /// The path `path`, canonical, when it is exactly the path of one or
    /// more registry records, every one of which an export may name, and
    /// nothing restricted lies at, inside or around it. Any other path is
    /// not admitted.
    pub fn admit_path(&self, path: &Path) -> Result<Option<Open<token::Path>>> {
        let path = canonical(path);
        let Some(text) = path.to_str() else {
            return Ok(None);
        };
        let records = self.registry.records_at(&path);
        if records.is_empty() || self.registry.restricted_near(&path) {
            return Ok(None);
        }
        for &index in records {
            if !self.record_allowed(index)? {
                return Ok(None);
            }
        }
        Ok(Some(Open::mint(text.to_string())))
    }

    /// `row`, when an export may name `subject`: the only way to an
    /// [`Admitted`] row, from which a `Measure`, `Agg` or `Digest` draws.
    pub fn admit<R>(&self, subject: Subject<'_>, row: R) -> Result<Option<Admitted<R>>> {
        Ok(self.allows(subject)?.then(|| token::admit(row)))
    }
}

#[cfg(test)]
mod tests {
    use crate::export::{ExportBoundary, Stores, Subject, token};
    use crate::lineage_db::LineageDb;

    /// Admission mints only what the predicate allows, and logs it.
    #[test]
    fn admission_asks_the_predicate() {
        let dir = tempfile::tempdir().unwrap();
        let lineage = LineageDb::empty().unwrap();
        let boundary = ExportBoundary::open(&lineage, &Stores::under(dir.path())).unwrap();
        let tenant = boundary.admit_tenant("research/dev").unwrap();
        assert_eq!(tenant.as_str(), "research/dev");
        assert!(token::approved("research/dev"));
        assert!(boundary.admit_tenant("clinical/ward").is_none());
        assert!(boundary.admit_tenant("a/b/c").is_none());
        assert!(
            boundary
                .admit_experiment("research/dev", "lr-sweep")
                .is_some()
        );
        assert!(
            boundary
                .admit_experiment("clinical/ward", "lr-sweep")
                .is_none()
        );
        // A job the stores do not know, a path no record names.
        assert!(
            boundary
                .admit_job("20270101-000000-000000001")
                .unwrap()
                .is_none()
        );
        assert!(boundary.admit_path(dir.path()).unwrap().is_none());
        assert!(
            boundary
                .admit(Subject::Tenant("clinical/ward"), 1u64)
                .unwrap()
                .is_none()
        );
        let row = boundary
            .admit(Subject::Tenant("research/dev"), 2u64)
            .unwrap()
            .unwrap();
        assert_eq!(*row.row(), 2);
    }
}
