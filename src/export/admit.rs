// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The boundary's admissions (docs/EXPORT_BOUNDARY.md §6.1, §7.1): the only
//! way to an `Open<K>` or an [`Admitted`] row. Each asks the predicate
//! ([`ExportBoundary::allows`]) first and mints only what it allows.
//!
//! [`token`] is this module's child, so its minting functions, visible to
//! their parent only, are reachable from here and nowhere else in
//! `export`.

use std::path::Path;

#[path = "token.rs"]
pub mod token;

use self::token::{Admitted, Open};

/// The longest experiment name an export names, in bytes: a label word's.
pub const EXPERIMENT_NAME_MAX: usize = 64;
use super::snapshot::canonical;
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
    /// name its tenant and the name is a word that names nothing withheld
    /// (§7.1): an experiment name as `--experiment` takes it, at most
    /// `EXPERIMENT_NAME_MAX` bytes, not id-shaped (no withheld job's id or
    /// hash hides in it), and no spelling of a withheld record found in it.
    /// A registry that cannot be read admits none.
    pub fn admit_experiment(&self, tenant: &str, name: &str) -> Option<Open<token::Experiment>> {
        let word = judge::tenant_label_internal(tenant)
            && name.len() <= EXPERIMENT_NAME_MAX
            && crate::experiment_registry::is_safe_experiment_name(name)
            && !blut_types::cloud::id_shaped(name);
        if !word {
            return None;
        }
        match self.withheld_names() {
            Ok(names) if names.find(name).is_empty() => Some(Open::mint(name.to_string())),
            Ok(_) => None,
            Err(error) => {
                tracing::debug!("withheld record names: {error}");
                None
            }
        }
    }

    /// `text` as a name of grammar `G` (an arm, a model, a pointer, a
    /// metric, a recipe), when it matches the grammar and no spelling of a
    /// record the boundary withholds is found in it, as a word and without
    /// case: the rule [`Self::admit_experiment`] holds an experiment's name
    /// to (§7.1, G1). A registry that cannot be read admits none.
    pub fn admit_name<G: blut_types::cloud::Grammar>(
        &self,
        text: &str,
    ) -> Option<blut_types::cloud::Name<G>> {
        let name = blut_types::cloud::Name::<G>::parse(text)?;
        match self.withheld_names() {
            Ok(names) if names.find(text).is_empty() => Some(name),
            Ok(_) => None,
            Err(error) => {
                tracing::debug!("withheld record names: {error}");
                None
            }
        }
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

    /// `row`, when an export may name every subject it is about
    /// ([`Admissible::subjects`]): the only way to an [`Admitted`] row, from
    /// which a `Measure`, `Agg` or `Digest` draws. A row about nothing is
    /// not admitted.
    pub fn admit<R: Admissible>(&self, row: R) -> Result<Option<Admitted<R>>> {
        let subjects = row.subjects();
        if subjects.is_empty() {
            return Ok(None);
        }
        for subject in subjects {
            if !self.allows(subject)? {
                return Ok(None);
            }
        }
        Ok(Some(token::admit(row)))
    }
}

/// Mint `id` as an admitted id without asking the predicate: for the tests
/// of the export views, whose fake boundary withholds chosen subjects
/// (docs/EXPORT_BOUNDARY.md §15). Test builds only.
#[cfg(test)]
pub(crate) fn mint_unjudged<K: token::Kind>(id: &str) -> Open<K> {
    Open::mint(id.to_string())
}

/// Admit `row` without asking the predicate: the fake boundary's
/// [`mint_unjudged`] for rows. Test builds only.
#[cfg(test)]
pub(crate) fn admit_unjudged<R>(row: R) -> Admitted<R> {
    token::admit(row)
}

/// A row an export draws numbers or a digest from, bound to what it is
/// about: the row's type names its subjects once, so no caller admits it
/// under another (a run row under an open tenant).
pub trait Admissible {
    /// Every subject the row is about: its job, its hashes, its tenant.
    /// [`ExportBoundary::admit`] admits the row only when there is one and
    /// the boundary allows each.
    fn subjects(&self) -> Vec<Subject<'_>>;
}

#[cfg(test)]
mod tests {
    use super::Admissible;
    use crate::export::{ExportBoundary, Stores, Subject, token};
    use crate::lineage_db::LineageDb;

    /// A run's row: about its job, and its tenant.
    struct RunRow {
        job: &'static str,
        tenant: &'static str,
    }

    impl Admissible for RunRow {
        fn subjects(&self) -> Vec<Subject<'_>> {
            vec![Subject::Job(self.job), Subject::Tenant(self.tenant)]
        }
    }

    /// A tenant's row: about its tenant only.
    struct TenantRow(&'static str, u64);

    impl Admissible for TenantRow {
        fn subjects(&self) -> Vec<Subject<'_>> {
            vec![Subject::Tenant(self.0)]
        }
    }

    struct Nothing;

    impl Admissible for Nothing {
        fn subjects(&self) -> Vec<Subject<'_>> {
            Vec::new()
        }
    }

    /// A row is admitted under the subjects its type names, every one of
    /// them: a withheld job's run row is not admitted because its tenant is
    /// open, and a row about nothing is not admitted at all.
    #[test]
    fn a_row_is_admitted_under_its_own_subjects() {
        let dir = tempfile::tempdir().unwrap();
        let lineage = LineageDb::empty().unwrap();
        let boundary = ExportBoundary::open(&lineage, &Stores::under(dir.path())).unwrap();
        let withheld = RunRow {
            job: "20270101-000000-000000001",
            tenant: "research/dev",
        };
        assert!(boundary.admit(withheld).unwrap().is_none());
        assert!(boundary.admit(Nothing).unwrap().is_none());
        assert!(
            boundary
                .admit(TenantRow("clinical/ward", 1))
                .unwrap()
                .is_none()
        );
        let row = boundary
            .admit(TenantRow("research/dev", 2))
            .unwrap()
            .unwrap();
        assert_eq!(row.row().1, 2);
        assert_eq!(row.measure(|r| r.1).get(), 2);
    }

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
    }
}
