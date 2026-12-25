// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A fake of the stores' side ([`Authorities`]): the rules of §3.4 over
//! lists the test sets, with no database.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::custody::{
    Answer, Authorities, Grant, HandleMatch, JobScope, NameIndex, NameMatch, Read, ReasonCode,
};
use crate::error::{Result, TrainError};
use crate::tenant::Tenant;

/// What the fake stores hold.
#[derive(Clone, Debug, Default)]
pub(super) struct Fake {
    /// Owner-declared open roots.
    pub open_roots: Vec<PathBuf>,
    /// Allowed records: path (file or directory) and id.
    pub allowed: Vec<(PathBuf, String)>,
    /// Paths nothing may be at, inside or around: refused records
    /// (deleted ones included) and the directories of jobs that are not
    /// Open, each with its reason.
    pub withheld: Vec<(PathBuf, ReasonCode)>,
    /// File records whose live bytes no longer match.
    pub drifted: Vec<PathBuf>,
    /// Jobs by id: their directory, and whether they are Open.
    pub jobs: BTreeMap<String, (PathBuf, bool)>,
    /// Known hashes and what each answers.
    pub hashes: BTreeMap<String, Answer>,
    /// Records by id and what each answers.
    pub records: BTreeMap<String, Answer>,
    /// Open URL prefixes.
    pub url_prefixes: Vec<String>,
    /// Registered handle names: scheme, name, the reads it resolves to.
    pub handles: Vec<(String, String, Vec<Read>)>,
    /// The registry's names.
    pub names: NameIndex,
    /// Every store fails.
    pub broken: bool,
    /// Write targets below these ancestors fail as a store would.
    pub write_errors: Vec<PathBuf>,
}

impl Fake {
    fn check(&self) -> Result<()> {
        if self.broken {
            Err(TrainError::other("the fake store is broken"))
        } else {
            Ok(())
        }
    }

    /// The refusal at, inside or around `path`, if any.
    fn refused_near(&self, path: &Path) -> Option<ReasonCode> {
        let near = |other: &Path| path.starts_with(other) || other.starts_with(path);
        if let Some((_, code)) = self.withheld.iter().find(|(w, _)| near(w)) {
            return Some(*code);
        }
        self.jobs
            .values()
            .any(|(dir, open)| !open && near(dir))
            .then_some(ReasonCode::WithheldJob)
    }

    /// The grant of a path inside an open root, an allowed record or an
    /// Open job's directory.
    fn granted(&self, path: &Path) -> Option<Grant> {
        if let Some((_, id)) = self.allowed.iter().find(|(p, _)| path.starts_with(p)) {
            return Some(Grant::Record {
                id: id.clone(),
                sha256: "0".repeat(64),
            });
        }
        if let Some(root) = self.open_roots.iter().find(|root| path.starts_with(root)) {
            return Some(Grant::Root(root.clone()));
        }
        self.jobs
            .iter()
            .find(|(_, (dir, open))| *open && path.starts_with(dir))
            .map(|(id, _)| Grant::Job(id.clone()))
    }
}

impl Authorities for Fake {
    fn path(&self, path: &Path, scope: &JobScope) -> Result<Answer> {
        self.check()?;
        if self.drifted.iter().any(|p| p == path) {
            return Ok(Answer::Withheld(ReasonCode::Drifted));
        }
        if let Some(code) = self.refused_near(path) {
            return Ok(Answer::Withheld(code));
        }
        if path.starts_with(&scope.job_dir) {
            return Ok(Answer::Open(Grant::OwnJob));
        }
        Ok(match self.granted(path) {
            Some(grant) => Answer::Open(grant),
            None => Answer::Withheld(ReasonCode::UnknownPath),
        })
    }

    fn write_target(&self, ancestor: &Path, rest: &str, scope: &JobScope) -> Result<Answer> {
        self.check()?;
        if self
            .write_errors
            .iter()
            .any(|dir| ancestor.starts_with(dir))
        {
            return Err(TrainError::other("the fake store failed this write target"));
        }
        let target = ancestor.join(rest);
        if let Some(code) = self.refused_near(&target) {
            return Ok(Answer::Withheld(code));
        }
        if target.starts_with(&scope.job_dir) {
            return Ok(Answer::Open(Grant::OwnJob));
        }
        Ok(match self.granted(ancestor) {
            Some(grant) => Answer::Open(grant),
            None => Answer::Withheld(ReasonCode::UnknownPath),
        })
    }

    fn job(&self, id: &str, _: &JobScope) -> Result<Answer> {
        self.check()?;
        Ok(match self.jobs.get(id) {
            Some((_, true)) => Answer::Open(Grant::Job(id.to_string())),
            Some((_, false)) => Answer::Withheld(ReasonCode::WithheldJob),
            None => Answer::Withheld(ReasonCode::UnknownJob),
        })
    }

    fn hash(&self, hash: &str) -> Result<Answer> {
        self.check()?;
        Ok(self
            .hashes
            .get(hash)
            .cloned()
            .unwrap_or(Answer::Withheld(ReasonCode::UnknownHash)))
    }

    fn record(&self, id: &str) -> Result<Answer> {
        self.check()?;
        Ok(self
            .records
            .get(id)
            .cloned()
            .unwrap_or(Answer::Withheld(ReasonCode::RestrictedRecord)))
    }

    fn model(&self, _: &Tenant, hash: &str) -> Result<Answer> {
        self.hash(hash)
    }

    fn url(&self, url: &str) -> Result<Answer> {
        self.check()?;
        let lower = url.to_ascii_lowercase();
        Ok(
            match self
                .url_prefixes
                .iter()
                .find(|prefix| lower.starts_with(&prefix.to_ascii_lowercase()))
            {
                Some(prefix) => Answer::Open(Grant::Url(prefix.clone())),
                None => Answer::Withheld(ReasonCode::UnknownRemote),
            },
        )
    }

    fn handle(&self, scheme: &str, rest: &str, _: &Tenant) -> Result<Option<HandleMatch>> {
        self.check()?;
        Ok(self
            .handles
            .iter()
            .filter(|(s, name, _)| {
                s == scheme
                    && rest
                        .get(..name.len())
                        .is_some_and(|head| head.eq_ignore_ascii_case(name))
            })
            .max_by_key(|(_, name, _)| name.len())
            .map(|(_, name, reads)| HandleMatch {
                len: name.len(),
                reads: reads.clone(),
            }))
    }

    fn hashes_known_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        self.check()?;
        Ok(self
            .hashes
            .keys()
            .filter(|hash| hash.starts_with(prefix))
            .cloned()
            .collect())
    }

    fn jobs_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        self.check()?;
        Ok(self
            .jobs
            .keys()
            .filter(|id| id.starts_with(prefix))
            .cloned()
            .collect())
    }

    fn names_in(&self, text: &str) -> Result<Vec<NameMatch>> {
        self.check()?;
        Ok(self.names.find(text))
    }
}
