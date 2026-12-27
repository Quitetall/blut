// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Judging one read (docs/EXPORT_BOUNDARY.md §3.4): the stores answer
//! through [`Authorities`]; this decides what their answer means for the
//! launch, and adds what only the filesystem can say.
//!
//! - An existing path is open when the stores grant it. When it is a
//!   directory, every symlink inside it, at any depth, is judged as a read
//!   of its target; past [`walk::MAX_LISTED`] entries the read is past the
//!   bound.
//! - A write target `(ancestor, rest)` is open when the stores grant it and
//!   its rest is one or more plain names ([`rest_is_plain`]). A refusal
//!   that says only that the target is not open (`unknown-path`,
//!   `unresolvable`, `unjudgeable`) leaves the target's `/` uncovered
//!   (§3.3); every other refusal counts: the stores' path trie naming a
//!   withheld record or a job that is not Open, and a store that cannot be
//!   read.
//! - A run is open when it is the job's own; anything else, and every
//!   other read, is the stores' answer.
//!
//! Answers are memoized per read; a store that cannot be read gives
//! `store`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::walk::{self, Budget, Exceeded, HitKind};
use super::{Answer, Authorities, Grant, JobScope, Read, ReasonCode};
use crate::tenant::Tenant;

/// What one read means for the launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Judged {
    /// Open, on these grants (a directory read's links add theirs).
    Open(Vec<Grant>),
    /// Not open: a reason the launch is Restricted.
    Withheld(ReasonCode),
    /// A write target that is only not open: it covers no `/`, and is no
    /// reason by itself.
    Unknown(ReasonCode),
}

impl Judged {
    fn of(answer: crate::error::Result<Answer>) -> Self {
        match answer {
            Ok(Answer::Open(grant)) => Self::Open(vec![grant]),
            Ok(Answer::Withheld(code)) => Self::Withheld(code),
            Err(error) => {
                tracing::debug!(%error, "custody: a store could not be read");
                Self::Withheld(ReasonCode::Store)
            }
        }
    }
}

/// Whether a write target's refusal says only that it is not open (no
/// grant covers it, or its rest is not plain names), which is no reason by
/// itself. Any other refusal counts: a withheld record or a job that is not
/// Open named by the rest, a store that cannot be read, anything new.
fn only_not_open(code: ReasonCode) -> bool {
    match code {
        ReasonCode::UnknownPath | ReasonCode::Unresolvable | ReasonCode::Unjudgeable => true,
        ReasonCode::Marker
        | ReasonCode::Tenant
        | ReasonCode::RestrictedRecord
        | ReasonCode::WithheldJob
        | ReasonCode::UnknownHash
        | ReasonCode::UnknownJob
        | ReasonCode::UnknownHandle
        | ReasonCode::UnknownRemote
        | ReasonCode::Drifted
        | ReasonCode::Bound
        | ReasonCode::Store => false,
    }
}

/// Judges reads for one launch.
pub(super) struct Resolver<'a> {
    stores: &'a dyn Authorities,
    scope: &'a JobScope,
    tenant: &'a Tenant,
    answers: HashMap<Read, Judged>,
    prefixes: HashMap<String, crate::error::Result<Vec<String>>>,
    /// The jobs each job-id prefix begins, as the job store answered.
    job_prefixes: HashMap<String, crate::error::Result<Vec<String>>>,
    /// The reads behind symlinks inside directory reads, in order found.
    linked: Vec<Read>,
}

impl<'a> Resolver<'a> {
    pub fn new(stores: &'a dyn Authorities, scope: &'a JobScope, tenant: &'a Tenant) -> Self {
        Self {
            stores,
            scope,
            tenant,
            answers: HashMap::new(),
            prefixes: HashMap::new(),
            job_prefixes: HashMap::new(),
            linked: Vec::new(),
        }
    }

    /// The job judged.
    pub fn scope(&self) -> &'a JobScope {
        self.scope
    }

    /// The stores.
    pub fn stores(&self) -> &'a dyn Authorities {
        self.stores
    }

    /// The reads found behind symlinks inside directory reads so far, each
    /// judged already; drained.
    pub fn take_linked(&mut self) -> Vec<Read> {
        std::mem::take(&mut self.linked)
    }

    /// The hashes the stores know that begin with `prefix`, memoized.
    pub fn known_hashes(&mut self, prefix: &str) -> crate::error::Result<Vec<String>> {
        let stores = self.stores;
        match self
            .prefixes
            .entry(prefix.to_string())
            .or_insert_with(|| stores.hashes_known_with_prefix(prefix))
        {
            Ok(hashes) => Ok(hashes.clone()),
            Err(error) => Err(crate::error::TrainError::other(error.to_string())),
        }
    }

    /// The jobs the job store holds whose id begins with `prefix`,
    /// memoized.
    pub fn known_jobs(&mut self, prefix: &str) -> crate::error::Result<Vec<String>> {
        let stores = self.stores;
        match self
            .job_prefixes
            .entry(prefix.to_string())
            .or_insert_with(|| stores.jobs_with_prefix(prefix))
        {
            Ok(jobs) => Ok(jobs.clone()),
            Err(error) => Err(crate::error::TrainError::other(error.to_string())),
        }
    }

    /// Judge `read`.
    pub fn judge(
        &mut self,
        fs: &mut walk::Fs,
        read: &Read,
        budget: &Budget,
    ) -> Result<Judged, Exceeded> {
        let mut visiting = HashSet::new();
        self.judge_in(fs, read, budget, &mut visiting)
    }

    fn judge_in(
        &mut self,
        fs: &mut walk::Fs,
        read: &Read,
        budget: &Budget,
        visiting: &mut HashSet<PathBuf>,
    ) -> Result<Judged, Exceeded> {
        budget.check()?;
        if let Some(judged) = self.answers.get(read) {
            return Ok(judged.clone());
        }
        let judged = match read {
            Read::Path { value, .. } => self.path(fs, value, budget, visiting)?,
            Read::Write { value, rest } => {
                match Judged::of(self.stores.write_target(value, rest, self.scope)) {
                    Judged::Open(grants) if rest_is_plain(rest) => Judged::Open(grants),
                    Judged::Open(_) => Judged::Unknown(ReasonCode::Unjudgeable),
                    Judged::Withheld(code) | Judged::Unknown(code) if only_not_open(code) => {
                        Judged::Unknown(code)
                    }
                    Judged::Withheld(code) | Judged::Unknown(code) => Judged::Withheld(code),
                }
            }
            Read::Run { value } if *value == self.scope.job_id => Judged::Open(vec![Grant::OwnJob]),
            Read::Run { value } => Judged::of(self.stores.job(value, self.scope)),
            Read::Hash { value } => Judged::of(self.stores.hash(value)),
            Read::Record { value } => Judged::of(self.stores.record(value)),
            Read::Model { value } => Judged::of(self.stores.model(self.tenant, value)),
            Read::Url { value } => Judged::of(self.stores.url(value)),
        };
        self.answers.insert(read.clone(), judged.clone());
        Ok(judged)
    }

    /// An existing path: the stores' grant, then, for a directory, every
    /// symlink inside it.
    fn path(
        &mut self,
        fs: &mut walk::Fs,
        path: &Path,
        budget: &Budget,
        visiting: &mut HashSet<PathBuf>,
    ) -> Result<Judged, Exceeded> {
        if walk::magic(path) {
            return Ok(Judged::Withheld(ReasonCode::Unresolvable));
        }
        let mut grants = match Judged::of(self.stores.path(path, self.scope)) {
            Judged::Open(grants) => grants,
            other => return Ok(other),
        };
        if !path.is_dir() || !visiting.insert(path.to_path_buf()) {
            return Ok(Judged::Open(grants));
        }
        let targets = match walk::scan_links(path, walk::MAX_LISTED, budget)? {
            walk::Scan::Links(targets) => targets,
            walk::Scan::Bound => return Ok(Judged::Withheld(ReasonCode::Bound)),
            walk::Scan::Unresolvable => return Ok(Judged::Withheld(ReasonCode::Unresolvable)),
        };
        let mut withheld = None;
        for target in targets {
            let read = match target {
                HitKind::Existing { path, stat, .. } => Read::Path {
                    value: path,
                    stat: Some(stat),
                },
                HitKind::Absent { ancestor, rest } => Read::Write {
                    value: ancestor,
                    rest,
                },
                HitKind::Unresolvable => {
                    withheld.get_or_insert(ReasonCode::Unresolvable);
                    continue;
                }
                // A link's target is never a relative word.
                HitKind::Token { .. } => continue,
            };
            let judged = self.judge_in(fs, &read, budget, visiting)?;
            if !self.linked.contains(&read) {
                self.linked.push(read);
            }
            match judged {
                Judged::Open(more) => grants.extend(more),
                // A dangling link to nowhere withheld reads nothing.
                Judged::Unknown(_) => {}
                Judged::Withheld(code) => {
                    withheld.get_or_insert(code);
                }
            }
        }
        Ok(match withheld {
            Some(code) => Judged::Withheld(code),
            None => Judged::Open(grants),
        })
    }
}

/// Whether the rest of a write target is one or more plain names below its
/// ancestor (§3.4): separated by `/`, none `.` or `..`, none beginning with
/// `-` or `~`, each made of letters, digits, `_ . + , ^ # ~ -`, `%XX`
/// escapes and `$NAME` or `${NAME}` references (which other forms decode).
/// No glob, quote, space, control character, shell operator, `=`, `:` or
/// `@`.
pub(super) fn rest_is_plain(rest: &str) -> bool {
    let mut names = rest.split('/').filter(|name| !name.is_empty()).peekable();
    if names.peek().is_none() {
        return false;
    }
    names.all(|name| {
        if matches!(name, "." | "..") || name.starts_with(['-', '~']) {
            return false;
        }
        let mut i = 0;
        while i < name.len() {
            let tail = &name[i..];
            let c = tail.chars().next().unwrap_or('\0');
            if c == '%' {
                let b = tail.as_bytes();
                if b.len() < 3 || !b[1].is_ascii_hexdigit() || !b[2].is_ascii_hexdigit() {
                    return false;
                }
                i += 3;
            } else if c == '$' {
                match super::forms::var_ref(tail) {
                    Ok(Some((_, len))) => i += len,
                    Ok(None) | Err(_) => return false,
                }
            } else if c.is_alphanumeric()
                || matches!(c, '_' | '.' | '+' | ',' | '^' | '#' | '~' | '-')
            {
                i += c.len_utf8();
            } else {
                return false;
            }
        }
        true
    })
}

#[cfg(test)]
mod tests {
    use super::rest_is_plain;

    #[test]
    fn plain_rests() {
        for rest in [
            "out",
            "out/",
            "out/model.bin",
            "run_1/ckpt+2,a#b^c~",
            "EEG%20Exports/x",
            "$OUT/x",
            "${OUT}/x",
            "Müller/x",
            "a//b",
        ] {
            assert!(rest_is_plain(rest), "{rest}");
        }
        for rest in [
            "",
            "/",
            "../x",
            "a/./b",
            "-i",
            "~/x",
            "a b",
            "a*",
            "a?",
            "[a]",
            "{a,b}",
            "w'+'ard7/rec.edf",
            "open('x",
            "a=b",
            "a:b",
            "@x",
            "%s/rec.edf",
            "%2\u{e9}",
            "$(x)",
            "a;b",
            "a|b",
            "a\\b",
            "a\u{7}b",
        ] {
            assert!(!rest_is_plain(rest), "{rest}");
        }
    }
}
