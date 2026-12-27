// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The stores' side of the launch judge (docs/EXPORT_BOUNDARY.md §3.4): the
//! boundary answers [`crate::custody::Authorities`] with the same rules it
//! revalidates a job's grants and reads by at export time (§6.2), so a read
//! open at launch and one open at export are the same read.
//!
//! [`judge_by_stores`] is how a launch on this host asks them
//! (`custody::gate::StoreJudge`): the boundary over this host's lineage
//! index and registries, read-only.

use std::path::{Component, Path, PathBuf};
use std::rc::Rc;

use super::judge::{normal_hash, tenant_label_internal};
use super::snapshot::canonical;
use super::{ExportBoundary, Stores};
use crate::custody::{
    Answer, Authorities, Grant, HandleMatch, JobScope, NameMatch, Read, ReasonCode,
};
use crate::error::Result;
use crate::lineage_db::LineageDb;
use crate::tenant::Tenant;

/// Run `judge` with the [`Authorities`] of the stores `stores` names: the
/// export boundary over their lineage index (an empty index when there is
/// none yet, as on a fresh host) and their registries, opened read-only for
/// this one judgement. An error when a store cannot be read or the boundary
/// refuses (D6); the launch is then Restricted (`store`, §3.6).
pub fn judge_by_stores<T>(stores: &Stores, judge: impl FnOnce(&dyn Authorities) -> T) -> Result<T> {
    let lineage = match stores.open_lineage()? {
        Some(db) => db,
        None => LineageDb::empty()?,
    };
    let boundary = ExportBoundary::open(&lineage, stores)?;
    Ok(judge(&boundary))
}

/// The job a launch judged before the CLI mints it is judged as: no job
/// id is spelled so.
const NOT_YET_MINTED: &str = "launch-not-yet-minted";

impl ExportBoundary<'_> {
    /// Judge `value`, which a launch in `tenant` run in the folder `dir`
    /// hands its stages from `origin`, as the CLI that launch runs in will
    /// judge it (docs/EXPORT_BOUNDARY.md §3), with this boundary's answers
    /// and its job not yet minted. For a caller that hands a launch to the
    /// CLI (the web sidecar, §8): the CLI judges it again as it launches,
    /// with `--require-open`, and that judgement is the authority (§4.1).
    pub fn judge_launch_from(
        &self,
        tenant: &Tenant,
        origin: crate::custody::Origin,
        value: serde_json::Value,
        dir: &Path,
    ) -> crate::custody::Judgement {
        let env = crate::custody::gate::stage_env(&[]);
        let mut launch = crate::custody::gate::launch_base(None, &env);
        launch.cwd = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        // The CLI mints the job; until then it is a directory in the jobs
        // root that no job id names, so no other job's is taken for it.
        let job_id = NOT_YET_MINTED.to_string();
        let scope = JobScope {
            job_dir: self.jobs_dir.join(&job_id),
            job_id,
        };
        let inputs = crate::custody::LaunchInputs {
            values: vec![(origin, value)],
            ..Default::default()
        };
        crate::custody::judge::judge_launch(
            &crate::custody::judge::JudgeBase {
                launch: &launch,
                env: &env,
                scope: &scope,
                bounds: crate::custody::judge::Bounds::DEFAULT,
            },
            &inputs,
            tenant,
            self,
        )
    }
}

/// How many entries a directory read may hold before the symlinks inside it
/// cannot all be judged: the read is then `bound` (§3.4).
pub(crate) const DIR_SCAN_BOUND: usize = 65_536;

/// How deep a symlink inside a directory read is followed to another
/// directory read before the read is `bound`.
const LINK_DEPTH: u32 = 8;

/// Whether `path` lies in the launching job's own directory. A scope
/// without an absolute directory (a launch judged before its job exists)
/// owns nothing.
fn own_job(path: &Path, scope: &JobScope) -> bool {
    scope.job_dir.is_absolute() && path.starts_with(canonical(&scope.job_dir))
}

/// Whether `path` names `.` or `..`: such a path is granted nowhere.
fn has_dots(path: &Path) -> bool {
    path.components()
        .any(|c| matches!(c, Component::CurDir | Component::ParentDir))
}

impl ExportBoundary<'_> {
    fn path_at_depth(&self, path: &Path, scope: &JobScope, depth: u32) -> Result<Answer> {
        if !path.is_absolute() {
            return Ok(Answer::Withheld(ReasonCode::UnknownPath));
        }
        if has_dots(path) {
            // Granted nowhere, but what it resolves to may be withheld for
            // a restriction, which the answer must say (AL-G1).
            if let Ok(real) = std::fs::canonicalize(path)
                && let Some(reason) = self.path_fails(&real, Some(&scope.job_id))?
            {
                return Ok(Answer::Withheld(reason.code));
            }
            return Ok(Answer::Withheld(ReasonCode::UnknownPath));
        }
        let path = canonical(path);
        if let Some(reason) = self.path_fails(&path, Some(&scope.job_id))? {
            return Ok(Answer::Withheld(reason.code));
        }
        if path.is_dir()
            && let Some(code) = self.links_fail(&path, scope, depth)?
        {
            return Ok(Answer::Withheld(code));
        }
        if own_job(&path, scope) {
            return Ok(Answer::Open(Grant::OwnJob));
        }
        if let Some(grant) = self.record_grant(&path)? {
            return Ok(grant);
        }
        if let Some(root) = self.root_of(&path) {
            return Ok(Answer::Open(Grant::Root(root)));
        }
        // `path_fails` passed, so a job whose directory holds it is Open.
        if let Some(job) = self.owning_job(&path) {
            return Ok(Answer::Open(Grant::Job(job)));
        }
        Ok(Answer::Withheld(ReasonCode::UnknownPath))
    }

    /// The record grant for reading `path`: an allowed record at it (a file
    /// record's bytes unchanged since they were registered: the stat cache
    /// agrees, or their SHA-256 is recomputed), or an allowed directory
    /// record around it. `None` when no record holds it.
    fn record_grant(&self, path: &Path) -> Result<Option<Answer>> {
        for &index in self.registry.records_at(path) {
            if !self.record_allowed(index)? {
                continue;
            }
            let entry = &self.registry.records[index];
            let sha = entry.record.sha256.to_ascii_lowercase();
            if !entry.dir {
                let same = match std::fs::metadata(path) {
                    Ok(meta) => {
                        Some(crate::datasets_db::stat_identity(&meta))
                            == self.registry.stat_of(&sha)
                            || crate::datasets_db::compute_file_sha256(path)
                                .is_ok_and(|now| now.eq_ignore_ascii_case(&sha))
                    }
                    Err(_) => false,
                };
                if !same {
                    return Ok(Some(Answer::Withheld(ReasonCode::Drifted)));
                }
            }
            return Ok(Some(Answer::Open(Grant::Record {
                id: entry.record.id.clone(),
                sha256: sha,
            })));
        }
        for at in super::snapshot::around(path) {
            for &index in self.registry.records_at(at) {
                let entry = &self.registry.records[index];
                if entry.dir && self.record_allowed(index)? {
                    return Ok(Some(Answer::Open(Grant::Record {
                        id: entry.record.id.clone(),
                        sha256: entry.record.sha256.to_ascii_lowercase(),
                    })));
                }
            }
        }
        Ok(None)
    }

    /// Why a read of the directory `dir` reads what is not open through a
    /// symlink inside it, if it does: each link out of `dir` must be open on
    /// its own. More entries than [`DIR_SCAN_BOUND`] cannot be judged.
    fn links_fail(&self, dir: &Path, scope: &JobScope, depth: u32) -> Result<Option<ReasonCode>> {
        if depth >= LINK_DEPTH {
            return Ok(Some(ReasonCode::Bound));
        }
        let mut seen = 0usize;
        let mut links: Vec<PathBuf> = Vec::new();
        let mut pending = vec![dir.to_path_buf()];
        while let Some(at) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(&at) else {
                return Ok(Some(ReasonCode::Unjudgeable));
            };
            for entry in entries {
                seen += 1;
                if seen > DIR_SCAN_BOUND {
                    return Ok(Some(ReasonCode::Bound));
                }
                let Ok(entry) = entry else {
                    return Ok(Some(ReasonCode::Unjudgeable));
                };
                let Ok(kind) = entry.file_type() else {
                    return Ok(Some(ReasonCode::Unjudgeable));
                };
                if kind.is_symlink() {
                    links.push(entry.path());
                } else if kind.is_dir() {
                    pending.push(entry.path());
                }
            }
        }
        for link in links {
            let Ok(target) = std::fs::canonicalize(&link) else {
                return Ok(Some(ReasonCode::UnknownPath));
            };
            if target.starts_with(dir) {
                continue;
            }
            if let Answer::Withheld(code) = self.path_at_depth(&target, scope, depth + 1)? {
                return Ok(Some(code));
            }
        }
        Ok(None)
    }

    /// The first computing producer of `hash` that is allowed: the job a
    /// hash grant is through. Empty when it has no producer.
    fn via_job(&self, hash: &str) -> Result<String> {
        for job in self
            .lineage
            .computing_producers_of(hash)
            .map_err(super::refused)?
        {
            if self.job_allowed(&job)? {
                return Ok(job);
            }
        }
        Ok(String::new())
    }

    /// The hash of every artifact sidecar in the job directories, which
    /// `blut artifact inspect` resolves a prefix against (a running job's
    /// included), read once per boundary and at most [`DIR_SCAN_BOUND`]
    /// directory entries. An error past them, or when a job's `stages`
    /// folder or a sidecar that exists cannot be read or parsed: the launch
    /// is then Restricted (`store`, §3.6).
    fn sidecar_hashes(&self) -> Result<Rc<Vec<String>>> {
        if let Some(hashes) = &self.memo().borrow().sidecar_hashes {
            return Ok(Rc::clone(hashes));
        }
        let hashes = Rc::new(
            crate::framework::lineage::sidecar_hashes_under(&self.jobs_dir, DIR_SCAN_BOUND)
                .map_err(|error| super::refused(format!("the artifact sidecars: {error}")))?,
        );
        self.memo().borrow_mut().sidecar_hashes = Some(Rc::clone(&hashes));
        Ok(hashes)
    }

    /// The longest of `names` that `rest` begins with, ending where a name
    /// may end.
    fn longest_prefix(rest: &str, names: impl Iterator<Item = String>) -> Option<String> {
        names
            .filter(|name| {
                rest.starts_with(name.as_str())
                    && !rest[name.len()..]
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '@'))
            })
            .max_by_key(String::len)
    }
}

impl Authorities for ExportBoundary<'_> {
    fn path(&self, path: &Path, scope: &JobScope) -> Result<Answer> {
        self.path_at_depth(path, scope, 0)
    }

    fn write_target(&self, ancestor: &Path, rest: &str, scope: &JobScope) -> Result<Answer> {
        let rest_ok = !rest.is_empty()
            && !Path::new(rest).is_absolute()
            && !has_dots(Path::new(rest))
            && !rest
                .chars()
                .any(|c| c.is_control() || matches!(c, '*' | '?' | '['));
        if !ancestor.is_absolute() {
            return Ok(Answer::Withheld(ReasonCode::Unresolvable));
        }
        // The ancestor as the kernel resolves it, its symlinks and dots
        // included: a target that cannot be judged still answers with the
        // restriction it reaches into (AL-G1), and a record registered
        // through a symlinked folder is found at its real path.
        let dotted = has_dots(ancestor);
        let ancestor = std::fs::canonicalize(ancestor).unwrap_or_else(|_| canonical(ancestor));
        if dotted || !rest_ok {
            // Granted nowhere; a glob or `..` may reach anything inside the
            // ancestor.
            if !has_dots(&ancestor)
                && let Some(reason) = self.path_fails(&ancestor, Some(&scope.job_id))?
            {
                return Ok(Answer::Withheld(reason.code));
            }
            return Ok(Answer::Withheld(ReasonCode::Unresolvable));
        }
        let target = ancestor.join(rest);
        if let Some(reason) = self.path_fails(&target, Some(&scope.job_id))? {
            return Ok(Answer::Withheld(reason.code));
        }
        if own_job(&ancestor, scope) {
            return Ok(Answer::Open(Grant::OwnJob));
        }
        if let Some(root) = self.root_of(&ancestor) {
            return Ok(Answer::Open(Grant::Root(root)));
        }
        for at in ancestor.ancestors() {
            for &index in self.registry.records_at(at) {
                let entry = &self.registry.records[index];
                if entry.dir && self.record_allowed(index)? {
                    return Ok(Answer::Open(Grant::Record {
                        id: entry.record.id.clone(),
                        sha256: entry.record.sha256.to_ascii_lowercase(),
                    }));
                }
            }
        }
        Ok(Answer::Withheld(ReasonCode::UnknownPath))
    }

    fn job(&self, id: &str, scope: &JobScope) -> Result<Answer> {
        if id == scope.job_id {
            return Ok(Answer::Open(Grant::OwnJob));
        }
        let reasons = self.job_reasons(id)?;
        Ok(match reasons.first() {
            None => Answer::Open(Grant::Job(id.to_string())),
            Some(first) if first.code == ReasonCode::UnknownJob => {
                Answer::Withheld(ReasonCode::UnknownJob)
            }
            Some(_) => Answer::Withheld(ReasonCode::WithheldJob),
        })
    }

    fn hash(&self, hash: &str) -> Result<Answer> {
        let hash = normal_hash(hash);
        let judged = self.hash_judgement(&hash)?;
        // The most severe reason: bytes that are a clinical record and also
        // unknown are withheld for the restriction (AL-G4).
        Ok(match super::judge::most_severe(&judged.content) {
            None => Answer::Open(Grant::Hash {
                via_job: self.via_job(&hash)?,
                h: hash,
            }),
            Some(first) => Answer::Withheld(first.code),
        })
    }

    fn record(&self, id: &str) -> Result<Answer> {
        Ok(match self.registry.by_id(id) {
            None => Answer::Withheld(ReasonCode::UnknownHandle),
            Some(index) if self.record_allowed(index)? => {
                let record = &self.registry.records[index].record;
                Answer::Open(Grant::Record {
                    id: record.id.clone(),
                    sha256: record.sha256.to_ascii_lowercase(),
                })
            }
            Some(_) => Answer::Withheld(ReasonCode::RestrictedRecord),
        })
    }

    fn model(&self, tenant: &Tenant, hash: &str) -> Result<Answer> {
        let label = tenant.to_string();
        if !tenant_label_internal(&label) {
            return Ok(Answer::Withheld(ReasonCode::Tenant));
        }
        let hash = normal_hash(hash);
        if !self.models.tenants_of(&hash).contains(&label) {
            return Ok(Answer::Withheld(ReasonCode::UnknownHandle));
        }
        self.hash(&hash)
    }

    fn url(&self, url: &str) -> Result<Answer> {
        Ok(match self.url_prefix_of(url) {
            Some(prefix) => Answer::Open(Grant::Url(prefix)),
            None => Answer::Withheld(ReasonCode::UnknownRemote),
        })
    }

    fn handle(&self, scheme: &str, rest: &str, tenant: &Tenant) -> Result<Option<HandleMatch>> {
        let label = tenant.to_string();
        Ok(match scheme {
            "dataset://" => Self::longest_prefix(rest, self.registry.binding_names(&label))
                .and_then(|name| {
                    let (base, version) = name.rsplit_once('@')?;
                    let (sha, index) = self.registry.binding(&label, base, version)?;
                    let mut reads = vec![Read::Hash {
                        value: sha.to_string(),
                    }];
                    if let Some(index) = index {
                        reads.push(Read::Record {
                            value: self.registry.records[index].record.id.clone(),
                        });
                    }
                    Some(HandleMatch {
                        len: name.len(),
                        reads,
                    })
                }),
            "model://" | "model-path://" => {
                Self::longest_prefix(rest, self.models.pointer_names(&label)).and_then(|name| {
                    let (base, alias) = name.rsplit_once('@')?;
                    let hash = self.models.pointer(&label, base, alias)?;
                    Some(HandleMatch {
                        len: name.len(),
                        reads: vec![Read::Model {
                            value: hash.to_string(),
                        }],
                    })
                })
            }
            "run://" => rest
                .get(..25)
                .filter(|id| crate::lineage_db::bridge::is_job_id(id))
                .map(|id| HandleMatch {
                    len: id.len(),
                    reads: vec![Read::Run {
                        value: id.to_string(),
                    }],
                }),
            _ => None,
        })
    }

    fn hashes_known_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        let prefix = prefix.to_ascii_lowercase();
        if prefix.is_empty() || !prefix.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Ok(Vec::new());
        }
        let mut out = self
            .lineage
            .hashes_known_with_prefix(&prefix)
            .map_err(super::refused)?;
        out.extend(self.registry.shas_with_prefix(&prefix));
        out.extend(self.models.hashes_with_prefix(&prefix));
        // A running job's artifacts are in no index yet, and `blut artifact
        // inspect` finds them by their sidecars (G9).
        out.extend(
            self.sidecar_hashes()?
                .iter()
                .filter(|hash| hash.starts_with(&prefix))
                .cloned(),
        );
        out.sort();
        out.dedup();
        Ok(out)
    }

    fn jobs_with_prefix(&self, prefix: &str) -> Result<Vec<String>> {
        if prefix.is_empty() {
            return Ok(Vec::new());
        }
        let entries = match std::fs::read_dir(&self.jobs_dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => {
                return Err(crate::error::TrainError::other(format!(
                    "list {}: {error}",
                    self.jobs_dir.display()
                )));
            }
        };
        let mut out = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|error| {
                crate::error::TrainError::other(format!(
                    "list {}: {error}",
                    self.jobs_dir.display()
                ))
            })?;
            if let Some(name) = entry.file_name().to_str()
                && name.starts_with(prefix)
            {
                out.push(name.to_string());
            }
        }
        out.sort();
        Ok(out)
    }

    fn names_in(&self, text: &str) -> Result<Vec<NameMatch>> {
        Ok(self
            .registry
            .names_in(text)
            .into_iter()
            .map(|(start, end, index)| NameMatch {
                start,
                end,
                record_id: self.registry.records[index].record.id.clone(),
            })
            .collect())
    }
}
