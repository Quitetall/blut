// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch custody of the denylist boundary, moved out of `export/mod.rs`
//! as it was, so the launch and the predicate work on separate files
//! (docs/EXPORT_BOUNDARY.md §4). The launch judge (`custody::judge_launch`)
//! replaces what here is not kept.
//!
//! Until it lands, [`ExportBoundary::launch_class`] asks the predicate's
//! authorities ([`crate::custody::Authorities`]) about every argument leaf
//! that names a read, with the denylist's reach: a leaf is Restricted when
//! the authorities withhold what it names for a restriction (a marker, a
//! tenant, a restricted record, a withheld job, drifted bytes), or when it
//! names a registry handle that resolves to nothing. A read they do not
//! know stays as the denylist judged it; the launch judge closes that.

use std::path::{Path, PathBuf};

use super::{
    ExportBoundary, REFUSAL_DETAIL, Stores, args_marked, refusal_reason, safe_job_component,
};
use crate::custody::{Answer, Authorities, JobScope, Read, ReasonCode};
use crate::error::{Result, TrainError};
use crate::lineage_db::LineageDb;

/// The schemes a registry handle is spelled with.
const HANDLES: [&str; 4] = ["dataset://", "model://", "model-path://", "run://"];

/// Whether the authorities' `answer` restricts a launch under the
/// denylist's reach (module docs): withheld for anything but not knowing it.
fn restricts(answer: &Answer) -> bool {
    match answer {
        Answer::Open(_) => false,
        Answer::Withheld(code) => !matches!(
            code,
            ReasonCode::UnknownPath
                | ReasonCode::UnknownHash
                | ReasonCode::UnknownJob
                | ReasonCode::UnknownRemote
                | ReasonCode::Unresolvable
        ),
    }
}

/// Every string an argument tree holds, its keys included.
fn leaves<'a>(value: &'a serde_json::Value, out: &mut Vec<&'a str>) {
    match value {
        serde_json::Value::String(text) => out.push(text),
        serde_json::Value::Array(items) => items.iter().for_each(|item| leaves(item, out)),
        serde_json::Value::Object(map) => {
            for (key, item) in map {
                out.push(key);
                leaves(item, out);
            }
        }
        _ => {}
    }
}

impl ExportBoundary<'_> {
    /// Whether a launch with `args` in the default tenant (a web launch's)
    /// would carry restricted data off the launching view
    /// ([`launch_restricted_in`](Self::launch_restricted_in)).
    pub fn launch_restricted(&self, args: &serde_json::Value) -> Result<bool> {
        self.launch_restricted_in(&crate::tenant::Tenant::default(), args)
    }

    /// Whether a launch in `tenant` with `args`, run in this process's
    /// folder, would carry restricted data off the launching view: a
    /// restriction marker in them, or a leaf that names a read the
    /// authorities do not open (the module doc).
    pub fn launch_restricted_in(
        &self,
        tenant: &crate::tenant::Tenant,
        args: &serde_json::Value,
    ) -> Result<bool> {
        let cwd = std::env::current_dir().ok();
        self.launch_restricted_from(tenant, args, cwd.as_deref())
    }

    /// [`launch_restricted_in`](Self::launch_restricted_in) for a launch
    /// that runs in the folder `dir`: a relative path in `args` names a path
    /// there.
    pub fn launch_restricted_in_dir(
        &self,
        tenant: &crate::tenant::Tenant,
        args: &serde_json::Value,
        dir: &Path,
    ) -> Result<bool> {
        self.launch_restricted_from(tenant, args, Some(dir))
    }

    fn launch_restricted_from(
        &self,
        tenant: &crate::tenant::Tenant,
        args: &serde_json::Value,
        cwd: Option<&Path>,
    ) -> Result<bool> {
        if args_marked(args) {
            return Ok(true);
        }
        let scope = JobScope {
            job_id: String::new(),
            job_dir: PathBuf::new(),
        };
        let mut texts = Vec::new();
        leaves(args, &mut texts);
        for text in texts {
            if self.leaf_restricted(tenant, text, cwd, &scope)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether one argument leaf names a read the authorities do not open.
    fn leaf_restricted(
        &self,
        tenant: &crate::tenant::Tenant,
        text: &str,
        cwd: Option<&Path>,
        scope: &JobScope,
    ) -> Result<bool> {
        let open = |answer: Answer| !restricts(&answer);
        // Schemes match in any case; ASCII folding keeps every offset.
        let folded = text.to_ascii_lowercase();
        for scheme in HANDLES {
            for (at, _) in folded.match_indices(scheme) {
                let rest = &text[at + scheme.len()..];
                let Some(found) = self.handle(scheme, rest, tenant)? else {
                    return Ok(true);
                };
                for read in found.reads {
                    let opened = match read {
                        Read::Hash { value } => open(self.hash(&value)?),
                        Read::Record { value } => open(self.record(&value)?),
                        Read::Model { value } => open(self.model(tenant, &value)?),
                        Read::Run { value } => open(self.job(&value, scope)?),
                        _ => false,
                    };
                    if !opened {
                        return Ok(true);
                    }
                }
            }
        }
        // Every URL in the leaf (AL-G3), not only the first. A `file` URL
        // names a path on this host (its host empty or `localhost`) or on
        // another, which is not judged here and restricts.
        for (at, _) in text.match_indices("://") {
            if HANDLES
                .iter()
                .any(|scheme| folded[..at + 3].ends_with(scheme))
            {
                continue;
            }
            let start = text[..at]
                .rfind(|c: char| !(c.is_ascii_alphanumeric() || "+-.".contains(c)))
                .map_or(0, |i| i + 1);
            let url = text[start..].split_whitespace().next().unwrap_or_default();
            let scheme = folded[start..at].to_string();
            let opened = if scheme == "file" {
                let rest = &url[scheme.len() + 3..];
                let (host, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
                if !(host.is_empty() || host.eq_ignore_ascii_case("localhost")) || path.is_empty() {
                    false
                } else {
                    let path = crate::custody::roots::percent_decode(path)
                        .unwrap_or_else(|| path.to_string());
                    !self.path_restricted(&path, cwd, scope)?
                }
            } else {
                open(self.url(url)?)
            };
            if !opened {
                return Ok(true);
            }
        }
        if (text.starts_with('/') || text.starts_with('~') || text.contains(['/', '\\']))
            && self.path_restricted(text, cwd, scope)?
        {
            return Ok(true);
        }
        // An absolute path inside the leaf, after a separator (`--data=/x`,
        // `a:/x`, `"/x"`): judged as the whole leaf would be (AL-G2). A
        // `//` begins a URL's authority, judged above.
        for (at, _) in text.match_indices(['/', '~']) {
            let after = &text[at..];
            let starts = at > 0
                && text[..at]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_whitespace() || "=:,;'\"([{<@".contains(c))
                && (after.starts_with('/') || after.starts_with("~/"))
                && !after.starts_with("//");
            if !starts {
                continue;
            }
            let end = after
                .find(|c: char| c.is_whitespace() || ",;'\")]}>".contains(c))
                .unwrap_or(after.len());
            if self.path_restricted(&after[..end], cwd, scope)? {
                return Ok(true);
            }
        }
        for run in text
            .split(|c: char| !c.is_ascii_hexdigit())
            .filter(|run| run.len() >= 12)
        {
            for hash in self.hashes_known_with_prefix(run)? {
                if !open(self.hash(&hash)?) {
                    return Ok(true);
                }
            }
        }
        for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-')) {
            if crate::lineage_db::bridge::is_job_id(word) && !open(self.job(word, scope)?) {
                return Ok(true);
            }
        }
        for name in self.names_in(text)? {
            if !open(self.record(&name.record_id)?) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether the path `text` names is a read the authorities do not open:
    /// an existing path by [`Authorities::path`], an absolute one not there
    /// yet as a write below its nearest existing ancestor. A relative text
    /// that names nothing under `cwd` is not a path.
    fn path_restricted(&self, text: &str, cwd: Option<&Path>, scope: &JobScope) -> Result<bool> {
        let open = |answer: Answer| !restricts(&answer);
        let (path, relative) = match text.strip_prefix("~/") {
            Some(rest) => match std::env::var_os("HOME") {
                Some(home) => (PathBuf::from(home).join(rest), false),
                None => return Ok(true),
            },
            None if Path::new(text).is_absolute() => (PathBuf::from(text), false),
            None => match cwd {
                Some(cwd) => (cwd.join(text), true),
                None => return Ok(false),
            },
        };
        if std::fs::symlink_metadata(&path).is_ok() {
            let path = std::fs::canonicalize(&path).unwrap_or(path);
            return Ok(!open(self.path(&path, scope)?));
        }
        if relative {
            return Ok(false);
        }
        let Some(ancestor) = path.ancestors().skip(1).find(|at| at.exists()) else {
            return Ok(true);
        };
        let Ok(rest) = path.strip_prefix(ancestor) else {
            return Ok(true);
        };
        Ok(!open(self.write_target(
            ancestor,
            &rest.to_string_lossy(),
            scope,
        )?))
    }

    /// The custody of a launch in `tenant` with `args` (and, for a recipe,
    /// the arguments it was given, `source_args`): Restricted when the tenant
    /// is restricted or the arguments carry a restriction marker or name a
    /// read the authorities do not open
    /// ([`launch_restricted_in`](Self::launch_restricted_in)).
    pub fn launch_class(
        &self,
        tenant: &crate::tenant::Tenant,
        args: &serde_json::Value,
        source_args: Option<&serde_json::Value>,
    ) -> Result<blut_types::trust::DataClass> {
        let mut restricted = tenant.is_restricted() || self.launch_restricted_in(tenant, args)?;
        if let Some(source) = source_args {
            restricted |= self.launch_restricted_in(tenant, source)?;
        }
        Ok(if restricted {
            blut_types::trust::DataClass::Restricted
        } else {
            blut_types::trust::DataClass::Internal
        })
    }
}

/// The custody of a launch on this host (docs/EXPORT_BOUNDARY.md §2.8):
/// [`ExportBoundary::launch_class`] over this host's stores, read-only.
/// Restricted when the stores cannot be read or judged (fail closed), with a
/// warning that names why: such a run gets no notification, tracking mirror,
/// metrics scrape or remote stage-cache tier, and no part of it is placed off
/// this machine, whatever its arguments. The
/// launch writes it to its job directory's custody marker
/// (`blut_types::trust::CUSTODY_MARKER`), which the sidecars obey, and a
/// Restricted launch attaches no remote stage-cache tier.
pub fn launch_custody(
    tenant: &crate::tenant::Tenant,
    args: &serde_json::Value,
    source_args: Option<&serde_json::Value>,
) -> blut_types::trust::DataClass {
    let judged = || -> Result<blut_types::trust::DataClass> {
        if tenant.is_restricted() || args_marked(args) || source_args.is_some_and(args_marked) {
            return Ok(blut_types::trust::DataClass::Restricted);
        }
        let stores = Stores::from_env()?;
        let lineage = match stores.open_lineage()? {
            Some(db) => db,
            None => LineageDb::empty()?,
        };
        ExportBoundary::open(&lineage, &stores)?.launch_class(tenant, args, source_args)
    };
    REFUSAL_DETAIL.with(|slot| slot.borrow_mut().take());
    judged().unwrap_or_else(|error| {
        tracing::warn!(
            "launch custody: Restricted, because the export boundary could not judge this \
             launch ({}); the run gets no notifications, tracking mirror, metrics scrape or \
             remote stage-cache tier, and no part of it is placed off this machine",
            refusal_reason(&error)
        );
        blut_types::trust::DataClass::Restricted
    })
}

/// Refuse a launch that sends its whole plan off the box (`--launcher cloud`,
/// k8s) when its tenant or launch `custody` keeps it on this machine, by the
/// one custody rule ([`blut_types::trust::custody_allows_off_box`]). `what`
/// opens the refusal (`k8s cannot submit 'x'`).
pub fn require_off_box(
    tenant: &crate::tenant::Tenant,
    custody: blut_types::trust::DataClass,
    what: &str,
) -> Result<()> {
    if blut_types::trust::custody_allows_off_box(tenant, custody) {
        return Ok(());
    }
    Err(TrainError::other(format!(
        "{what}: its tenant '{tenant}' or its launch custody is restricted, and restricted \
         data never leaves this machine. Nothing ran"
    )))
}

/// Refuse a launch to `target` that runs the whole plan off this machine
/// (slurm, ray, k8s, cloud:
/// [`LaunchTarget::runs_plan_off_box`](crate::config::launcher::LaunchTarget::runs_plan_off_box))
/// when its tenant or launch `custody` keeps it here ([`require_off_box`]).
/// Every other target places each stage by itself. `what` names the launch
/// (`'train'`, `` `plan resume` of <job> ``).
pub fn require_placeable(
    tenant: &crate::tenant::Tenant,
    custody: blut_types::trust::DataClass,
    target: crate::config::launcher::LaunchTarget,
    what: &str,
) -> Result<()> {
    if !target.runs_plan_off_box() {
        return Ok(());
    }
    require_off_box(
        tenant,
        custody,
        &format!("--launcher {} cannot place {what}", target.as_str()),
    )
}

/// What a launch of `plan` is judged by beside its recipe arguments: every
/// argument the plan gives a stage
/// ([`CompiledPlan::launch_args`](crate::framework::plan::CompiledPlan):
/// each node's and each map template's), and the `source_args` the launch
/// was given.
pub(crate) fn plan_judged_args(
    plan: &crate::framework::plan::CompiledPlan,
    source_args: Option<&serde_json::Value>,
) -> serde_json::Value {
    let mut judged = vec![plan.launch_args()];
    judged.extend(source_args.cloned());
    serde_json::Value::Array(judged)
}

/// The custody a resumed job runs under, recorded in its job directory: the
/// stricter of what the directory records ([`crate::jobs::recorded_custody_in`],
/// the sidecars' rule) and the boundary's judgement of the `plan` it resumes,
/// every node's arguments and `source_args` included. When the custody is stricter
/// than the job's marker, the marker is rewritten, so the sidecars relay the
/// resumed run's lines under the custody its nodes run under. Restricted
/// when the stores cannot be judged.
pub(crate) fn resume_custody(
    job_id: &str,
    tenant: &crate::tenant::Tenant,
    plan: &crate::framework::plan::CompiledPlan,
    source_args: Option<&serde_json::Value>,
) -> blut_types::trust::DataClass {
    use blut_types::trust::DataClass;
    let judged = || -> Result<DataClass> {
        let stores = Stores::from_env()?;
        let lineage = match stores.open_lineage()? {
            Some(db) => db,
            None => LineageDb::empty()?,
        };
        let boundary = ExportBoundary::open(&lineage, &stores)?;
        let recorded = crate::jobs::recorded_custody_in(&stores.jobs, job_id)
            .map_or(DataClass::Restricted, |custody| custody.class);
        let fresh = boundary.launch_class(
            tenant,
            plan.exec_view().recipe_args,
            Some(&plan_judged_args(plan, source_args)),
        )?;
        Ok(fresh.stricter(recorded))
    };
    let custody = judged().unwrap_or_else(|_| {
        tracing::warn!(
            "resume {job_id}: the export boundary cannot judge this host's stores; the job \
             resumes restricted and nothing of it leaves this machine"
        );
        DataClass::Restricted
    });
    let recorded = crate::paths::jobs_dir()
        .map(|jobs| jobs.join(job_id))
        .ok()
        .filter(|dir| safe_job_component(job_id) && dir.is_dir())
        .map(|dir| crate::jobs::record_custody_at(&dir, custody));
    if let Some(Err(error)) = recorded {
        tracing::warn!("resume {job_id}: could not record its custody: {error}");
    }
    custody
}

/// A launch's custody and everything it judged (docs/EXPORT_BOUNDARY.md,
/// launch custody): built only by judging, so no launch path can record a
/// class it did not compute. The launch writes both to its job directory
/// (`jobs::write_launch_markers`): the class to the custody marker the
/// sidecars obey, the arguments to `launch-args.json`, which an export reads
/// as the run's arguments (J2, J4), so it judges the run by what its launch
/// was judged by.
#[derive(Clone, Debug)]
pub(crate) struct LaunchCustody {
    class: blut_types::trust::DataClass,
    args: serde_json::Value,
    source: serde_json::Value,
}

impl LaunchCustody {
    /// Judge a launch in `tenant` that gives its stages `args`, given
    /// `source` ([`launch_custody`], over this host's stores).
    pub(crate) fn judge(
        tenant: &crate::tenant::Tenant,
        args: serde_json::Value,
        source: serde_json::Value,
    ) -> Self {
        let class = launch_custody(tenant, &args, Some(&source));
        Self {
            class,
            args,
            source,
        }
    }

    /// A launch whose arguments could not be put to the boundary:
    /// Restricted (fail closed), and nothing recorded for an export to read.
    pub(crate) fn unjudged() -> Self {
        Self {
            class: blut_types::trust::DataClass::Restricted,
            args: serde_json::Value::Null,
            source: serde_json::Value::Null,
        }
    }

    /// The class the launch was judged to read.
    pub(crate) fn class(&self) -> blut_types::trust::DataClass {
        self.class
    }

    /// What the job directory's `launch-args.json` records: every argument
    /// judged.
    pub(crate) fn record(&self) -> serde_json::Value {
        serde_json::json!({ "args": self.args, "source": self.source })
    }
}
