// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch custody of the denylist boundary, moved out of `export/mod.rs`
//! as it was, so the launch and the predicate work on separate files
//! (docs/EXPORT_BOUNDARY.md §4). The launch judge (`custody::judge_launch`)
//! replaces what here is not kept.

use super::{
    ExportBoundary, REFUSAL_DETAIL, Stores, args_marked, refusal_reason, safe_job_component,
};
use crate::error::{Result, TrainError};
use crate::lineage_db::LineageDb;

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
/// every node's arguments and `source_args` included. A job launched before
/// the marker cutover that records none is judged first
/// ([`ExportBoundary::record_legacy_custody`]). When the custody is stricter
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
        boundary.record_legacy_custody(job_id)?;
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

    /// [`judge`](Self::judge) by `boundary` (a test's stores).
    #[cfg(test)]
    pub(crate) fn judged_by(
        boundary: &ExportBoundary<'_>,
        tenant: &crate::tenant::Tenant,
        args: serde_json::Value,
        source: serde_json::Value,
    ) -> Result<Self> {
        let class = boundary.launch_class(tenant, &args, Some(&source))?;
        Ok(Self {
            class,
            args,
            source,
        })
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
