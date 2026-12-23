// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export boundary (ADR 0061, ADR 0096): one fail-closed predicate for
//! everything that leaves the machine.
//!
//! Restricted (clinical) data never leaves the box through an export or a
//! cloud-surfaced view. Every such view asks one question,
//! [`ExportBoundary::allows`], about each thing it would name, and the
//! predicate asks every authority every time: the runs that produced the
//! bytes and their tenants (the lineage index, the job directory's tenant
//! marker, the run ledger), what those runs were given and read (argument
//! markers, pinned datasets, models, other runs, paths, edge inputs), the
//! dataset registry (restricted metadata, a pin into a restricted tenant)
//! through the hash bridge, and the model registry. An error from any of them
//! refuses the whole view; nothing is ever partly shown. The rule, the
//! authorities and the surfaces are documented in `docs/EXPORT_BOUNDARY.md`.
//!
//! Each export view exists once, on the boundary ([`ExportBoundary::graph`],
//! [`card`](ExportBoundary::card), [`trace`](ExportBoundary::trace),
//! [`diff`](ExportBoundary::diff), [`catalog`](ExportBoundary::catalog)), and
//! the CLI, the web sidecar and the experiment views share it. A view answers
//! [`Found::NotFound`] for what is unknown and for what is withheld alike, so
//! no answer tells a reader that restricted data exists.
//!
//! A boundary is built for one command or one request: it memoizes its
//! judgements, and a store changed since it was opened is not seen.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::error::{Result, TrainError};
use crate::lineage_db::LineageDb;

mod judge;
mod redact;
mod snapshot;
#[doc(hidden)]
pub mod surfaces;
mod tree;
mod views;

#[cfg(test)]
mod tests;

pub use judge::args_marked;
pub(crate) use judge::minted_before_cutover;
pub use redact::WITHHELD;
pub use views::TraceView;

use snapshot::{ModelSnapshot, RegistrySnapshot};

/// The one text every export refusal shows. Details go to local tracing
/// only: a store path or an id in an error is a leak.
pub const EXPORT_REFUSED: &str = "export refused";

/// Job ids minted from this time on (UTC, `YYYYMMDD-HHMMSS`) must carry a
/// tenant marker in their job directory: one without is withheld. Older jobs
/// fall back to the tenant the lineage index recorded (D5). The sidecars
/// read the same cutover for both job markers
/// ([`blut_types::trust::MARKER_CUTOVER`]).
pub const TENANT_MARKER_CUTOVER: &str = blut_types::trust::MARKER_CUTOVER;

thread_local! {
    /// The detail of this thread's latest refusal, for a local caller that
    /// must say why it fell back ([`launch_custody`]). Never part of an
    /// export.
    static REFUSAL_DETAIL: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The refusal of a whole view: [`EXPORT_REFUSED`], with `detail` logged.
pub(crate) fn refused(detail: impl std::fmt::Display) -> TrainError {
    let detail = detail.to_string();
    tracing::debug!("export refused: {detail}");
    // A refusal refused again keeps its first, telling detail.
    if detail != EXPORT_REFUSED {
        REFUSAL_DETAIL.with(|slot| *slot.borrow_mut() = Some(detail));
    }
    TrainError::other(EXPORT_REFUSED)
}

/// Why `error` refused: the detail its refusal logged when it is one (and
/// was raised on this thread since [`REFUSAL_DETAIL`] was last cleared),
/// else its text. For a local view, never an export.
fn refusal_reason(error: &TrainError) -> String {
    let detail = REFUSAL_DETAIL.with(|slot| slot.borrow_mut().take());
    match detail {
        Some(detail) if error.to_string() == EXPORT_REFUSED => detail,
        _ => error.to_string(),
    }
}

/// Where the stores an export reads live. [`Stores::from_env`] is the one
/// resolver, so a command and the web sidecar cannot ask two different
/// registries.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stores {
    /// The lineage index (`lineage.db`).
    pub lineage: PathBuf,
    /// The dataset registry.
    pub datasets: PathBuf,
    /// The model registry (`registry.db`).
    pub models: PathBuf,
    /// The job directories.
    pub jobs: PathBuf,
    /// The run ledger.
    pub run_ledger: PathBuf,
}

impl Stores {
    /// This host's stores, as every command resolves them. Nothing is
    /// created: a GET of the web sidecar must leave an empty home empty.
    pub fn from_env() -> Result<Self> {
        // `registry_db::registry_db_path`, without creating its folder.
        let models =
            match std::env::var_os("BLUT_REGISTRY_DB") {
                Some(path) => PathBuf::from(path),
                None => match crate::paths::state_root() {
                    Some(root) => root.join("registry.db"),
                    None => crate::paths::store_default(crate::paths::Store::Registry).ok_or_else(
                        || TrainError::other("data directory unknown; set $BLUT_REGISTRY_DB"),
                    )?,
                },
            };
        Ok(Self {
            lineage: crate::paths::data_dir()?.join("lineage.db"),
            datasets: crate::datasets_db::registry_location()?,
            models,
            jobs: crate::paths::jobs_dir()?,
            run_ledger: crate::run_ledger::RunLedger::default_path()?,
        })
    }

    /// The stores of a data directory `root`, laid out as
    /// `$BLUT_TRAIN_DATA_DIR` lays them out (tests, `blut web --data-dir`).
    pub fn under(root: &Path) -> Self {
        Self {
            lineage: root.join("lineage.db"),
            datasets: root.join("conversations.db"),
            models: root.join("registry.db"),
            jobs: root.join("train-jobs"),
            run_ledger: root.join("run-ledger.jsonl"),
        }
    }

    /// Open the lineage index read-only: `None` when there is none.
    pub fn open_lineage(&self) -> Result<Option<LineageDb>> {
        LineageDb::open_read_only_at(&self.lineage).map_err(refused)
    }
}

/// What an export judges.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub enum Subject<'a> {
    /// A content id, a model hash or a file SHA-256: judged in both domains.
    Hash(&'a str),
    /// A job: its job directory and its run in the lineage index.
    Job(&'a str),
    /// A record of the dataset registry.
    Dataset(&'a crate::datasets_db::DatasetRecord),
    /// A model registered under `tenant`.
    Model { tenant: &'a str, hash: &'a str },
    /// An experiment declared under `tenant`.
    Experiment { tenant: &'a str },
    /// A bare tenant label: a cost row, a ledger record, a hold reason.
    Tenant(&'a str),
}

/// What an export view found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Found<T> {
    /// The one thing asked for, judged exportable.
    Shown(T),
    /// Several exportable things match; their 16-character prefixes. What is
    /// withheld is neither listed nor counted.
    Ambiguous(Vec<String>),
    /// Unknown, or withheld: the same answer for both.
    NotFound,
}

/// The judgement of one hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HashVerdict {
    /// It may be named in an export.
    pub(crate) name_ok: bool,
    /// Its bytes are restricted data: a run that reads them is tainted.
    pub(crate) content_restricted: bool,
}

impl HashVerdict {
    pub(crate) const WITHHELD: Self = Self {
        name_ok: false,
        content_restricted: true,
    };
}

#[derive(Default)]
struct Memo {
    hashes: HashMap<String, HashVerdict>,
    jobs: HashMap<String, bool>,
    hashes_in_progress: HashSet<String>,
    jobs_in_progress: HashSet<String>,
    /// Whether each job is clean apart from its reads of the job
    /// directories as a whole (`ExportBoundary::job_clean_apart`).
    jobs_apart: HashMap<String, bool>,
    jobs_apart_in_progress: HashSet<String>,
    /// The directories in the job directories, read on first use.
    job_dirs: Option<Vec<Option<String>>>,
    /// The run ledger's tenant of each run, read on first use.
    ledger: Option<HashMap<String, String>>,
    /// Whether the registry withholds a record no artifact with a known file
    /// list accounts for (D2), computed on first use.
    unattributed: Option<bool>,
    /// Whether each registry record of the snapshot may be named.
    records: HashMap<usize, bool>,
    /// Whether running text may show each absolute path judged.
    paths: HashMap<String, bool>,
    /// Whether running text may show each run of hex judged.
    hex_runs: HashMap<String, bool>,
}

/// The export boundary over one lineage index: see the module docs.
pub struct ExportBoundary<'db> {
    lineage: &'db LineageDb,
    bridge: bool,
    registry: RegistrySnapshot,
    models: ModelSnapshot,
    jobs_dir: PathBuf,
    /// `jobs_dir` as the stores name it, for paths recorded before it was
    /// canonical.
    jobs_dir_given: PathBuf,
    run_ledger: PathBuf,
    memo: RefCell<Memo>,
}

impl<'db> ExportBoundary<'db> {
    /// The boundary over `lineage`, reading the other stores at `stores`
    /// read-only. Refused when a store cannot be read, and when the
    /// registry is missing although an indexed run read a pinned dataset
    /// (D6): with no registry nothing could judge those bytes.
    pub fn open(lineage: &'db LineageDb, stores: &Stores) -> Result<Self> {
        let bridge = lineage.bridge_present().map_err(refused)?;
        let registry = RegistrySnapshot::load(&stores.datasets).map_err(refused)?;
        if !registry.present && bridge && lineage.any_pin_read().map_err(refused)? {
            return Err(refused(format!(
                "the dataset registry at {} is missing, and an indexed run read a pinned dataset",
                stores.datasets.display()
            )));
        }
        let models = ModelSnapshot::load(&stores.models).map_err(refused)?;
        let jobs_dir = std::fs::canonicalize(&stores.jobs).unwrap_or_else(|_| stores.jobs.clone());
        Ok(Self {
            lineage,
            bridge,
            registry,
            models,
            jobs_dir,
            jobs_dir_given: stores.jobs.clone(),
            run_ledger: stores.run_ledger.clone(),
            memo: RefCell::new(Memo::default()),
        })
    }

    /// The lineage index this boundary judges. A [`crate::lineage_db::Visibility::Export`]
    /// view refuses a boundary built over another index.
    pub fn lineage(&self) -> &'db LineageDb {
        self.lineage
    }

    /// THE predicate: whether an export may name `subject`. Asks every
    /// authority (module docs); an error refuses the view.
    pub fn allows(&self, subject: Subject<'_>) -> Result<bool> {
        match subject {
            Subject::Hash(hash) => Ok(self.hash_verdict(hash)?.name_ok),
            Subject::Job(job) => self.job_clean(job),
            Subject::Dataset(record) => self.dataset_allowed(record),
            Subject::Model { tenant, hash } => self.model_allowed(tenant, hash),
            Subject::Experiment { tenant } | Subject::Tenant(tenant) => {
                Ok(judge::tenant_label_internal(tenant))
            }
        }
    }

    /// The indexed run of `job`, when the boundary allows the job, its
    /// arguments through [`redact`](Self::redact). `None` for a job it
    /// withholds or the index does not hold.
    pub fn run(&self, job: &str) -> Result<Option<crate::lineage_db::RunRow>> {
        if !self.job_clean(job)? {
            return Ok(None);
        }
        let Some(mut run) = self.lineage.get_run(job).map_err(refused)? else {
            return Ok(None);
        };
        if let Some(raw) = &run.args_json {
            let mut args: serde_json::Value = serde_json::from_str(raw).map_err(refused)?;
            self.redact(&mut args)?;
            run.args_json = Some(args.to_string());
        }
        Ok(Some(run))
    }

    /// The tenant of the job `job`, when the boundary allows it: the one its
    /// records agree on. A mutation the web forwards for an allowed job is
    /// authorised against it.
    pub fn job_tenant(&self, job: &str) -> Result<Option<crate::tenant::Tenant>> {
        Ok(self
            .allowed_job_tenant(job)?
            .and_then(|label| crate::tenant::Tenant::parse(&label)))
    }

    /// Whether a launch with `args` in the default tenant (a web launch's)
    /// would carry restricted data off the launching view
    /// ([`launch_restricted_in`](Self::launch_restricted_in)).
    pub fn launch_restricted(&self, args: &serde_json::Value) -> Result<bool> {
        self.launch_restricted_in(&crate::tenant::Tenant::default(), args)
    }

    /// Whether a launch in `tenant` with `args`, run in this process's
    /// folder, would carry restricted data off the launching view: a
    /// restriction marker in them, or a read they name that is restricted
    /// data, as the taint rule judges a run's reads: a path (absolute,
    /// `file://`, `~/`, or relative to the launch folder, whole or inside a
    /// longer string, spaces and delimiters included, and by the records a
    /// relative one holds wherever they are), a 64-hex leaf, a job id, and
    /// what each registry handle (`dataset://`, `model://`, `model-path://`)
    /// resolves to in `tenant`. Arguments whose reads are unknown (a handle
    /// that resolves to nothing, more reads than a scan records) are
    /// restricted.
    pub fn launch_restricted_in(
        &self,
        tenant: &crate::tenant::Tenant,
        args: &serde_json::Value,
    ) -> Result<bool> {
        self.launch_restricted_at(tenant, args, &crate::lineage_db::bridge::PathBase::here())
    }

    /// [`launch_restricted_in`](Self::launch_restricted_in) for a launch
    /// that runs in the folder `dir` (a web launch through the GUI's
    /// launcher runs the CLI in its own folder): a relative path in `args`
    /// names a path there.
    pub fn launch_restricted_in_dir(
        &self,
        tenant: &crate::tenant::Tenant,
        args: &serde_json::Value,
        dir: &Path,
    ) -> Result<bool> {
        self.launch_restricted_at(
            tenant,
            args,
            &crate::lineage_db::bridge::PathBase::in_dir(dir),
        )
    }

    fn launch_restricted_at(
        &self,
        tenant: &crate::tenant::Tenant,
        args: &serde_json::Value,
        base: &crate::lineage_db::bridge::PathBase,
    ) -> Result<bool> {
        if args_marked(args) {
            return Ok(true);
        }
        let Some(mut reads) = crate::lineage_db::bridge::reads_in_args(args, base) else {
            return Ok(true);
        };
        let tenant = tenant.to_string();
        for handle in crate::lineage_db::bridge::registry_handles(args) {
            match self.handle_reads(&tenant, handle) {
                Some(found) => reads.extend(found),
                None => return Ok(true),
            }
        }
        for read in &reads {
            if self.read_restricted(read, None)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The custody of a launch in `tenant` with `args` (and, for a recipe,
    /// the arguments it was given, `source_args`): Restricted when the tenant
    /// is restricted or the arguments carry a restriction marker or read
    /// restricted data ([`launch_restricted`](Self::launch_restricted)).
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

    /// Judge the job `job`, minted before the marker cutover
    /// ([`blut_types::trust::MARKER_CUTOVER`]), whose directory records no
    /// custody, and write the verdict to its custody marker: Internal when
    /// the boundary allows the job ([`Subject::Job`]), else Restricted. The
    /// sidecars (notify, track, metrics) keep such a job on the box until
    /// then; its launch recorded nothing they could obey. `None`, writing
    /// nothing, for any other job, and for one without a directory here.
    pub fn record_legacy_custody(&self, job: &str) -> Result<Option<blut_types::trust::DataClass>> {
        use blut_types::trust::{CUSTODY_MARKER, DataClass};
        if !blut_types::trust::minted_before_marker_cutover(job) {
            return Ok(None);
        }
        let Some(dir) = self.job_dir(job) else {
            return Ok(None);
        };
        match std::fs::symlink_metadata(dir.join(CUSTODY_MARKER)) {
            Ok(_) => return Ok(None),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(refused(error)),
        }
        let class = if self.allows(Subject::Job(job))? {
            DataClass::Internal
        } else {
            DataClass::Restricted
        };
        crate::jobs::record_custody_at(&dir, class).map_err(refused)?;
        Ok(Some(class))
    }

    /// Every reason the boundary withholds `id` (a hash or a job id), for
    /// local diagnosis. Never an export.
    pub fn why(&self, id: &str) -> Result<Vec<String>> {
        self.reasons(id)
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

/// The hash of the card [`ExportBoundary::card`] exports for `hash`, for a
/// local view that shows it (`blut model show`): `None` when no card is
/// exported, because the index holds none, the boundary withholds or does
/// not know `hash`, or the stores refuse to be judged (logged, as every
/// refusal is). A local view does not fail for want of an export.
pub fn exported_card_hash(stores: &Stores, hash: &str) -> Option<String> {
    let card = || -> Result<Option<String>> {
        let Some(lineage) = stores.open_lineage()? else {
            return Ok(None);
        };
        Ok(match ExportBoundary::open(&lineage, stores)?.card(hash)? {
            Found::Shown(card) => Some(card.card.card_hash),
            Found::Ambiguous(_) | Found::NotFound => None,
        })
    };
    card().unwrap_or_else(|error| {
        tracing::debug!("no exported card hash for {hash}: {error}");
        None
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

/// How many jobs [`record_legacy_custody`] judged.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LegacyCustody {
    /// Jobs whose custody marker it wrote.
    pub judged: usize,
    /// Of those, the ones it recorded Restricted.
    pub restricted: usize,
}

/// Judge every job directory under `stores` minted before the marker
/// cutover that records no custody, as an export of its job, and write the
/// verdict to its custody marker ([`ExportBoundary::record_legacy_custody`]).
/// Until then the sidecars keep such a job on the box. `blut lineage
/// reindex` runs it after indexing.
pub fn record_legacy_custody(stores: &Stores) -> Result<LegacyCustody> {
    let lineage = match stores.open_lineage()? {
        Some(db) => db,
        None => LineageDb::empty()?,
    };
    let boundary = ExportBoundary::open(&lineage, stores)?;
    let mut done = LegacyCustody::default();
    let entries = match std::fs::read_dir(&stores.jobs) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(done),
        Err(error) => return Err(refused(error)),
    };
    for entry in entries {
        let entry = entry.map_err(refused)?;
        let Some(job) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if let Some(class) = boundary.record_legacy_custody(&job)? {
            done.judged += 1;
            if class == blut_types::trust::DataClass::Restricted {
                done.restricted += 1;
            }
        }
    }
    Ok(done)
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

/// Whether a bare tenant label may leave the box: the rule of
/// [`Subject::Tenant`] and [`Subject::Experiment`], which needs no stores.
/// Empty (the flat default namespace), or a label that parses, is canonical
/// and is not restricted.
pub fn tenant_allowed(label: &str) -> bool {
    judge::tenant_label_internal(label)
}

/// Whether `value` has the shape of a job id (`YYYYMMDD-HHMMSS-NNNNNNNNN`).
pub fn looks_like_job_id(value: &str) -> bool {
    crate::lineage_db::bridge::is_job_id(value)
}

/// Whether `value` is a job id the boundary can resolve to a directory: no
/// separator, no traversal.
pub(crate) fn safe_job_component(value: &str) -> bool {
    !value.is_empty() && value != "." && value != ".." && !value.contains(['/', '\\', '\0'])
}
