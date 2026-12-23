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
/// fall back to the tenant the lineage index recorded (D5).
pub const TENANT_MARKER_CUTOVER: &str = "20261223-000000";

/// The refusal of a whole view: [`EXPORT_REFUSED`], with `detail` logged.
pub(crate) fn refused(detail: impl std::fmt::Display) -> TrainError {
    tracing::debug!("export refused: {detail}");
    TrainError::other(EXPORT_REFUSED)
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
    /// The run ledger's tenant of each run, read on first use.
    ledger: Option<HashMap<String, String>>,
    /// Whether the registry withholds a record no artifact with a known file
    /// list accounts for (D2), computed on first use.
    unattributed: Option<bool>,
    /// Whether each registry record of the snapshot may be named.
    records: HashMap<usize, bool>,
    /// Whether running text may show each absolute path judged.
    paths: HashMap<String, bool>,
    /// Whether running text may show each hex prefix judged.
    prefixes: HashMap<String, bool>,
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

    /// Every reason the boundary withholds `id` (a hash or a job id), for
    /// local diagnosis. Never an export.
    pub fn why(&self, id: &str) -> Result<Vec<String>> {
        self.reasons(id)
    }
}

/// The custody of a launch on this host (docs/EXPORT_BOUNDARY.md §2.8):
/// [`ExportBoundary::launch_class`] over this host's stores, read-only.
/// Restricted when the stores cannot be read or judged (fail closed). The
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
    judged().unwrap_or(blut_types::trust::DataClass::Restricted)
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
fn safe_job_component(value: &str) -> bool {
    !value.is_empty() && value != "." && value != ".." && !value.contains(['/', '\\', '\0'])
}
