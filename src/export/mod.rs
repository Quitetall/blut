// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The export boundary (ADR 0061, ADR 0096, docs/EXPORT_BOUNDARY.md): one
//! fail-closed allowlist for everything that leaves the machine.
//!
//! Restricted (clinical) data never leaves the box through an export or a
//! cloud-surfaced view. A job is exportable only when its launch wrote a v2
//! custody record judging every argument it was given, that record's
//! effective custody is Open, its tenant is open, and everything behind its
//! verdict still holds against the stores as they are now
//! ([`ExportBoundary::allows`], §6). Hashes, dataset records and models are
//! judged from those jobs and the registries. What no authority knows is
//! withheld, and a withheld thing and an unknown one answer alike
//! ([`Found::NotFound`]). An error from any store refuses the whole view;
//! nothing is ever partly shown.
//!
//! Each export view exists once, as a typed builder in [`cloud`]
//! ([`ExportBoundary::graph`], [`card`](ExportBoundary::card),
//! [`trace`](ExportBoundary::trace), [`diff`](ExportBoundary::diff),
//! [`catalog`](ExportBoundary::catalog)), and the CLI, the web sidecar and the
//! experiment views share it.
//!
//! A boundary is built for one command or one request: it memoizes its
//! judgements, and a store changed since it was opened is not seen.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::error::{Result, TrainError};
use crate::lineage_db::LineageDb;

mod admit;
pub mod authorities;
pub mod cloud;
mod judge;
mod snapshot;
#[doc(hidden)]
pub mod surfaces;

#[cfg(test)]
mod tests;

pub use crate::custody::markers::marked as args_marked;
/// `token` is a child of `admit`, so only the boundary's admissions reach
/// its minting functions; it is public here, at `export::token`.
pub use admit::{Admissible, token};
pub use cloud::exported_card_hash;
pub(crate) use judge::minted_before_cutover;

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
    /// must say why it refused (`blut export why|audit`). Never part of an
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
pub(crate) fn refusal_reason(error: &TrainError) -> String {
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
    /// The data directory, where the sweep writes
    /// `custody-validated.json` (§5.7).
    pub data: PathBuf,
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
        let data = crate::paths::data_dir()?;
        Ok(Self {
            lineage: data.join("lineage.db"),
            datasets: crate::datasets_db::registry_location()?,
            models,
            jobs: crate::paths::jobs_dir()?,
            run_ledger: crate::run_ledger::RunLedger::default_path()?,
            data,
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
            data: root.to_path_buf(),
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

/// The judgement of one hash, as the views read it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HashVerdict {
    /// It may be named in an export (name-open).
    pub(crate) name_ok: bool,
    /// It is not content-open: a run that reads it is not Open.
    pub(crate) content_restricted: bool,
}

/// One reason the predicate withholds something, for local diagnosis only
/// (`blut export why`, `blut export audit`). Never part of an export.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Withholding {
    /// What kind of reason it is.
    pub code: crate::custody::ReasonCode,
    /// A JSON pointer into the job's `custody.json` (`/grants/2`,
    /// `/reads/0`, `/tenant`), or into the launch input a launch reason
    /// names; empty when the reason is about the whole.
    pub pointer: String,
    /// What failed, in words.
    pub detail: String,
}

#[derive(Default)]
struct Memo {
    jobs: HashMap<String, Rc<Vec<Withholding>>>,
    jobs_in_progress: HashSet<String>,
    hashes: HashMap<String, Rc<judge::HashJudgement>>,
    hashes_in_progress: HashSet<String>,
    records: HashMap<usize, Rc<judge::RecordJudgement>>,
    records_in_progress: HashSet<usize>,
    /// Whether each record's withholding covers what lies inside it: what
    /// it is, never what it holds, so a holder and a record inside it do
    /// not wait on each other.
    covers: HashMap<usize, bool>,
    covers_in_progress: HashSet<usize>,
    /// Whether each SHA-256 is restricted by where a record of it lies.
    tainted: HashMap<String, bool>,
    /// The directories in each spelling of the jobs root, read on first
    /// use of that root.
    job_dirs: HashMap<PathBuf, Vec<String>>,
    /// The hash of every artifact sidecar in the job directories, read on
    /// first use (`lineage::sidecar_hashes_under`).
    sidecar_hashes: Option<Rc<Vec<String>>>,
    /// The run ledger's tenant of each run, read on first use.
    ledger: Option<HashMap<String, String>>,
    /// Every spelling of every withheld record, built on first use.
    withheld_names: Option<Rc<crate::custody::NameIndex>>,
    /// Every spelling of every registry record, keyed by its index in the
    /// snapshot, built on first use: the name rule's (§6.2 item 8).
    spellings: Option<Rc<crate::custody::NameIndex>>,
    /// Whether a job that is not allowed holds an artifact whose file list
    /// is not known (`knows_hash`), judged on first use.
    unlisted_withheld: Option<bool>,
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
    /// Every other spelling the jobs root has had on this host, as given and
    /// canonical ([`crate::paths::jobs_dir_spellings`]): a path recorded
    /// before the root moved names a job by one of them (§6.4). They mark
    /// what a job's directory holds, so it is withheld with the job; they
    /// grant nothing.
    old_job_roots: Vec<PathBuf>,
    run_ledger: PathBuf,
    /// The judgements under every rule ([`memo`](Self::memo)).
    full_memo: RefCell<Memo>,
    /// The judgements under every rule but the name rule (§6.2 item 8),
    /// which judges the records a job's inputs spell by them: so one job's
    /// name rule never waits on another's, and two jobs spelling each
    /// other's records are no cycle.
    base_memo: RefCell<Memo>,
    /// Whether the boundary judges without the name rule now.
    in_base: std::cell::Cell<bool>,
}

impl<'db> ExportBoundary<'db> {
    /// The boundary over `lineage`, reading the other stores at `stores`
    /// read-only. Refused when a store cannot be read, and when the
    /// registry is missing although a custody record names a registry
    /// record (D6): with no registry nothing could judge it.
    pub fn open(lineage: &'db LineageDb, stores: &Stores) -> Result<Self> {
        let bridge = lineage.bridge_present().map_err(refused)?;
        let registry = RegistrySnapshot::load(&stores.datasets).map_err(refused)?;
        if !registry.present && lineage.custody_names_a_record().map_err(refused)? {
            return Err(refused(format!(
                "the dataset registry at {} is missing, and a custody record names a record",
                stores.datasets.display()
            )));
        }
        let models = ModelSnapshot::load(&stores.models).map_err(refused)?;
        let jobs_dir = std::fs::canonicalize(&stores.jobs).unwrap_or_else(|_| stores.jobs.clone());
        let old_job_roots = old_job_roots(&[jobs_dir.clone(), stores.jobs.clone()]);
        Ok(Self {
            lineage,
            bridge,
            registry,
            models,
            jobs_dir,
            jobs_dir_given: stores.jobs.clone(),
            old_job_roots,
            run_ledger: stores.run_ledger.clone(),
            full_memo: RefCell::new(Memo::default()),
            base_memo: RefCell::new(Memo::default()),
            in_base: std::cell::Cell::new(false),
        })
    }

    /// The memo of the rules the boundary judges under now: every rule,
    /// or every rule but the name rule while the name rule judges the
    /// records a job's inputs spell ([`without_names`](Self::without_names)).
    fn memo(&self) -> &RefCell<Memo> {
        if self.in_base.get() {
            &self.base_memo
        } else {
            &self.full_memo
        }
    }

    /// `judge` under every rule but the name rule, with its own memo.
    fn without_names<T>(&self, judge: impl FnOnce() -> Result<T>) -> Result<T> {
        let was = self.in_base.replace(true);
        let out = judge();
        self.in_base.set(was);
        out
    }

    /// Whether the boundary judges without the name rule now.
    fn names_off(&self) -> bool {
        self.in_base.get()
    }

    /// The lineage index this boundary judges.
    pub fn lineage(&self) -> &'db LineageDb {
        self.lineage
    }

    /// Every spelling of every record the predicate withholds, to search a
    /// name for ([`crate::custody::record_spellings`]). Each spelling is also
    /// indexed lowercased, for a letter whose lower case the index does not
    /// fold (the Kelvin sign's is `k`), as the arguments' index is.
    pub(crate) fn withheld_names(&self) -> Result<Rc<crate::custody::NameIndex>> {
        if let Some(names) = &self.memo().borrow().withheld_names {
            return Ok(Rc::clone(names));
        }
        let mut spellings = Vec::new();
        for id in self.withheld_record_ids()? {
            if let Some(spelled) = self.withheld_record_spellings(&id)? {
                for spelling in spelled {
                    spellings.push((id.clone(), spelling.to_lowercase()));
                    spellings.push((id.clone(), spelling));
                }
            }
        }
        let names = Rc::new(crate::custody::NameIndex::new(spellings));
        self.memo().borrow_mut().withheld_names = Some(Rc::clone(&names));
        Ok(names)
    }

    /// The owner's `judged_env` list, as the registry holds it now (§5.5).
    pub(crate) fn judged_env(&self) -> &std::collections::BTreeSet<String> {
        &self.registry.judged_env
    }

    /// THE predicate (docs/EXPORT_BOUNDARY.md §6): whether an export may
    /// name `subject`. An error refuses the view.
    pub fn allows(&self, subject: Subject<'_>) -> Result<bool> {
        match subject {
            Subject::Hash(hash) => Ok(self.hash_verdict(hash)?.name_ok),
            Subject::Job(job) => self.job_allowed(job),
            Subject::Dataset(record) => self.dataset_allowed(record),
            Subject::Model { tenant, hash } => self.model_allowed(tenant, hash),
            Subject::Experiment { tenant } | Subject::Tenant(tenant) => {
                Ok(judge::tenant_label_internal(tenant))
            }
        }
    }

    /// The tenant of the job `job`, when the boundary allows it: the one its
    /// records agree on. A mutation the web forwards for an allowed job is
    /// authorised against it.
    pub fn job_tenant(&self, job: &str) -> Result<Option<crate::tenant::Tenant>> {
        Ok(self
            .allowed_job_tenant(job)?
            .and_then(|label| crate::tenant::Tenant::parse(&label)))
    }

    /// Every reason the boundary withholds `id` (a job id, a hash, or a
    /// dataset record's id or name), with a JSON pointer into the job's
    /// `custody.json` where there is one: `blut export why`. Empty when it
    /// is allowed. For local diagnosis; never an export.
    pub fn why(&self, id: &str) -> Result<Vec<Withholding>> {
        let id = id.trim();
        let hash = judge::normal_hash(id);
        if crate::lineage_db::bridge::is_hex64(&hash) {
            let judged = self.hash_judgement(&hash)?;
            return Ok(judged.content.iter().chain(&judged.name).cloned().collect());
        }
        if let Some(index) = self
            .registry
            .by_id(id)
            .or_else(|| self.registry.records_named(id).first().map(|(i, _)| *i))
        {
            return Ok(self.record_judgement(index)?.reasons.clone());
        }
        Ok(self.job_reasons(id)?.as_ref().clone())
    }

    /// Everything the allowlist withholds, with its reasons: every job the
    /// job directories or the index know, every artifact hash the index
    /// holds, and every dataset record (`blut export audit`). For local
    /// diagnosis; never an export.
    pub fn audit(&self) -> Result<Audit> {
        let mut jobs: Vec<String> = self
            .lineage
            .all_runs()
            .map_err(refused)?
            .into_iter()
            .map(|run| run.job_id)
            .collect();
        jobs.extend(
            self.lineage
                .custody_jobs()
                .map_err(refused)?
                .into_iter()
                .map(|(job, _)| job),
        );
        if let Ok(entries) = std::fs::read_dir(&self.jobs_dir) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    jobs.push(entry.file_name().to_string_lossy().into_owned());
                }
            }
        }
        jobs.sort();
        jobs.dedup();
        let mut audit = Audit::default();
        for job in jobs {
            let reasons = self.job_reasons(&job)?;
            if !reasons.is_empty() {
                audit.jobs.push((job, reasons.as_ref().clone()));
            }
        }
        for hash in self.lineage.artifact_hashes().map_err(refused)? {
            let reasons = self.why(&hash)?;
            if !reasons.is_empty() {
                audit.hashes.push((hash, reasons));
            }
        }
        for index in 0..self.registry.records.len() {
            let judged = self.record_judgement(index)?;
            if !judged.reasons.is_empty() {
                audit.records.push((
                    self.registry.records[index].record.id.clone(),
                    judged.reasons.clone(),
                ));
            }
        }
        Ok(audit)
    }
}

/// What `blut export audit` lists: each withheld job, artifact hash and
/// dataset record (by id), with its reasons.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Audit {
    pub jobs: Vec<(String, Vec<Withholding>)>,
    pub hashes: Vec<(String, Vec<Withholding>)>,
    pub records: Vec<(String, Vec<Withholding>)>,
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

/// The spellings of the jobs root other than `current` (the stores' own,
/// as given and canonical): each of [`crate::paths::jobs_dir_spellings`]
/// (read once per process), as given and canonical. A spelling that is
/// `/`, or that holds a current one, would make every folder beside the
/// jobs a job: it is left out.
fn old_job_roots(current: &[PathBuf]) -> Vec<PathBuf> {
    static SPELLINGS: std::sync::OnceLock<Vec<PathBuf>> = std::sync::OnceLock::new();
    let spellings = SPELLINGS.get_or_init(crate::paths::jobs_dir_spellings);
    let mut out: Vec<PathBuf> = Vec::new();
    for root in spellings {
        if let Ok(real) = std::fs::canonicalize(root) {
            out.push(real);
        }
        out.push(root.clone());
    }
    out.retain(|root| root.parent().is_some() && !current.iter().any(|now| now.starts_with(root)));
    out.sort();
    out.dedup();
    out
}

/// Whether `value` is a job id the boundary can resolve to a directory: no
/// separator, no traversal.
pub(crate) fn safe_job_component(value: &str) -> bool {
    !value.is_empty() && value != "." && value != ".." && !value.contains(['/', '\\', '\0'])
}
