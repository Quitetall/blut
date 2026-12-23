// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch gate (docs/EXPORT_BOUNDARY.md §4): where the judge runs.
//!
//! - [`JudgedLaunch`]: a launch judged once, after its plan's last
//!   launch-time change and before anything of it is written or runs
//!   (§4.1). It prints its verdict line, refuses a `--require-open` launch
//!   or a whole-plan off-box launcher that is not Open, and records itself
//!   ([`JudgedLaunch::record`], the only way to a [`CustodyReceipt`]).
//! - [`RunCustody`]: the job's custody while it runs (§4.2, §4.3). Every way
//!   off the box asks it ([`RunCustody::is_open`]: the record and the log, as
//!   they are now). It admits a spawned sub-plan, gates each node as it
//!   starts, and holds a stage process to the record's bases; anything not
//!   Open tightens the job (`Tightened` in its log) and it runs on
//!   Restricted.
//! - [`RemoteCustody`]: what a host that runs another host's node records
//!   (`custody.remote.json`).
//!
//! The judge is a [`LaunchJudge`]: over this host's stores
//! ([`StoreJudge`]), or a test's.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::inputs::{LeafDigest, leaf_digests};
use super::record::{self, RuntimeInputs};
use super::{
    Cause, CustodyReceipt, JobScope, Judgement, LaunchBase, LaunchInputs, LogEntry, Origin, Read,
    Reason, ReasonCode, Verdict, VerdictWord,
};
use crate::error::{Result, TrainError};
use crate::framework::plan::CompiledPlan;
use crate::tenant::Tenant;
use blut_types::trust::DataClass;

/// The schema of `custody.remote.json`.
pub const CUSTODY_REMOTE_SCHEMA: &str = "blut.custody-remote/v1";

/// What judges a launch (§3): [`StoreJudge`] over this host's stores, or a
/// test's.
pub trait LaunchJudge: Send + Sync + std::fmt::Debug {
    /// Judge `inputs`, resolved against `base`, for the job `scope` in
    /// `tenant`.
    fn judge(
        &self,
        base: &LaunchBase,
        inputs: &LaunchInputs,
        tenant: &Tenant,
        scope: &JobScope,
    ) -> Judgement;

    /// The owner's `judged_env` list (§5.5): inherited variables whose
    /// values are judged as sources.
    fn judged_env(&self) -> Result<Vec<String>>;

    /// The dataset registry's restriction epoch now; 0 when unknown.
    fn restriction_epoch(&self) -> u64;
}

/// The judge over this host's stores, read-only.
#[derive(Debug)]
pub struct StoreJudge {
    stores: crate::export::Stores,
}

impl StoreJudge {
    /// Over the stores `stores` names.
    pub fn new(stores: crate::export::Stores) -> Self {
        Self { stores }
    }

    /// Over this host's stores.
    pub fn from_env() -> Result<Self> {
        Ok(Self::new(crate::export::Stores::from_env()?))
    }

    /// The dataset registry, read-only: `None` when there is none.
    fn registry(&self) -> Result<Option<rusqlite::Connection>> {
        if !self.stores.datasets.exists() {
            return Ok(None);
        }
        rusqlite::Connection::open_with_flags(
            &self.stores.datasets,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .map(Some)
        .map_err(|e| TrainError::other(format!("custody: open the dataset registry: {e}")))
    }
}

impl LaunchJudge for StoreJudge {
    fn judge(
        &self,
        base: &LaunchBase,
        inputs: &LaunchInputs,
        tenant: &Tenant,
        scope: &JobScope,
    ) -> Judgement {
        match crate::export::authorities::StoreAuthorities::open(&self.stores) {
            Ok(authorities) => {
                super::judge::judge_launch(base, inputs, tenant, scope, &authorities)
            }
            Err(error) => {
                tracing::warn!("custody: the stores cannot be read: {error}");
                restricted(ReasonCode::Store)
            }
        }
    }

    fn judged_env(&self) -> Result<Vec<String>> {
        let read = |e: rusqlite::Error| TrainError::other(format!("custody: read judged_env: {e}"));
        let Some(conn) = self.registry()? else {
            return Ok(Vec::new());
        };
        let present: bool = conn
            .query_row(
                "SELECT EXISTS (SELECT 1 FROM sqlite_master \
                 WHERE type = 'table' AND name = 'judged_env')",
                [],
                |row| row.get(0),
            )
            .map_err(read)?;
        if !present {
            return Ok(Vec::new());
        }
        let mut statement = conn
            .prepare("SELECT name FROM judged_env ORDER BY name")
            .map_err(read)?;
        let names = statement
            .query_map([], |row| row.get::<_, String>(0))
            .and_then(Iterator::collect)
            .map_err(read)?;
        Ok(names)
    }

    fn restriction_epoch(&self) -> u64 {
        self.registry()
            .ok()
            .flatten()
            .and_then(|conn| {
                super::schema::restriction_epoch(&conn, super::schema::Store::Registry).ok()
            })
            .flatten()
            .unwrap_or(0)
    }
}

/// A Restricted judgement with one reason of `code` and nothing else.
fn restricted(code: ReasonCode) -> Judgement {
    Judgement {
        verdict: Verdict::Restricted(vec![reason(code)]),
        grants: Vec::new(),
        reads: Vec::new(),
        leaves: Default::default(),
    }
}

fn reason(code: ReasonCode) -> Reason {
    Reason {
        code,
        origin: None,
        pointer: String::new(),
    }
}

/// `verdict` with one more reason of `code`: Restricted.
fn with_reason(verdict: &Verdict, code: ReasonCode) -> Verdict {
    let mut reasons = verdict.reasons().to_vec();
    reasons.push(reason(code));
    Verdict::Restricted(reasons)
}

#[cfg(test)]
thread_local! {
    static TEST_JUDGE: std::cell::RefCell<Option<Arc<dyn LaunchJudge>>> =
        const { std::cell::RefCell::new(None) };
}

/// While it lives, launches on this thread are judged by a test's judge.
#[cfg(test)]
pub(crate) struct TestJudgeGuard(Option<Arc<dyn LaunchJudge>>);

#[cfg(test)]
impl Drop for TestJudgeGuard {
    fn drop(&mut self) {
        let previous = self.0.take();
        TEST_JUDGE.with(|slot| *slot.borrow_mut() = previous);
    }
}

/// Judge this thread's launches by `judge` until the guard drops.
#[cfg(test)]
pub(crate) fn judge_launches_by(judge: Arc<dyn LaunchJudge>) -> TestJudgeGuard {
    TestJudgeGuard(TEST_JUDGE.with(|slot| slot.borrow_mut().replace(judge)))
}

/// The judge a launch on this host uses: [`StoreJudge`], or a test's. A
/// host whose stores cannot be named judges every launch Restricted
/// (`store`).
pub fn launch_judge() -> Arc<dyn LaunchJudge> {
    #[cfg(test)]
    if let Some(judge) = TEST_JUDGE.with(|slot| slot.borrow().clone()) {
        return judge;
    }
    match StoreJudge::from_env() {
        Ok(judge) => Arc::new(judge),
        Err(error) => {
            tracing::warn!("custody: this host's stores cannot be named: {error}");
            Arc::new(Unreadable)
        }
    }
}

/// The judge of a host whose stores cannot be named: Restricted (`store`).
#[derive(Debug)]
struct Unreadable;

impl LaunchJudge for Unreadable {
    fn judge(&self, _: &LaunchBase, _: &LaunchInputs, _: &Tenant, _: &JobScope) -> Judgement {
        restricted(ReasonCode::Store)
    }
    fn judged_env(&self) -> Result<Vec<String>> {
        Err(TrainError::other("custody: no stores"))
    }
    fn restriction_epoch(&self) -> u64 {
        0
    }
}

/// The working directory of this process, canonical when it can be.
fn process_cwd() -> PathBuf {
    std::env::current_dir()
        .map(|cwd| cwd.canonicalize().unwrap_or(cwd))
        .unwrap_or_else(|_| PathBuf::from("/"))
}

/// The bases of a launch from this process (§3.2): its working directory
/// and home, and each node's working directory of `plan`, all canonical;
/// the names of its environment and a digest of their values, never the
/// values.
pub fn launch_base(plan: Option<&CompiledPlan>) -> LaunchBase {
    let cwd = process_cwd();
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .and_then(|home| home.canonicalize().ok());
    let mut env: Vec<(String, String)> = std::env::vars_os()
        .map(|(name, value)| {
            (
                name.to_string_lossy().into_owned(),
                value.to_string_lossy().into_owned(),
            )
        })
        .collect();
    env.sort();
    let mut digest = Sha256::new();
    for (name, value) in &env {
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        digest.update((value.len() as u64).to_le_bytes());
        digest.update(value.as_bytes());
    }
    LaunchBase {
        node_cwds: plan
            .map(|plan| super::inputs::node_cwds(plan, &cwd))
            .unwrap_or_default(),
        cwd,
        home,
        workspace: None,
        env_names: env.into_iter().map(|(name, _)| name).collect(),
        env_digest: faster_hex::hex_string(&digest.finalize()),
        host_id: crate::host_identity::hostname(),
    }
}

/// Add the environment values a launch's stages are handed by name (§3.1,
/// `Env`): each `env_pass` name of each command node of `plan`, and each
/// name of the owner's `judged_env` list. `Err` when that list cannot be
/// read.
fn add_env(
    inputs: &mut LaunchInputs,
    plan: Option<&CompiledPlan>,
    judge: &dyn LaunchJudge,
) -> Result<()> {
    let mut names = plan.map(super::inputs::env_pass_names).unwrap_or_default();
    let listed = judge.judged_env();
    if let Ok(listed) = &listed {
        names.extend(listed.iter().cloned());
    }
    inputs.add_env(names, |name| std::env::var(name).ok());
    listed.map(|_| ())
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// A launch refused before it was minted because it is not Open
/// (`--require-open`, §4.1).
#[derive(Debug)]
pub struct NotOpen {
    /// What was launched (`recipe 'train'`).
    pub what: String,
    /// Its verdict line.
    pub line: String,
}

impl std::fmt::Display for NotOpen {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: --require-open refuses a launch that is not Open ({}). Nothing ran",
            self.what, self.line
        )
    }
}

impl std::error::Error for NotOpen {}

/// One launch, judged (§4.1). Nothing of it is written until
/// [`record`](Self::record).
#[derive(Debug)]
pub struct JudgedLaunch {
    job_id: String,
    job_dir: PathBuf,
    tenant: Tenant,
    base: LaunchBase,
    inputs: LaunchInputs,
    judgement: Judgement,
    restriction_epoch: u64,
    run: Arc<RunCustody>,
}

impl JudgedLaunch {
    /// Judge the launch of `job_id` (its directory `job_dir`, not yet
    /// written) in `tenant` with `inputs`, by [`launch_judge`]. `plan` is
    /// the plan it runs: it names the nodes' working directories (bases)
    /// and the environment its command nodes are handed (added to
    /// `inputs` here).
    pub fn judge(
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        inputs: LaunchInputs,
        plan: Option<&CompiledPlan>,
    ) -> Self {
        Self::judge_by(launch_judge(), job_id, job_dir, tenant, inputs, plan)
    }

    /// [`judge`](Self::judge) by `judge`.
    pub fn judge_by(
        judge: Arc<dyn LaunchJudge>,
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        mut inputs: LaunchInputs,
        plan: Option<&CompiledPlan>,
    ) -> Self {
        let base = launch_base(plan);
        let listed = add_env(&mut inputs, plan, judge.as_ref());
        let scope = JobScope {
            job_id: job_id.to_string(),
            job_dir: job_dir.to_path_buf(),
        };
        let mut judgement = judge.judge(&base, &inputs, tenant, &scope);
        if let Err(error) = listed {
            // A value the owner listed went unjudged.
            tracing::warn!("custody: {error}");
            judgement.verdict = with_reason(&judgement.verdict, ReasonCode::Store);
        }
        let restriction_epoch = judge.restriction_epoch();
        let run = Arc::new(RunCustody::new(
            job_id,
            job_dir,
            tenant,
            base.clone(),
            judge,
            inputs.leaf_digests(),
        ));
        Self {
            job_id: job_id.to_string(),
            job_dir: job_dir.to_path_buf(),
            tenant: tenant.clone(),
            base,
            inputs,
            judgement,
            restriction_epoch,
            run,
        }
    }

    /// The verdict.
    pub fn verdict(&self) -> &Verdict {
        &self.judgement.verdict
    }

    /// The custody a dispatch obeys: Internal when Open, else Restricted.
    pub fn class(&self) -> DataClass {
        class_of(self.verdict().word())
    }

    /// What was judged.
    pub fn inputs(&self) -> &LaunchInputs {
        &self.inputs
    }

    /// The line every launch prints on stderr (§3.5, G20).
    pub fn stderr_line(&self) -> String {
        self.verdict().stderr_line(&self.job_id)
    }

    /// Print [`stderr_line`](Self::stderr_line) on stderr.
    pub fn print_verdict(&self) {
        print_verdict(&self.job_id, self.verdict());
    }

    /// Refuse a launch given `--require-open` (`required`) that is not
    /// Open, before anything of it is written (§4.1). `what` names it.
    pub fn require_open(&self, required: bool, what: &str) -> std::result::Result<(), NotOpen> {
        if !required || matches!(self.verdict(), Verdict::Open) {
            return Ok(());
        }
        Err(NotOpen {
            what: what.to_string(),
            line: self.stderr_line(),
        })
    }

    /// Refuse a launch to `target` that runs the whole plan off this
    /// machine (slurm, ray, k8s, cloud) unless it is Open in an open
    /// tenant (§4.1, [`require_placeable`]). `what` names the launch.
    pub fn require_placeable(
        &self,
        target: crate::config::launcher::LaunchTarget,
        what: &str,
    ) -> Result<()> {
        require_placeable(&self.tenant, self.class(), target, what)
    }

    /// The job's custody while it runs, shared by everything that asks.
    pub fn run_custody(&self) -> Arc<RunCustody> {
        self.run.clone()
    }

    /// Record the launch (`custody::record::record_launch`) in its job
    /// directory and the lineage index at its default place.
    pub fn record(&self) -> Result<CustodyReceipt> {
        let index = crate::lineage_db::LineageDb::open()?;
        self.record_in(&index)
    }

    /// [`record`](Self::record) into the lineage index `index`.
    pub fn record_in(&self, index: &crate::lineage_db::LineageDb) -> Result<CustodyReceipt> {
        record::record_launch(
            &self.job_dir,
            &record::Launch {
                job_id: &self.job_id,
                tenant: &self.tenant,
                base: &self.base,
                inputs: &self.inputs,
                judgement: &self.judgement,
                restriction_epoch: self.restriction_epoch,
                minted_unix: now_unix(),
            },
            index,
        )
    }
}

/// The class a dispatch obeys for a verdict word.
fn class_of(word: VerdictWord) -> DataClass {
    match word {
        VerdictWord::Open => DataClass::Internal,
        VerdictWord::Restricted => DataClass::Restricted,
    }
}

/// Print job `job_id`'s `verdict` line on stderr (G20): `custody: open`,
/// or `custody: restricted (<reasons>; blut export why <job>)`. Every
/// launch and every resume prints one, before anything of it runs.
pub fn print_verdict(job_id: &str, verdict: &Verdict) {
    let line = verdict.stderr_line(job_id);
    #[cfg(test)]
    PRINTED.with(|printed| printed.borrow_mut().push(line.clone()));
    eprintln!("{line}");
}

#[cfg(test)]
thread_local! {
    /// Every verdict line this thread printed.
    static PRINTED: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Every verdict line this thread printed since the last call.
#[cfg(test)]
pub(crate) fn printed_verdicts() -> Vec<String> {
    PRINTED.with(|printed| std::mem::take(&mut *printed.borrow_mut()))
}

/// Refuse a launch to `target` that runs the whole plan off this machine
/// (slurm, ray, k8s, cloud:
/// [`LaunchTarget::runs_plan_off_box`](crate::config::launcher::LaunchTarget::runs_plan_off_box))
/// when its tenant or `custody` keeps it here ([`require_off_box`]). Every
/// other target places each stage by itself. `what` names the launch
/// (`'train'`, `` `plan resume` of <job> ``).
pub fn require_placeable(
    tenant: &Tenant,
    custody: DataClass,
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

/// Refuse a launch that sends its whole plan off the box (`--launcher
/// cloud`, k8s) when its tenant or `custody` keeps it on this machine, by
/// the one custody rule ([`blut_types::trust::custody_allows_off_box`]):
/// only an Open launch in an open tenant leaves. `what` opens the refusal.
pub fn require_off_box(tenant: &Tenant, custody: DataClass, what: &str) -> Result<()> {
    if blut_types::trust::custody_allows_off_box(tenant, custody) {
        return Ok(());
    }
    Err(TrainError::other(format!(
        "{what}: its tenant '{tenant}' or its launch custody is restricted, and restricted \
         data never leaves this machine. Nothing ran"
    )))
}

/// What the gates hold while the job runs.
#[derive(Debug, Default)]
struct GateState {
    /// Every leaf digest judged so far: the launch's, and each Open
    /// runtime addition's.
    judged: BTreeSet<LeafDigest>,
    /// The next `spawn-N`, once the directory was read.
    next_spawn: Option<u32>,
}

/// A job's custody while it runs (§4.2, §4.3).
#[derive(Debug)]
pub struct RunCustody {
    job_id: String,
    job_dir: PathBuf,
    tenant: Tenant,
    base: LaunchBase,
    judge: Arc<dyn LaunchJudge>,
    tightened: AtomicBool,
    state: Mutex<GateState>,
}

impl RunCustody {
    fn new(
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        base: LaunchBase,
        judge: Arc<dyn LaunchJudge>,
        judged: BTreeSet<LeafDigest>,
    ) -> Self {
        Self {
            job_id: job_id.to_string(),
            job_dir: job_dir.to_path_buf(),
            tenant: tenant.clone(),
            base,
            judge,
            tightened: AtomicBool::new(false),
            state: Mutex::new(GateState {
                judged,
                next_spawn: None,
            }),
        }
    }

    /// Judge `plan`, resumed in the job directory `job_dir` of `job_id` in
    /// `tenant`, with this process's bases (§4.3): its inputs go to
    /// `custody-inputs.d/resume-N.json` and its verdict to the log
    /// (`Resumed`), so the job's effective custody is the stricter of the
    /// two. A job without a v2 record (legacy) is not judged: it stays
    /// withheld and resumes Restricted. Returns the resume's own verdict.
    pub fn resume(
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        plan: &CompiledPlan,
    ) -> (Verdict, Arc<Self>) {
        Self::resume_by(launch_judge(), job_id, job_dir, tenant, plan)
    }

    /// [`resume`](Self::resume) by `judge`.
    pub fn resume_by(
        judge: Arc<dyn LaunchJudge>,
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        plan: &CompiledPlan,
    ) -> (Verdict, Arc<Self>) {
        let base = launch_base(Some(plan));
        let (verdict, judged) = if matches!(record::read_record(job_dir), Ok(Some(_))) {
            let seq = next_seq(job_dir, RuntimeInputs::Resume);
            let mut inputs = LaunchInputs::runtime(plan, &Origin::Resume { seq });
            let listed = add_env(&mut inputs, Some(plan), judge.as_ref());
            let scope = JobScope {
                job_id: job_id.to_string(),
                job_dir: job_dir.to_path_buf(),
            };
            let judgement = judge.judge(&base, &inputs, tenant, &scope);
            let mut verdict = judgement.verdict.clone();
            if listed.is_err() {
                verdict = with_reason(&verdict, ReasonCode::Store);
            }
            let seq = match record::write_runtime_inputs(
                job_dir,
                RuntimeInputs::Resume,
                &inputs,
                &judgement.leaves,
            ) {
                Ok(seq) => seq,
                Err(error) => {
                    tracing::warn!("custody: record the resume of {job_id}: {error}");
                    verdict = with_reason(&verdict, ReasonCode::Store);
                    seq
                }
            };
            let entry = LogEntry::Resumed {
                at_unix: now_unix(),
                seq,
                verdict: verdict.word(),
                reasons: verdict.reasons().to_vec(),
            };
            if let Err(error) = record::append_log(job_dir, &entry) {
                tracing::error!("custody: log the resume of {job_id}: {error}");
                verdict = with_reason(&verdict, ReasonCode::Store);
            }
            (verdict, inputs.leaf_digests())
        } else {
            // No record to judge against (legacy, §12): withheld, and
            // Restricted here.
            (
                Verdict::Restricted(vec![reason(ReasonCode::Unjudgeable)]),
                BTreeSet::new(),
            )
        };
        let run = Arc::new(Self::new(job_id, job_dir, tenant, base, judge, judged));
        if !matches!(verdict, Verdict::Open) {
            run.tightened.store(true, Ordering::SeqCst);
        }
        (verdict, run)
    }

    /// The job.
    pub fn job_id(&self) -> &str {
        &self.job_id
    }

    /// The job's tenant.
    pub fn tenant(&self) -> &Tenant {
        &self.tenant
    }

    /// Whether the job's effective custody is Open now: its tenant is open,
    /// no gate tightened it here, and its record and log say Open (§5.3).
    /// Anything unreadable is not Open.
    pub fn is_open(&self) -> bool {
        !self.tightened.load(Ordering::SeqCst)
            && !self.tenant.is_restricted()
            && matches!(record::effective_in(&self.job_dir), Ok(VerdictWord::Open))
    }

    /// Whether the job `writer` (of this host's jobs directory, beside this
    /// job's) is effectively Open now: a shared cache entry it wrote is
    /// taken by an Open job only then (§10).
    pub fn writer_open(&self, writer: &str) -> bool {
        if writer == self.job_id {
            return self.is_open();
        }
        if !crate::export::safe_job_component(writer) {
            return false;
        }
        self.job_dir.parent().is_some_and(|jobs| {
            matches!(
                record::effective_in(&jobs.join(writer)),
                Ok(VerdictWord::Open)
            )
        })
    }

    /// The class a dispatch obeys now: Internal when Open, else
    /// Restricted.
    pub fn class(&self) -> DataClass {
        if self.is_open() {
            DataClass::Internal
        } else {
            DataClass::Restricted
        }
    }

    /// The SHA-256 of the job's `custody.json`, which a remote node points
    /// at; `None` when there is none.
    pub fn record_digest(&self) -> Option<String> {
        std::fs::read(self.job_dir.join(super::CUSTODY_RECORD))
            .ok()
            .map(|bytes| faster_hex::hex_string(&Sha256::digest(&bytes)))
    }

    /// Tighten the job (§4.2): from now on it runs Restricted, and its log
    /// says why (`Tightened{cause}`). An empty `reasons` is logged as
    /// `unjudgeable` (a log line without reasons does not parse).
    pub fn tighten(&self, cause: Cause, mut reasons: Vec<Reason>) {
        self.tightened.store(true, Ordering::SeqCst);
        if reasons.is_empty() {
            reasons.push(reason(ReasonCode::Unjudgeable));
        }
        let entry = LogEntry::Tightened {
            at_unix: now_unix(),
            cause,
            reasons,
        };
        if let Err(error) = record::append_log(&self.job_dir, &entry) {
            // It runs Restricted here whatever the log says.
            tracing::error!("custody: log the tightening of {}: {error}", self.job_id);
        }
        tracing::warn!(
            "custody: job {} tightened to restricted; nothing more of it leaves this machine",
            self.job_id
        );
    }

    fn scope(&self) -> JobScope {
        JobScope {
            job_id: self.job_id.clone(),
            job_dir: self.job_dir.clone(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Spawn admission (§4.2): judge the sub-plan `plan` with the record's
    /// bases before it is injected, and record it
    /// (`custody-inputs.d/spawn-N.json`). Under Open custody a sub-plan that
    /// is not Open tightens the job (`Tightened{spawn}`); it is injected
    /// either way (O12).
    pub fn admit_spawn(&self, plan: &CompiledPlan) {
        let mut state = self.lock();
        let seq = *state
            .next_spawn
            .get_or_insert_with(|| next_seq(&self.job_dir, RuntimeInputs::Spawn));
        let inputs = LaunchInputs::runtime(plan, &Origin::Spawn { seq });
        let judgement = self.is_open().then(|| {
            self.judge
                .judge(&self.base, &inputs, &self.tenant, &self.scope())
        });
        let leaves = judgement
            .as_ref()
            .map(|judgement| judgement.leaves.clone())
            .unwrap_or_default();
        let seq = match record::write_runtime_inputs(
            &self.job_dir,
            RuntimeInputs::Spawn,
            &inputs,
            &leaves,
        ) {
            Ok(written) => {
                state.next_spawn = Some(written.saturating_add(1));
                written
            }
            Err(error) => {
                drop(state);
                tracing::warn!("custody: record spawn {seq} of {}: {error}", self.job_id);
                self.tighten(Cause::Spawn { seq }, vec![reason(ReasonCode::Store)]);
                return;
            }
        };
        match judgement.map(|judgement| judgement.verdict) {
            Some(Verdict::Open) => state.judged.extend(inputs.leaf_digests()),
            Some(Verdict::Restricted(reasons)) => {
                drop(state);
                self.tighten(Cause::Spawn { seq }, reasons);
            }
            None => {}
        }
    }

    /// The node-start gate (§4.2), just before node `node` starts with
    /// `args`, under Open custody: a leaf of `args` not judged yet is judged
    /// now as a `Delta` (`custody-inputs.d/delta-N.json`), and the node's
    /// reads are judged again as they are now. Anything not Open tightens
    /// the job (`Tightened{node}`). Returns the digest of the node's
    /// resolved reads, which salts its cache key (§10), while the job stays
    /// Open; `None` otherwise.
    pub fn gate_node(&self, node: &str, args: &serde_json::Value) -> Option<[u8; 32]> {
        if !self.is_open() {
            return None;
        }
        let digests = leaf_digests(args);
        let unjudged = {
            let state = self.lock();
            digests.iter().any(|digest| !state.judged.contains(digest))
        };
        let origin = if unjudged {
            Origin::Delta {
                node: node.to_string(),
            }
        } else {
            Origin::Node {
                id: node.to_string(),
            }
        };
        let mut inputs = LaunchInputs::default();
        inputs.push(origin, args.clone());
        let judgement = self
            .judge
            .judge(&self.base, &inputs, &self.tenant, &self.scope());
        let cause = || Cause::Node {
            node: node.to_string(),
        };
        if unjudged
            && let Err(error) = record::write_runtime_inputs(
                &self.job_dir,
                RuntimeInputs::Delta,
                &inputs,
                &judgement.leaves,
            )
        {
            tracing::warn!("custody: record the args of node {node}: {error}");
            self.tighten(cause(), vec![reason(ReasonCode::Store)]);
            return None;
        }
        match judgement.verdict {
            Verdict::Open => {
                if unjudged {
                    self.lock().judged.extend(digests);
                }
                Some(reads_digest(&judgement.reads))
            }
            Verdict::Restricted(reasons) => {
                self.tighten(cause(), reasons);
                None
            }
        }
    }

    /// Whether a stage process may start in `cwd` (§3.2, §4.2): always
    /// while the job is Restricted; under Open custody only in one of the
    /// record's bases (the launch's working directory, the GUI workspace, a
    /// node's own working directory) or within the job's own directory.
    pub fn allows_cwd(&self, cwd: &Path) -> bool {
        if !self.is_open() {
            return true;
        }
        let Ok(cwd) = cwd.canonicalize() else {
            return false;
        };
        let job_dir = self
            .job_dir
            .canonicalize()
            .unwrap_or_else(|_| self.job_dir.clone());
        cwd.starts_with(&job_dir)
            || cwd == self.base.cwd
            || self.base.workspace.as_deref() == Some(cwd.as_path())
            || self.base.node_cwds.contains(&cwd)
    }
}

/// The next free N of `kind` under the job's `custody-inputs.d/` (1 when
/// none, or when it cannot be read: the write takes the first free one).
fn next_seq(job_dir: &Path, kind: RuntimeInputs) -> u32 {
    record::read_runtime_inputs(job_dir)
        .ok()
        .and_then(|found| {
            found
                .iter()
                .filter(|(k, _, _)| *k == kind)
                .map(|(_, seq, _)| *seq)
                .max()
        })
        .map_or(1, |max| max.saturating_add(1))
}

/// The digest of a node's resolved reads (§10): each canonical path with
/// its stat identity and each record id, in a canonical order.
fn reads_digest(reads: &[Read]) -> [u8; 32] {
    let mut each: Vec<Vec<u8>> = reads
        .iter()
        .map(|read| serde_json::to_vec(read).unwrap_or_default())
        .collect();
    each.sort();
    each.dedup();
    let mut digest = Sha256::new();
    digest.update(b"blut.custody.reads.v1\0");
    for read in each {
        digest.update((read.len() as u64).to_le_bytes());
        digest.update(&read);
    }
    digest.finalize().into()
}

/// What a host that runs another host's node records beside it
/// (`custody.remote.json`, §4.3): the origin job and the digest of its
/// record. Only an Open origin is ever run. It is never a grant: this
/// host's own exports withhold the work, as it cannot judge the origin's
/// registry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RemoteCustody {
    pub schema: String,
    /// The job on the origin host.
    pub origin_job: String,
    /// The SHA-256 of the origin's `custody.json`.
    pub origin_record: String,
    /// The origin's tenant.
    pub tenant: String,
    /// The origin's effective custody when it sent the node: always Open.
    pub verdict: VerdictWord,
}

impl RemoteCustody {
    /// The record of a node of `origin_job` (record digest `origin_record`)
    /// in `tenant`.
    pub fn new(origin_job: &str, origin_record: &str, tenant: &Tenant) -> Self {
        Self {
            schema: CUSTODY_REMOTE_SCHEMA.to_string(),
            origin_job: origin_job.to_string(),
            origin_record: origin_record.to_string(),
            tenant: tenant.to_string(),
            verdict: VerdictWord::Open,
        }
    }

    /// Write it to `dir/custody.remote.json`, created once, mode 0400.
    pub fn write_in(&self, dir: &Path) -> Result<()> {
        use std::io::Write as _;
        let path = dir.join(super::CUSTODY_REMOTE);
        let bytes = serde_json::to_vec(self)?;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o400);
        let io = |source| TrainError::Io {
            path: path.clone(),
            source,
        };
        let mut file = options.open(&path).map_err(io)?;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(io)
    }

    /// Read `dir/custody.remote.json`: `None` when there is none.
    pub fn read_in(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join(super::CUSTODY_REMOTE);
        match std::fs::read(&path) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes).map_err(|e| {
                TrainError::other(format!("custody: {}: {e}", path.display()))
            })?)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(source) => Err(TrainError::Io { path, source }),
        }
    }
}

/// A judge for tests, by rule: Restricted when the tenant is restricted, a
/// value is marked, or a string leaf starts with one of its restricted
/// prefixes (`tenant`, `marker`, `restricted-record`); Open otherwise. Each
/// absolute path a leaf names is one of the judgement's reads, with a
/// digest of the bytes it holds when judged, so a read that changes changes
/// the digest of a node's reads.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    #[derive(Debug, Default)]
    pub(crate) struct RuleJudge {
        restricted: Mutex<Vec<String>>,
        seen: Mutex<Vec<LaunchInputs>>,
    }

    impl RuleJudge {
        pub(crate) fn new() -> Arc<Self> {
            Arc::new(Self::default())
        }

        /// Judge a leaf that starts with `prefix` Restricted from now on.
        pub(crate) fn restrict(&self, prefix: impl Into<String>) {
            self.restricted.lock().unwrap().push(prefix.into());
        }

        /// Every value judged so far, with its origin.
        pub(crate) fn judged(&self) -> Vec<(Origin, serde_json::Value)> {
            self.seen
                .lock()
                .unwrap()
                .iter()
                .flat_map(|inputs| inputs.values.clone())
                .collect()
        }
    }

    impl LaunchJudge for RuleJudge {
        fn judge(
            &self,
            base: &LaunchBase,
            inputs: &LaunchInputs,
            tenant: &Tenant,
            _scope: &JobScope,
        ) -> Judgement {
            self.seen.lock().unwrap().push(inputs.clone());
            let restricted = self.restricted.lock().unwrap().clone();
            let mut reasons = Vec::new();
            let mut reads = Vec::new();
            if tenant.is_restricted() {
                reasons.push(reason(ReasonCode::Tenant));
            }
            for (origin, value) in &inputs.values {
                let at = |code| Reason {
                    code,
                    origin: Some(origin.clone()),
                    pointer: String::new(),
                };
                if crate::custody::markers::marked(value) {
                    reasons.push(at(ReasonCode::Marker));
                }
                let mut pending = vec![value];
                while let Some(value) = pending.pop() {
                    match value {
                        serde_json::Value::String(text) => {
                            if restricted.iter().any(|prefix| text.starts_with(prefix)) {
                                reasons.push(at(ReasonCode::RestrictedRecord));
                            }
                            // A path, as the resolver reads one: an
                            // absolute one, or a relative one that exists
                            // under the launch's folder or a node's `cwd`,
                            // by its canonical path and bytes.
                            let found = if text.starts_with('/') {
                                Some(std::path::PathBuf::from(text))
                            } else {
                                std::iter::once(&base.cwd)
                                    .chain(&base.node_cwds)
                                    .map(|dir| dir.join(text))
                                    .find(|path| path.exists())
                                    .and_then(|path| path.canonicalize().ok())
                            };
                            if let Some(path) = found {
                                let bytes = std::fs::read(&path).unwrap_or_default();
                                reads.push(Read::Record {
                                    value: format!(
                                        "{}:{}",
                                        path.display(),
                                        faster_hex::hex_string(&Sha256::digest(&bytes))
                                    ),
                                });
                            }
                        }
                        serde_json::Value::Array(values) => pending.extend(values),
                        serde_json::Value::Object(object) => pending.extend(object.values()),
                        serde_json::Value::Null
                        | serde_json::Value::Bool(_)
                        | serde_json::Value::Number(_) => {}
                    }
                }
            }
            Judgement {
                verdict: if reasons.is_empty() {
                    Verdict::Open
                } else {
                    Verdict::Restricted(reasons)
                },
                grants: Vec::new(),
                reads,
                leaves: Default::default(),
            }
        }

        fn judged_env(&self) -> Result<Vec<String>> {
            Ok(Vec::new())
        }

        fn restriction_epoch(&self) -> u64 {
            1
        }
    }
}

#[cfg(test)]
mod tests;
