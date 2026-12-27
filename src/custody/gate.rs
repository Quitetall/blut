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
use super::judge::{Bounds, JudgeBase};
use super::record::{self, RuntimeInputs};
use super::{
    Cause, CustodyReceipt, JobScope, Judgement, LaunchBase, LaunchInputs, LogEntry, Origin, Read,
    Reason, ReasonCode, StageEnv, Verdict, VerdictWord,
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
    /// Judge `inputs`, resolved against `base` (its bases, the stage
    /// environment and the job), in `tenant`.
    fn judge(&self, base: &JudgeBase<'_>, inputs: &LaunchInputs, tenant: &Tenant) -> Judgement;

    /// The owner's `judged_env` list (§5.5): inherited variables whose
    /// values are judged as sources.
    fn judged_env(&self) -> Result<Vec<String>>;

    /// The restriction epoch of the stores the judge reads now: the dataset
    /// registry's and the model registry's, each with its generation, so a
    /// write to either, or either replaced, moves it. `None` when it cannot
    /// be read (a store whose epoch or triggers are missing, or a read
    /// error): unknown, never the same as any other ([`same_epoch`]). Read
    /// it before judging: a record names the epoch its judgement saw at
    /// most.
    fn restriction_epoch(&self) -> Option<RestrictionEpoch>;

    /// A runtime gate tightened job `job` (§4.2, §9): what rests on it is
    /// re-judged, and the sidecars hold until it has been. Nothing by
    /// default: a test's judge reads no stores.
    fn tightened(&self, job: &str) {
        let _ = job;
    }
}

/// One store's part of a [`RestrictionEpoch`] (§5.5, §5.7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreEpoch {
    /// The store does not exist.
    Absent,
    /// Its restriction epoch, and the generation nonce its custody tables
    /// were created with (`None` for one an older binary installed).
    At {
        epoch: u64,
        generation: Option<String>,
    },
}

impl StoreEpoch {
    /// `store`'s part, read from `conn` (`None`: the store does not
    /// exist). `None` when it cannot be read: its epoch table or a trigger
    /// is missing, or a read fails.
    fn read(conn: Option<rusqlite::Connection>, store: super::schema::Store) -> Option<Self> {
        let Some(conn) = conn else {
            return Some(Self::Absent);
        };
        let epoch = super::schema::restriction_epoch(&conn, store).ok()??;
        let generation = super::schema::store_generation(&conn).ok()?;
        Some(Self::At { epoch, generation })
    }

    fn epoch(&self) -> u64 {
        match self {
            Self::Absent => 0,
            Self::At { epoch, .. } => *epoch,
        }
    }
}

/// The restriction epoch of the stores a judge reads (§4.2, §5.5): each
/// store's own, compared whole. A judgement holds while it reads the same;
/// any part that moved (a write, a store replaced or created) judges again.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestrictionEpoch {
    /// The dataset registry's.
    pub registry: StoreEpoch,
    /// The model registry's.
    pub models: StoreEpoch,
}

impl RestrictionEpoch {
    /// The number a record or a log line names for people to read: the
    /// stores' epochs summed, 0 for an unknown epoch. Never compared: two
    /// epochs are the same only by [`same_epoch`].
    pub fn recorded(epoch: Option<&Self>) -> u64 {
        epoch.map_or(0, |epoch| {
            epoch.registry.epoch().saturating_add(epoch.models.epoch())
        })
    }
}

/// Whether two reads of the restriction epoch are the same: both known and
/// equal. An unknown epoch is the same as none, itself included, so what
/// was judged at one is never held.
pub fn same_epoch(a: Option<&RestrictionEpoch>, b: Option<&RestrictionEpoch>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if a == b)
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
    fn judge(&self, base: &JudgeBase<'_>, inputs: &LaunchInputs, tenant: &Tenant) -> Judgement {
        let judged = crate::export::authorities::judge_by_stores(&self.stores, |authorities| {
            super::judge::judge_launch(base, inputs, tenant, authorities)
        });
        match judged {
            Ok(judgement) => judgement,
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

    fn restriction_epoch(&self) -> Option<RestrictionEpoch> {
        let registry = StoreEpoch::read(self.registry().ok()?, super::schema::Store::Registry)?;
        let models = StoreEpoch::read(
            crate::model_registry::open_read_only(&self.stores.models).ok()?,
            super::schema::Store::Models,
        )?;
        Some(RestrictionEpoch { registry, models })
    }

    fn tightened(&self, job: &str) {
        super::sweep::after_tightening(&self.stores, job);
    }
}

/// Say that the restriction epoch cannot be read, and what puts it back.
fn warn_unknown_epoch() {
    tracing::warn!(
        "custody: the restriction epoch of this host's stores cannot be read (a store whose \
         epoch table or triggers are missing: run `blut export migrate`); nothing judged holds \
         until it can, and nothing leaves this machine"
    );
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
    fn judge(&self, _: &JudgeBase<'_>, _: &LaunchInputs, _: &Tenant) -> Judgement {
        restricted(ReasonCode::Store)
    }
    fn judged_env(&self) -> Result<Vec<String>> {
        Err(TrainError::other("custody: no stores"))
    }
    fn restriction_epoch(&self) -> Option<RestrictionEpoch> {
        None
    }
}

/// The working directory of this process, canonical when it can be.
fn process_cwd() -> PathBuf {
    std::env::current_dir()
        .map(|cwd| cwd.canonicalize().unwrap_or(cwd))
        .unwrap_or_else(|_| PathBuf::from("/"))
}

/// The stage environment of a run from this process (§3.2): this
/// process's environment, then the run-facts variables `run_env` every
/// process of the run is given (`BLUT_JOB_DIR`, `BLUT_TRIAL_DIR`, ...),
/// which win, as they do when a stage starts. A command node's leaves are
/// read with its own ([`StageEnv::command`]).
pub fn stage_env(run_env: &[(String, String)]) -> StageEnv {
    StageEnv::of_process(run_env)
}

/// The bases of a launch from this process (§3.2): its working directory
/// and home, and each node's working directory of `plan`, all canonical;
/// the names of the stage environment `env` ([`stage_env`]) and a digest
/// of their values, never the values.
pub fn launch_base(plan: Option<&CompiledPlan>, env: &StageEnv) -> LaunchBase {
    let cwd = process_cwd();
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .and_then(|home| home.canonicalize().ok());
    let mut digest = Sha256::new();
    for (name, value) in env.vars() {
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
        env_names: env.vars().keys().cloned().collect(),
        env_digest: faster_hex::hex_string(&digest.finalize()),
        host_id: crate::host_identity::hostname(),
    }
}

/// Add the environment values a launch's stages are handed by name (§3.1,
/// `Env`): each name of `names` (the `env_pass` names of the command nodes
/// judged) and each name of the owner's `judged_env` list, as the stage
/// environment `env` ([`stage_env`], read now) holds them, which is what a
/// stage started now is handed. `Err` when that list cannot be read.
fn add_env(
    inputs: &mut LaunchInputs,
    mut names: BTreeSet<String>,
    judge: &dyn LaunchJudge,
    env: &StageEnv,
) -> Result<()> {
    let listed = judge.judged_env();
    if let Ok(listed) = &listed {
        names.extend(listed.iter().cloned());
    }
    inputs.add_env(names, |name| env.get(name).cloned());
    listed.map(|_| ())
}

/// Judge a node another host asked this one to run (§4.3, §14) by this
/// host's stores and filesystem: its `args` (origin [`Origin::Node`],
/// `node` its registered stage, recorded as the args' stage:
/// [`remote_node_inputs`]), and the values of this host's stage environment it
/// is handed by name (its `env_pass` names and this host's `judged_env`
/// list), resolved against this host's bases in `scope`: this process's
/// folder, the node's job directory and, as a launch's own nodes are, the
/// node's `cwd`, where its command runs and reads relative paths. The
/// origin judged it by its own stores; a path or a variable open there may
/// name what is restricted here. A `judged_env` list that cannot be read
/// makes it Restricted (`store`).
pub fn judge_remote_node(
    judge: &dyn LaunchJudge,
    node: &str,
    args: &serde_json::Value,
    tenant: &Tenant,
    scope: &JobScope,
) -> Verdict {
    let env = stage_env(&[]);
    let mut base = launch_base(None, &env);
    base.node_cwds = super::inputs::node_cwds_of([args], &base.cwd);
    let mut inputs = remote_node_inputs(node, args);
    let listed = add_env(&mut inputs, node_env_pass(args), judge, &env);
    let judgement = judge.judge(
        &JudgeBase {
            launch: &base,
            env: &env,
            scope,
            bounds: Bounds::DEFAULT,
        },
        &inputs,
        tenant,
    );
    match listed {
        Ok(()) => judgement.verdict,
        Err(error) => {
            tracing::warn!("custody: this host's judged_env list cannot be read: {error}");
            with_reason(&judgement.verdict, ReasonCode::Store)
        }
    }
}

/// The inputs of a node another host sent: its `args`, origin
/// [`Origin::Node`], as the args of its registered stage `node`, which this
/// host runs them with. A command node's engine-owned fields (its
/// `node_id`, its `effect`) are then read as the engine's, as they are in
/// a launch here (`engine_fields`, §3.3); any other stage's are judged
/// leaf by leaf.
pub(crate) fn remote_node_inputs(node: &str, args: &serde_json::Value) -> LaunchInputs {
    let mut inputs = LaunchInputs::default();
    inputs.push_staged(
        Origin::Node {
            id: node.to_string(),
        },
        args.clone(),
        Some(node),
    );
    inputs
}

/// The `env_pass` names of a node's `args`: a command node is handed their
/// values by name.
fn node_env_pass(args: &serde_json::Value) -> BTreeSet<String> {
    match args.get("env_pass") {
        Some(serde_json::Value::Array(passed)) => passed
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::to_string)
            .collect(),
        _ => BTreeSet::new(),
    }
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
    restriction_epoch: Option<RestrictionEpoch>,
    run: Arc<RunCustody>,
    admitted: Admitted,
}

/// What a launch was let through only because it was Open (§4.1): asked
/// again once it is recorded, when it may no longer be.
#[derive(Debug, Default)]
struct Admitted {
    /// `--require-open`, with what names the launch.
    open: Option<String>,
    /// A launcher that runs the whole plan off the box, with what names the
    /// launch.
    off_box: Option<(crate::config::launcher::LaunchTarget, String)>,
}

impl JudgedLaunch {
    /// Judge the launch of `job_id` (its directory `job_dir`, not yet
    /// written) in `tenant` with `inputs`, by [`launch_judge`]. `plan` is
    /// the plan it runs: it names the nodes' working directories (bases)
    /// and the environment its command nodes are handed (added to
    /// `inputs` here). `run_env` is the run-facts variables every process
    /// of the run is given (`RunFacts::env`): with this process's
    /// environment, the stage environment `$NAME` expands from (§3.2).
    pub fn judge(
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        inputs: LaunchInputs,
        plan: Option<&CompiledPlan>,
        run_env: &[(String, String)],
    ) -> Self {
        Self::judge_by(
            launch_judge(),
            job_id,
            job_dir,
            tenant,
            inputs,
            plan,
            run_env,
        )
    }

    /// [`judge`](Self::judge) by `judge`.
    pub fn judge_by(
        judge: Arc<dyn LaunchJudge>,
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        mut inputs: LaunchInputs,
        plan: Option<&CompiledPlan>,
        run_env: &[(String, String)],
    ) -> Self {
        let env = stage_env(run_env);
        let base = launch_base(plan, &env);
        let listed = add_env(
            &mut inputs,
            plan.map(super::inputs::env_pass_names).unwrap_or_default(),
            judge.as_ref(),
            &env,
        );
        let scope = JobScope {
            job_id: job_id.to_string(),
            job_dir: job_dir.to_path_buf(),
        };
        // The epoch is read before the judgement: a restriction that
        // commits while it runs is newer than the record says, so the
        // record is judged again ([`record_in`](Self::record_in)) and a
        // sweep revisits it, never skips it.
        let restriction_epoch = judge.restriction_epoch();
        let mut judgement = judge.judge(
            &JudgeBase {
                launch: &base,
                env: &env,
                scope: &scope,
                bounds: Bounds::DEFAULT,
            },
            &inputs,
            tenant,
        );
        if let Err(error) = listed {
            // A value the owner listed went unjudged.
            tracing::warn!("custody: {error}");
            judgement.verdict = with_reason(&judgement.verdict, ReasonCode::Store);
        }
        if restriction_epoch.is_none() {
            // No judgement holds at an epoch that cannot be read.
            warn_unknown_epoch();
            judgement.verdict = with_reason(&judgement.verdict, ReasonCode::Store);
        }
        let run = Arc::new(RunCustody::new(
            scope,
            tenant,
            base.clone(),
            run_env.to_vec(),
            judge,
            inputs.clone(),
            restriction_epoch.clone(),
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
            admitted: Admitted::default(),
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
    /// Open, before anything of it is written (§4.1). `what` names it. One
    /// let through is refused again by [`record`](Self::record) when its
    /// record is no longer Open.
    pub fn require_open(&mut self, required: bool, what: &str) -> std::result::Result<(), NotOpen> {
        if !required {
            return Ok(());
        }
        if !matches!(self.verdict(), Verdict::Open) {
            return Err(NotOpen {
                what: what.to_string(),
                line: self.stderr_line(),
            });
        }
        self.admitted.open = Some(what.to_string());
        Ok(())
    }

    /// Refuse a launch to `target` that runs the whole plan off this
    /// machine (slurm, ray, k8s, cloud) unless it is Open in an open
    /// tenant (§4.1, [`require_placeable`]). `what` names the launch. One
    /// let through is refused again by [`record`](Self::record) when its
    /// record is no longer Open.
    pub fn require_placeable(
        &mut self,
        target: crate::config::launcher::LaunchTarget,
        what: &str,
    ) -> Result<()> {
        require_placeable(&self.tenant, self.class(), target, what)?;
        if target.runs_plan_off_box() {
            self.admitted.off_box = Some((target, what.to_string()));
        }
        Ok(())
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
    ///
    /// Once the record is in the index, where a sweep finds it, an Open
    /// launch is judged again if the registry's restriction epoch moved
    /// since its judgement (a restriction that committed while it waited
    /// for the scheduler lock, or while it was judged): one no longer Open
    /// is revoked (`Revoked{epoch}` in its log) before anything of it
    /// runs. A revocation the log cannot record refuses the launch.
    ///
    /// A launch let through only because it was Open (`--require-open`,
    /// a launcher that runs the whole plan off the box) is refused when it
    /// is no longer Open now that it is recorded, revoked here or by a sweep
    /// meanwhile: nothing more of it may be written or run. A
    /// `--require-open` refusal is [`TrainError::NotOpen`].
    pub fn record_in(&self, index: &crate::lineage_db::LineageDb) -> Result<CustodyReceipt> {
        let receipt = record::record_launch(
            &self.job_dir,
            &record::Launch {
                job_id: &self.job_id,
                tenant: &self.tenant,
                base: &self.base,
                inputs: &self.inputs,
                judgement: &self.judgement,
                restriction_epoch: RestrictionEpoch::recorded(self.restriction_epoch.as_ref()),
                minted_unix: now_unix(),
            },
            index,
        )?;
        let mut revoked = None;
        if matches!(self.verdict(), Verdict::Open) {
            let settled = self.run.settle(
                &LaunchInputs::default(),
                &stage_env(&self.run.run_env),
                false,
            );
            if let Some(reasons) = settled.restricted {
                self.run.revoke(settled.epoch, reasons.clone())?;
                let verdict = Verdict::Restricted(reasons);
                print_verdict(&self.job_id, &verdict);
                revoked = Some(verdict);
            }
        }
        self.still_admitted(revoked)?;
        Ok(receipt)
    }

    /// Refuse a launch let through only because it was Open ([`Admitted`])
    /// that is not Open now: `revoked` is its revocation by
    /// [`record_in`](Self::record_in), if it was revoked there.
    fn still_admitted(&self, revoked: Option<Verdict>) -> Result<()> {
        if self.admitted.open.is_none() && self.admitted.off_box.is_none() {
            return Ok(());
        }
        if self.run.is_open() {
            return Ok(());
        }
        let verdict =
            revoked.unwrap_or_else(|| Verdict::Restricted(vec![reason(ReasonCode::Unjudgeable)]));
        if let Some(what) = &self.admitted.open {
            return Err(TrainError::NotOpen(NotOpen {
                what: what.clone(),
                line: verdict.stderr_line(&self.job_id),
            }));
        }
        if let Some((target, what)) = &self.admitted.off_box {
            require_placeable(&self.tenant, DataClass::Restricted, *target, what)?;
        }
        Ok(())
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
    /// Everything judged Open so far, as judged: the launch's full argument
    /// set (its environment values held in memory only, never written),
    /// on a resume everything the job recorded, and each Open runtime
    /// addition. A registry change judges it all again
    /// ([`RunCustody::settle`]).
    inputs: LaunchInputs,
    /// The restriction epoch all of `inputs` was judged Open at (read
    /// before it was judged).
    judged_epoch: Option<RestrictionEpoch>,
    /// Bumped as `inputs` grows: a judgement of all of it again commits
    /// only while nothing joined it meanwhile.
    generation: u64,
}

/// What [`RunCustody::settle`] found.
struct Settled {
    /// The restriction epoch it was all judged at, as a record names it
    /// ([`RestrictionEpoch::recorded`]).
    epoch: u64,
    /// The judgement of what was added; `None` when nothing was, or when
    /// what was judged before is no longer Open.
    judgement: Option<Judgement>,
    /// Why the job is no longer Open, when it is not: what was judged
    /// before, or what was added.
    restricted: Option<Vec<Reason>>,
}

/// How many times [`RunCustody::settle`] judges again under a registry that
/// keeps moving before it calls the job unjudgeable.
const SETTLE_ROUNDS: usize = 8;

/// A job's custody while it runs (§4.2, §4.3).
#[derive(Debug)]
pub struct RunCustody {
    scope: JobScope,
    tenant: Tenant,
    base: LaunchBase,
    /// On a resume, the record's bases and everything the job recorded
    /// (§4.3): judged again with those bases too whenever the registry
    /// moves, as the resume judged them (AL-L10). `None` for a launch.
    recorded: Option<(LaunchBase, LaunchInputs)>,
    /// The run-facts variables every process of the run is given: with
    /// this process's environment, the stage environment (§3.2).
    run_env: Vec<(String, String)>,
    judge: Arc<dyn LaunchJudge>,
    tightened: AtomicBool,
    /// The next `spawn-N`, once the directory was read: held while a
    /// spawn is admitted, so spawns are numbered and recorded one at a
    /// time.
    next_spawn: Mutex<Option<u32>>,
    /// The run's cancel token, once the executor binds it
    /// ([`bind_cancel`](Self::bind_cancel)): a tightening the log cannot
    /// record cancels the run.
    cancel: Mutex<Option<tokio_util::sync::CancellationToken>>,
    state: Mutex<GateState>,
}

impl RunCustody {
    fn new(
        scope: JobScope,
        tenant: &Tenant,
        base: LaunchBase,
        run_env: Vec<(String, String)>,
        judge: Arc<dyn LaunchJudge>,
        inputs: LaunchInputs,
        judged_epoch: Option<RestrictionEpoch>,
    ) -> Self {
        Self {
            scope,
            tenant: tenant.clone(),
            base,
            recorded: None,
            run_env,
            judge,
            tightened: AtomicBool::new(false),
            next_spawn: Mutex::new(None),
            cancel: Mutex::new(None),
            state: Mutex::new(GateState {
                judged: inputs.leaf_digests(),
                inputs,
                judged_epoch,
                generation: 0,
            }),
        }
    }

    /// Judge `plan`, resumed in the job directory `job_dir` of `job_id` in
    /// `tenant`, with this process's bases and `run_env`, the run-facts
    /// variables the resumed run's processes are given (§4.3), together
    /// with everything the job recorded (its launch's full argument set,
    /// each spawn, delta and earlier resume), again: with the resume's
    /// bases and with the record's, the environment values it recorded by
    /// name as this process holds them. The resume's own inputs go to
    /// `custody-inputs.d/resume-N.json` and its verdict to the log
    /// (`Resumed`), so the job's effective custody is the stricter of the
    /// two; its gates start from all of it. A record whose inputs cannot be
    /// read resumes Restricted. A job without a v2 record (legacy) is not
    /// judged: it stays withheld and resumes Restricted. Returns the
    /// resume's own verdict.
    ///
    /// `options` is what the resumed run is handed beside its plan (the
    /// trial's other jobs, G11), judged and recorded with it.
    ///
    /// `Err` when the log cannot record the resume: the log is the only
    /// durable carrier of a restricted resume, so such a resume is refused.
    pub fn resume(
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        plan: &CompiledPlan,
        run_env: &[(String, String)],
        options: LaunchInputs,
    ) -> Result<(Verdict, Arc<Self>)> {
        Self::resume_by(
            launch_judge(),
            job_id,
            job_dir,
            tenant,
            plan,
            run_env,
            options,
        )
    }

    /// [`resume`](Self::resume) by `judge`.
    pub fn resume_by(
        judge: Arc<dyn LaunchJudge>,
        job_id: &str,
        job_dir: &Path,
        tenant: &Tenant,
        plan: &CompiledPlan,
        run_env: &[(String, String)],
        options: LaunchInputs,
    ) -> Result<(Verdict, Arc<Self>)> {
        let env = stage_env(run_env);
        let base = launch_base(Some(plan), &env);
        let scope = JobScope {
            job_id: job_id.to_string(),
            job_dir: job_dir.to_path_buf(),
        };
        let epoch = judge.restriction_epoch();
        let mut kept = None;
        let (verdict, inputs) = if let Ok(Some(found)) = record::read_record(job_dir) {
            let seq = next_seq(job_dir, RuntimeInputs::Resume);
            let mut inputs = LaunchInputs::runtime(plan, &Origin::Resume { seq });
            inputs.append(options);
            let (mut recorded, env_entries, unread) = recorded_inputs(job_dir, &found);
            let mut names = super::inputs::env_pass_names(plan);
            names.extend(env_entries.iter().map(|(name, _)| name.clone()));
            let listed = add_env(&mut inputs, names, judge.as_ref(), &env);
            // An environment value the job recorded is kept only as its
            // digest, so it is judged again only when the stage environment
            // holds it now (AL-L11): one missing or changed is a read the
            // resume cannot judge again, and it resumes Restricted.
            let drifted = drifted_env(&env_entries, &env);
            let judge_in = |launch: &LaunchBase, inputs: &LaunchInputs| {
                judge.judge(
                    &JudgeBase {
                        launch,
                        env: &env,
                        scope: &scope,
                        bounds: Bounds::DEFAULT,
                    },
                    inputs,
                    tenant,
                )
            };
            let judgement = judge_in(&base, &inputs);
            let mut verdict = judgement.verdict.clone();
            if !recorded.values.is_empty() {
                for launch in [&base, &found.base] {
                    verdict = stricter(verdict, judge_in(launch, &recorded).verdict);
                }
            }
            if listed.is_err() || unread {
                verdict = with_reason(&verdict, ReasonCode::Store);
            }
            if epoch.is_none() {
                // No judgement holds at an epoch that cannot be read.
                warn_unknown_epoch();
                verdict = with_reason(&verdict, ReasonCode::Store);
            }
            if !drifted.is_empty() {
                let mut reasons = verdict.reasons().to_vec();
                reasons.extend(drifted.into_iter().map(|name| Reason {
                    code: ReasonCode::Drifted,
                    origin: Some(Origin::Env { name }),
                    pointer: String::new(),
                }));
                verdict = Verdict::Restricted(reasons);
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
            record::append_log(job_dir, &entry).map_err(|error| {
                TrainError::other(format!(
                    "custody: the log of job {job_id} cannot record its resume ({error}), \
                     and the log is all that keeps a restricted resume on this machine. \
                     Nothing ran"
                ))
            })?;
            if entry.tightens() {
                judge.tightened(job_id);
            }
            if !recorded.values.is_empty() {
                kept = Some((found.base.clone(), recorded.clone()));
            }
            recorded.append(inputs);
            (verdict, recorded)
        } else {
            // No record to judge against (legacy, §12): withheld, and
            // Restricted here.
            (
                Verdict::Restricted(vec![reason(ReasonCode::Unjudgeable)]),
                LaunchInputs::default(),
            )
        };
        let mut run = Self::new(scope, tenant, base, run_env.to_vec(), judge, inputs, epoch);
        run.recorded = kept;
        let run = Arc::new(run);
        if !matches!(verdict, Verdict::Open) {
            run.tightened.store(true, Ordering::SeqCst);
        }
        Ok((verdict, run))
    }

    /// The job.
    pub fn job_id(&self) -> &str {
        &self.scope.job_id
    }

    /// The job's directory.
    pub(crate) fn job_dir(&self) -> &Path {
        &self.scope.job_dir
    }

    /// The job's tenant.
    pub fn tenant(&self) -> &Tenant {
        &self.tenant
    }

    /// Bind the run's cancel token: from now on a tightening the job's log
    /// cannot record cancels the run (§4.2).
    pub(crate) fn bind_cancel(&self, token: tokio_util::sync::CancellationToken) {
        *self
            .cancel
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(token);
    }

    /// Whether the job's effective custody is Open now: its tenant is open,
    /// no gate tightened it here, and its record and log say Open (§5.3).
    /// Anything unreadable is not Open.
    pub fn is_open(&self) -> bool {
        !self.tightened.load(Ordering::SeqCst)
            && !self.tenant.is_restricted()
            && matches!(
                record::effective_in(&self.scope.job_dir),
                Ok(VerdictWord::Open)
            )
    }

    /// Whether the job `writer` (of this host's jobs directory, beside this
    /// job's) is effectively Open now, with the custody record whose SHA-256
    /// is `record` (hex): a shared cache entry it wrote is taken by an Open
    /// job only then (§10).
    pub fn writer_open(&self, writer: &str, record: &str) -> bool {
        let job_dir = if writer == self.scope.job_id {
            if !self.is_open() {
                return false;
            }
            self.scope.job_dir.clone()
        } else {
            if !crate::export::safe_job_component(writer) {
                return false;
            }
            let Some(jobs) = self.scope.job_dir.parent() else {
                return false;
            };
            jobs.join(writer)
        };
        matches!(record::effective_in(&job_dir), Ok(VerdictWord::Open))
            && std::fs::read(job_dir.join(super::CUSTODY_RECORD))
                .is_ok_and(|bytes| faster_hex::hex_string(&Sha256::digest(&bytes)) == record)
    }

    /// Whether the job's bytes may leave this machine now (§4.2, §10): its
    /// effective custody is Open once the restriction epoch is settled.
    /// Every point where bytes leave the box asks this right before it
    /// sends, not [`is_open`](Self::is_open) alone: a restriction that
    /// committed since the job was last judged (a registry write whose sweep
    /// never ran or failed, a long wait for a peer) moves the epoch, and
    /// everything judged so far is judged again. A job no longer Open is
    /// revoked (`Revoked{epoch}` in its log) and the answer is false; a
    /// revocation the log cannot record cancels the run.
    pub fn check_before_leaving(&self) -> bool {
        if !self.is_open() {
            return false;
        }
        let settled = self.settle(&LaunchInputs::default(), &stage_env(&self.run_env), false);
        if let Some(reasons) = settled.restricted {
            if let Err(error) = self.revoke(settled.epoch, reasons) {
                tracing::error!("custody: {error}");
            }
            return false;
        }
        self.is_open()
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
        std::fs::read(self.scope.job_dir.join(super::CUSTODY_RECORD))
            .ok()
            .map(|bytes| faster_hex::hex_string(&Sha256::digest(&bytes)))
    }

    /// Tighten the job (§4.2): from now on it runs Restricted, and its log
    /// says why (`Tightened{cause}`). An empty `reasons` is logged as
    /// `unjudgeable` (a log line without reasons does not parse).
    ///
    /// The log is the only durable carrier of a tightening: every reader
    /// off this process (the export judge, the sidecars, another job's
    /// cache lookup) sees the job Open without it. So when it cannot be
    /// written the run is cancelled and this is `Err`: what was about to
    /// run under the tightening (a spawn, a node) must not.
    pub fn tighten(&self, cause: Cause, mut reasons: Vec<Reason>) -> Result<()> {
        self.tightened.store(true, Ordering::SeqCst);
        if reasons.is_empty() {
            reasons.push(reason(ReasonCode::Unjudgeable));
        }
        self.log(&LogEntry::Tightened {
            at_unix: now_unix(),
            cause,
            reasons,
        })
    }

    /// Revoke the job's launch judgement (§9): the registry's restriction
    /// `epoch` no longer holds it Open, for `reasons`. As
    /// [`tighten`](Self::tighten), `Err` (and the run cancelled) when the
    /// log cannot record it.
    fn revoke(&self, epoch: u64, mut reasons: Vec<Reason>) -> Result<()> {
        self.tightened.store(true, Ordering::SeqCst);
        if reasons.is_empty() {
            reasons.push(reason(ReasonCode::Unjudgeable));
        }
        self.log(&LogEntry::Revoked {
            at_unix: now_unix(),
            epoch,
            reasons,
        })
    }

    /// Append `entry`, a tightening, to the job's log; when it cannot be
    /// written, cancel the run and say so.
    fn log(&self, entry: &LogEntry) -> Result<()> {
        let job_id = &self.scope.job_id;
        if let Err(error) = record::append_log(&self.scope.job_dir, entry) {
            tracing::error!(
                "custody: the log of job {job_id} cannot record that it no longer runs Open \
                 ({error}); the run is cancelled"
            );
            if let Some(token) = self
                .cancel
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
            {
                token.cancel();
            }
            return Err(TrainError::other(format!(
                "custody: job {job_id} no longer runs Open, and its log cannot record it \
                 ({error}): the log is all that keeps its outputs on this machine, so nothing \
                 more of it runs"
            )));
        }
        tracing::warn!(
            "custody: job {job_id} tightened to restricted; nothing more of it leaves this machine"
        );
        self.judge.tightened(job_id);
        Ok(())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Judge `inputs` with the record's bases, the stage environment `env`
    /// and the job's scope.
    fn judge_in(&self, inputs: &LaunchInputs, env: &StageEnv) -> Judgement {
        self.judge_with(&self.base, inputs, env)
    }

    /// Judge `inputs` with the bases `base`, the stage environment `env`
    /// and the job's scope.
    fn judge_with(&self, base: &LaunchBase, inputs: &LaunchInputs, env: &StageEnv) -> Judgement {
        self.judge.judge(
            &JudgeBase {
                launch: base,
                env,
                scope: &self.scope,
                bounds: Bounds::DEFAULT,
            },
            inputs,
            &self.tenant,
        )
    }

    /// Judge `added` (nothing, a spawned sub-plan, a node's args and
    /// environment values) with the stage environment `env`, at one
    /// restriction epoch with everything judged so far (§4.2): the epoch is
    /// read before judging; when it moved since everything so far was
    /// judged, that is judged again first (a restriction that committed
    /// after the launch was judged: a long wait for the scheduler lock, a
    /// long queue); and the result commits only while the epoch still reads
    /// the same once it is all judged, else it is all judged again. What is
    /// added Open joins what was judged so far when `keep`. A registry that
    /// keeps moving leaves the job unjudgeable.
    fn settle(&self, added: &LaunchInputs, env: &StageEnv, keep: bool) -> Settled {
        for _ in 0..SETTLE_ROUNDS {
            let epoch = self.judge.restriction_epoch();
            if epoch.is_none() {
                // Nothing judged holds at an epoch that cannot be read.
                warn_unknown_epoch();
                break;
            }
            let (stale, generation) = {
                let state = self.lock();
                (
                    (!same_epoch(state.judged_epoch.as_ref(), epoch.as_ref()))
                        .then(|| state.inputs.clone()),
                    state.generation,
                )
            };
            let rejudged = stale.is_some();
            if let Some(stale) = stale {
                // On a resume, what the job recorded is judged with the
                // record's bases too, as the resume judged it (AL-L10): a
                // relative path the original launch resolved in its own
                // folder is judged there again.
                let mut verdict = self.judge_in(&stale, env).verdict;
                if let Some((base, recorded)) = &self.recorded {
                    verdict = stricter(verdict, self.judge_with(base, recorded, env).verdict);
                }
                if let Verdict::Restricted(reasons) = verdict {
                    return Settled {
                        epoch: RestrictionEpoch::recorded(epoch.as_ref()),
                        judgement: None,
                        restricted: Some(reasons),
                    };
                }
            }
            let judgement = (!added.values.is_empty()).then(|| self.judge_in(added, env));
            if !same_epoch(self.judge.restriction_epoch().as_ref(), epoch.as_ref()) {
                continue;
            }
            let mut state = self.lock();
            // Everything joined so far was judged at this epoch: by an
            // earlier gate, or here, with nothing joining it meanwhile.
            if !same_epoch(state.judged_epoch.as_ref(), epoch.as_ref())
                && !(rejudged && state.generation == generation)
            {
                continue;
            }
            let recorded = RestrictionEpoch::recorded(epoch.as_ref());
            state.judged_epoch = epoch;
            let restricted = match judgement.as_ref().map(|judgement| &judgement.verdict) {
                Some(Verdict::Restricted(reasons)) => Some(reasons.clone()),
                Some(Verdict::Open) | None => {
                    if keep && !added.values.is_empty() {
                        state.judged.extend(added.leaf_digests());
                        state.inputs.append(added.clone());
                        state.generation = state.generation.wrapping_add(1);
                    }
                    None
                }
            };
            return Settled {
                epoch: recorded,
                judgement,
                restricted,
            };
        }
        Settled {
            epoch: RestrictionEpoch::recorded(self.judge.restriction_epoch().as_ref()),
            judgement: None,
            restricted: Some(vec![reason(ReasonCode::Unjudgeable)]),
        }
    }

    /// Spawn admission (§4.2): judge the sub-plan `plan`, with the
    /// environment values its command nodes are handed (their `env_pass`
    /// names and the owner's `judged_env` list, as this process holds them),
    /// with the record's bases before it is injected, and record it
    /// (`custody-inputs.d/spawn-N.json`, environment values as digests).
    /// Under Open custody a sub-plan that is not Open tightens the job
    /// (`Tightened{spawn}`), and it is injected all the same (O12). `Err`
    /// when the tightening cannot be logged: the run is cancelled, and the
    /// sub-plan must not be injected.
    pub fn admit_spawn(&self, plan: &CompiledPlan) -> Result<()> {
        let mut next = self
            .next_spawn
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seq = *next.get_or_insert_with(|| next_seq(&self.scope.job_dir, RuntimeInputs::Spawn));
        let env = stage_env(&self.run_env);
        let mut inputs = LaunchInputs::runtime(plan, &Origin::Spawn { seq });
        let listed = add_env(
            &mut inputs,
            super::inputs::env_pass_names(plan),
            self.judge.as_ref(),
            &env,
        );
        let settled = self.is_open().then(|| self.settle(&inputs, &env, true));
        let leaves = settled
            .as_ref()
            .and_then(|settled| settled.judgement.as_ref())
            .map(|judgement| judgement.leaves.clone())
            .unwrap_or_default();
        let seq = match record::write_runtime_inputs(
            &self.scope.job_dir,
            RuntimeInputs::Spawn,
            &inputs,
            &leaves,
        ) {
            Ok(written) => {
                *next = Some(written.saturating_add(1));
                written
            }
            Err(error) => {
                drop(next);
                tracing::warn!(
                    "custody: record spawn {seq} of {}: {error}",
                    self.scope.job_id
                );
                return self.tighten(Cause::Spawn { seq }, vec![reason(ReasonCode::Store)]);
            }
        };
        drop(next);
        let Some(settled) = settled else {
            return Ok(());
        };
        let mut reasons = settled.restricted.unwrap_or_default();
        if let Err(error) = listed {
            // A value the owner listed went unjudged.
            tracing::warn!("custody: {error}");
            reasons.push(reason(ReasonCode::Store));
        }
        if reasons.is_empty() {
            return Ok(());
        }
        self.tighten(Cause::Spawn { seq }, reasons)
    }

    /// The node-start gate (§4.2), just before node `node` starts with
    /// `args`, under Open custody:
    ///
    /// - the registry's restriction epoch is read before judging; when it
    ///   moved, everything judged so far is judged again: the launch's
    ///   launch options, HPO space, marker and environment values included,
    ///   not only node args; and when it moved while the node was judged,
    ///   it is all judged again (`settle`);
    /// - the node's args and the environment values it is handed now (its
    ///   `env_pass` names and the owner's `judged_env` list, as this
    ///   process holds them) are judged as they are now, and its reads
    ///   with them; a leaf not judged yet is recorded as a `Delta`
    ///   (`custody-inputs.d/delta-N.json`, environment values as digests).
    ///
    /// Anything not Open tightens the job (`Tightened{node}`). Returns the
    /// digest of the node's resolved reads, environment values' included,
    /// which salts its cache key (§10), while the job stays Open; `None`
    /// otherwise. `Err` when a tightening cannot be logged: the run is
    /// cancelled, and the node must not start.
    pub fn gate_node(&self, node: &str, args: &serde_json::Value) -> Result<Option<[u8; 32]>> {
        self.gate_staged_node(node, None, args)
    }

    /// [`Self::gate_node`] for a node of the registered stage `stage`, so
    /// its args are read as the launch read them (§3.3, "Engine-owned
    /// fields"). With no stage they are judged leaf by leaf.
    pub fn gate_staged_node(
        &self,
        node: &str,
        stage: Option<&str>,
        args: &serde_json::Value,
    ) -> Result<Option<[u8; 32]>> {
        if !self.is_open() {
            return Ok(None);
        }
        let cause = || Cause::Node {
            node: node.to_string(),
        };
        // The environment a stage started now is handed, read once: its
        // values are judged with the args, against it.
        let stage_env = stage_env(&self.run_env);
        let mut env = LaunchInputs::default();
        let listed = add_env(
            &mut env,
            node_env_pass(args),
            self.judge.as_ref(),
            &stage_env,
        );
        let digests = leaf_digests(args);
        let (unjudged, env_unjudged) = {
            let state = self.lock();
            (
                digests.iter().any(|digest| !state.judged.contains(digest)),
                env.leaf_digests()
                    .iter()
                    .any(|digest| !state.judged.contains(digest)),
            )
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
        inputs.push_staged(origin, args.clone(), stage);
        inputs.append(env);
        let settled = self.settle(&inputs, &stage_env, unjudged || env_unjudged);
        let Some(judgement) = settled.judgement else {
            // What was judged before is no longer Open.
            self.tighten(cause(), settled.restricted.unwrap_or_default())?;
            return Ok(None);
        };
        if (unjudged || env_unjudged)
            && let Err(error) = record::write_runtime_inputs(
                &self.scope.job_dir,
                RuntimeInputs::Delta,
                &inputs,
                &judgement.leaves,
            )
        {
            tracing::warn!("custody: record the args of node {node}: {error}");
            self.tighten(cause(), vec![reason(ReasonCode::Store)])?;
            return Ok(None);
        }
        if let Err(error) = listed {
            // A value the owner listed went unjudged.
            tracing::warn!("custody: {error}");
            self.tighten(cause(), vec![reason(ReasonCode::Store)])?;
            return Ok(None);
        }
        if let Some(reasons) = settled.restricted {
            self.tighten(cause(), reasons)?;
            return Ok(None);
        }
        Ok(Some(reads_digest(
            &judgement.reads,
            &self.base,
            &self.scope.job_dir,
        )))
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
            .scope
            .job_dir
            .canonicalize()
            .unwrap_or_else(|_| self.scope.job_dir.clone());
        cwd.starts_with(&job_dir)
            || cwd == self.base.cwd
            || self.base.workspace.as_deref() == Some(cwd.as_path())
            || self.base.node_cwds.contains(&cwd)
    }
}

/// The next free N of `kind` under the job's `custody-inputs.d/` (1 when
/// none, or when it cannot be read: the write takes the first free one).
/// The stricter of two verdicts: Open only when both are, with the reasons
/// of each that is not.
fn stricter(one: Verdict, other: Verdict) -> Verdict {
    match (one, other) {
        (Verdict::Open, Verdict::Open) => Verdict::Open,
        (one, other) => Verdict::Restricted(
            one.reasons()
                .iter()
                .chain(other.reasons())
                .cloned()
                .collect(),
        ),
    }
}

/// Everything the job in `job_dir` recorded (§5.2): its launch's full
/// argument set (`custody-inputs.json`, by `record`) and each runtime
/// addition (`custody-inputs.d/`), with the environment values among them,
/// which are recorded by name and digest only (`None` when an entry has
/// none); and whether any of it could not be read.
fn recorded_inputs(
    job_dir: &Path,
    found: &blut_types::trust::CustodyRecordV2,
) -> (LaunchInputs, Vec<(String, Option<String>)>, bool) {
    let mut inputs = LaunchInputs::default();
    let mut names = Vec::new();
    let mut unread = false;
    let mut files = Vec::new();
    match record::read_inputs(job_dir, found) {
        Ok(file) => files.push(file),
        Err(error) => {
            tracing::warn!("custody: read what job {} recorded: {error}", found.job_id);
            unread = true;
        }
    }
    match record::read_runtime_inputs(job_dir) {
        Ok(runtime) => files.extend(runtime.into_iter().map(|(_, _, file)| file)),
        Err(error) => {
            tracing::warn!("custody: read what job {} recorded: {error}", found.job_id);
            unread = true;
        }
    }
    for entry in files.into_iter().flat_map(|file| file.inputs) {
        match entry.origin {
            Origin::Env { name } => names.push((name, entry.digest)),
            origin => inputs.push_staged(origin, entry.value, entry.stage.as_deref()),
        }
    }
    (inputs, names, unread)
}

/// The names of the recorded environment values `entries` (name and
/// digest, [`recorded_inputs`]) that the stage environment `env` does not
/// hold now with the digest recorded: unset, changed, or recorded with no
/// digest. Their values cannot be judged again (AL-L11).
fn drifted_env(entries: &[(String, Option<String>)], env: &StageEnv) -> BTreeSet<String> {
    entries
        .iter()
        .filter(|(name, digest)| {
            let now = env.get(name).and_then(|value| {
                record::env_digest(&serde_json::Value::String(value.clone())).ok()
            });
            digest.is_none() || now != *digest
        })
        .map(|(name, _)| name.clone())
        .collect()
}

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

/// The digest of where a node's reads resolved (§10), against the launch's
/// `base` and the job's own directory `job_dir`:
///
/// - the launch's working directory, the GUI workspace and each node's own
///   working directory count by their canonical path, so one argument text
///   resolved in two folders never shares an entry;
/// - a read inside one of them, or inside the job's own directory, does not
///   count: the text that named it is in the key, and the files a node writes
///   there (its outputs, a log it appends to) would otherwise change the
///   salt of its next run, which would never meet its own entry again;
/// - any other path counts by its canonical path, a write target as the path
///   it names, without its stat identity, so a symlink retargeted outside
///   those folders keys as what it reads now; every other read (record,
///   hash, run, model, URL) counts as it is.
fn reads_digest(reads: &[Read], base: &LaunchBase, job_dir: &Path) -> [u8; 32] {
    let canonical = |path: &Path| path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let mut folders: Vec<PathBuf> = std::iter::once(base.cwd.as_path())
        .chain(base.workspace.as_deref())
        .chain(base.node_cwds.iter().map(PathBuf::as_path))
        .map(canonical)
        .collect();
    folders.sort();
    folders.dedup();
    let job_dir = canonical(job_dir);
    let inside = |path: &Path| {
        path.starts_with(&job_dir) || folders.iter().any(|folder| path.starts_with(folder))
    };
    let mut each: Vec<Vec<u8>> = Vec::new();
    for folder in &folders {
        let mut item = b"folder\0".to_vec();
        item.extend_from_slice(folder.as_os_str().as_encoded_bytes());
        each.push(item);
    }
    for read in reads {
        let counted = match read {
            Read::Path { value, .. } => Read::Path {
                value: value.clone(),
                stat: None,
            },
            Read::Write { value, rest } => Read::Path {
                value: value.join(rest),
                stat: None,
            },
            other => other.clone(),
        };
        if let Read::Path { value, .. } = &counted
            && inside(value)
        {
            continue;
        }
        each.push(serde_json::to_vec(&counted).unwrap_or_default());
    }
    each.sort();
    each.dedup();
    let mut digest = Sha256::new();
    digest.update(b"blut.custody.reads.v2\0");
    for item in each {
        digest.update((item.len() as u64).to_le_bytes());
        digest.update(&item);
    }
    digest.finalize().into()
}

/// What a send off this machine asks right before the bytes leave (§4.2,
/// §4.3): whether they still may. Every point where bytes leave the box asks
/// it then, not once at the start. The answer reads the stores as they are
/// now: a restriction that committed since the last judgement (the
/// restriction epoch moved) is judged first. Anything that cannot be judged
/// answers false.
pub trait LeaveCheck: Send + Sync + std::fmt::Debug {
    /// Whether the bytes may leave now.
    fn may_leave(&self) -> bool;
}

impl LeaveCheck for RunCustody {
    fn may_leave(&self) -> bool {
        self.check_before_leaving()
    }
}

/// [`LeaveCheck::may_leave`] on a blocking thread, for async code: a check
/// that judges again reads the stores and the filesystem. A check that
/// cannot run answers false.
pub async fn may_leave_off_thread<C: LeaveCheck + ?Sized + 'static>(check: Arc<C>) -> bool {
    tokio::task::spawn_blocking(move || check.may_leave())
        .await
        .unwrap_or(false)
}

/// How a [`HostJudged`] judges what it holds again.
type Rejudge = Box<dyn Fn(&dyn LaunchJudge) -> Verdict + Send + Sync>;

/// What this host sends off it for work that has no job here, judged by
/// this host's own stores (§4.3): another host's node it ran (an SSH host,
/// a mesh or cloud worker) before its output goes back, or a file the
/// command line names before it is dispatched. It is judged once, reading
/// the restriction epoch first. It is judged again before each send when
/// the epoch moved since ([`check_before_leaving`](Self::check_before_leaving)).
/// Once not Open it stays so.
pub struct HostJudged {
    judge: Arc<dyn LaunchJudge>,
    rejudge: Rejudge,
    /// The epoch read before the last judgement, and its verdict.
    state: Mutex<(Option<RestrictionEpoch>, Verdict)>,
}

impl std::fmt::Debug for HostJudged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f.debug_struct("HostJudged")
            .field("epoch", &state.0)
            .field("verdict", &state.1.word())
            .finish_non_exhaustive()
    }
}

impl HostJudged {
    /// Judge with `rejudge`, by `judge`: the epoch is read first, so a
    /// restriction that commits while it runs is newer than this judgement
    /// and the next check judges again.
    fn by(judge: Arc<dyn LaunchJudge>, rejudge: Rejudge) -> Self {
        let epoch = judge.restriction_epoch();
        let verdict = if epoch.is_some() {
            rejudge(judge.as_ref())
        } else {
            // No judgement holds at an epoch that cannot be read.
            warn_unknown_epoch();
            Verdict::Restricted(vec![reason(ReasonCode::Store)])
        };
        Self {
            judge,
            rejudge,
            state: Mutex::new((epoch, verdict)),
        }
    }

    /// A node another host asked this one to run, judged as
    /// [`judge_remote_node`] judges it.
    pub fn remote_node(
        judge: Arc<dyn LaunchJudge>,
        node: &str,
        args: &serde_json::Value,
        tenant: &Tenant,
        scope: &JobScope,
    ) -> Self {
        let (node, args, tenant, scope) = (
            node.to_string(),
            args.clone(),
            tenant.clone(),
            scope.clone(),
        );
        Self::by(
            judge,
            Box::new(move |judge| judge_remote_node(judge, &node, &args, &tenant, &scope)),
        )
    }

    /// A value this process's command line names (origin
    /// [`Origin::LaunchOptions`]), which leaves the box with no job: a path
    /// is a read of what it names, resolved against this process's bases,
    /// in `scope`.
    pub fn launch_option(
        judge: Arc<dyn LaunchJudge>,
        value: &serde_json::Value,
        tenant: &Tenant,
        scope: &JobScope,
    ) -> Self {
        let (value, tenant, scope) = (value.clone(), tenant.clone(), scope.clone());
        Self::by(
            judge,
            Box::new(move |judge| {
                let env = stage_env(&[]);
                let base = launch_base(None, &env);
                let mut inputs = LaunchInputs::default();
                inputs.push(Origin::LaunchOptions, value.clone());
                judge
                    .judge(
                        &JudgeBase {
                            launch: &base,
                            env: &env,
                            scope: &scope,
                            bounds: Bounds::DEFAULT,
                        },
                        &inputs,
                        &tenant,
                    )
                    .verdict
            }),
        )
    }

    /// The verdict of the last judgement, without reading the stores.
    pub fn verdict(&self) -> Verdict {
        self.lock().1.clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, (Option<RestrictionEpoch>, Verdict)> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether what was judged may leave this machine now: Open, judged
    /// again first when the restriction epoch moved since the last
    /// judgement, at one epoch (a registry that keeps moving leaves it
    /// unjudgeable). Once not Open it stays so.
    pub fn check_before_leaving(&self) -> bool {
        let mut state = self.lock();
        if !matches!(state.1, Verdict::Open) {
            return false;
        }
        for _ in 0..SETTLE_ROUNDS {
            let epoch = self.judge.restriction_epoch();
            if epoch.is_none() {
                // Nothing judged holds at an epoch that cannot be read.
                warn_unknown_epoch();
                break;
            }
            if same_epoch(epoch.as_ref(), state.0.as_ref()) {
                return matches!(state.1, Verdict::Open);
            }
            let verdict = (self.rejudge)(self.judge.as_ref());
            if same_epoch(self.judge.restriction_epoch().as_ref(), epoch.as_ref()) {
                *state = (epoch, verdict);
                return matches!(state.1, Verdict::Open);
            }
        }
        state.1 = Verdict::Restricted(vec![reason(ReasonCode::Unjudgeable)]);
        false
    }
}

impl LeaveCheck for HostJudged {
    fn may_leave(&self) -> bool {
        self.check_before_leaving()
    }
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
/// value is marked, or a string leaf, or the canonical path it names,
/// starts with one of its restricted prefixes (`tenant`, `marker`,
/// `restricted-record`); Open otherwise. Each path a leaf names (an
/// absolute one, or a relative one that exists under the launch's folder or
/// a node's `cwd`) is one of the judgement's reads, by its canonical path
/// with a digest of the bytes it holds when judged, so a read that changes
/// changes the digest of a node's reads. Its restriction epoch is what a
/// test sets.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[derive(Debug)]
    pub(crate) struct RuleJudge {
        restricted: Mutex<Vec<String>>,
        judged_env: Mutex<Vec<String>>,
        seen: Mutex<Vec<LaunchInputs>>,
        envs: Mutex<Vec<StageEnv>>,
        epoch: AtomicU64,
        /// A restriction that commits as the next judgement ends.
        committing: Mutex<Option<String>>,
    }

    impl RuleJudge {
        pub(crate) fn new() -> Arc<Self> {
            Arc::new(Self {
                restricted: Mutex::default(),
                judged_env: Mutex::default(),
                seen: Mutex::default(),
                envs: Mutex::default(),
                epoch: AtomicU64::new(1),
                committing: Mutex::default(),
            })
        }

        /// A restriction of `prefix` that commits, moving the epoch on, as
        /// the next judgement ends: after it saw the registry, before its
        /// launch is recorded.
        pub(crate) fn restrict_while_judging(&self, prefix: impl Into<String>) {
            *self.committing.lock().unwrap() = Some(prefix.into());
        }

        /// Judge a leaf that starts with `prefix`, or that names a path
        /// whose canonical form does, Restricted from now on.
        pub(crate) fn restrict(&self, prefix: impl Into<String>) {
            self.restricted.lock().unwrap().push(prefix.into());
        }

        /// Put `name` on the owner's `judged_env` list.
        pub(crate) fn judge_env(&self, name: impl Into<String>) {
            self.judged_env.lock().unwrap().push(name.into());
        }

        /// A registry change: the restriction epoch moves on.
        pub(crate) fn bump_epoch(&self) {
            self.epoch.fetch_add(1, Ordering::SeqCst);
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

        /// The stage environment of each judgement so far.
        pub(crate) fn envs(&self) -> Vec<StageEnv> {
            self.envs.lock().unwrap().clone()
        }
    }

    impl LaunchJudge for RuleJudge {
        fn judge(&self, base: &JudgeBase<'_>, inputs: &LaunchInputs, tenant: &Tenant) -> Judgement {
            self.seen.lock().unwrap().push(inputs.clone());
            self.envs.lock().unwrap().push(base.env.clone());
            let restricted = self.restricted.lock().unwrap().clone();
            let is_restricted =
                |text: &str| restricted.iter().any(|prefix| text.starts_with(prefix));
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
                            // A path, as the resolver reads one: an
                            // absolute one, or a relative one that exists
                            // under the launch's folder or a node's `cwd`,
                            // by its canonical path and bytes.
                            let found = if text.starts_with('/') {
                                Some(std::path::PathBuf::from(text))
                            } else {
                                std::iter::once(&base.launch.cwd)
                                    .chain(&base.launch.node_cwds)
                                    .map(|dir| dir.join(text))
                                    .find(|path| path.exists())
                            };
                            let found = found.map(|path| path.canonicalize().unwrap_or(path));
                            let canonical = found
                                .as_deref()
                                .is_some_and(|path| is_restricted(&path.to_string_lossy()));
                            if is_restricted(text) || canonical {
                                reasons.push(at(ReasonCode::RestrictedRecord));
                            }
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
            if let Some(prefix) = self.committing.lock().unwrap().take() {
                self.restrict(prefix);
                self.bump_epoch();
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
            Ok(self.judged_env.lock().unwrap().clone())
        }

        fn restriction_epoch(&self) -> Option<RestrictionEpoch> {
            Some(RestrictionEpoch {
                registry: StoreEpoch::At {
                    epoch: self.epoch.load(Ordering::SeqCst),
                    generation: None,
                },
                models: StoreEpoch::Absent,
            })
        }
    }

    /// An Open job `id` under `root`, judged by `judge` with no inputs and
    /// recorded: a run whose dispatches may leave the box, for tests that
    /// do not judge.
    pub(crate) fn open_run(judge: Arc<RuleJudge>, root: &Path, id: &str) -> Arc<RunCustody> {
        let judged = JudgedLaunch::judge_by(
            judge,
            id,
            &root.join(id),
            &Tenant::default(),
            LaunchInputs::default(),
            None,
            &[],
        );
        judged
            .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
            .unwrap();
        judged.run_custody()
    }
}

#[cfg(test)]
mod tests;
