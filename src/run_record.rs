// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Writes the run ledger's `RunStarted` and `RunEnded` for every launch that is
//! a run (D10). Written by package EX-runrec.
//!
//! # Which launches are runs
//!
//! - `recipe run` (on any launcher), `plan run` and `hpo run` are. They set
//!   [`RunFacts::intent`] (`--intent`, `probe` by default), which is what marks
//!   a launch as a run here.
//! - A launch whose run facts have the role `Train` is, whatever else it says.
//! - An eval or champion-eval job, a preflight's smoke run, a bare `blut run`
//!   and a `recipe declare --run` are not. An eval job would otherwise read as a
//!   seed replicate of the run it scores.
//! - A `plan resume` is when the launch it continues was: the ledger holds a
//!   `RunStarted` whose `run_uid` is the job id.
//!
//! # Identity (D12)
//!
//! A run's `run_uid` is its job id, and `<job>~a<n>` for the `n`th attempt of
//! `plan resume`, whose `RunStarted` names the job as `parent_run_uid`. The
//! attempt in progress is kept in `<job>/run_attempt` ([`ATTEMPT_FILE`]), absent
//! until the first resume, so whoever ends the run (the launcher, `blut
//! cancel`, `queue recover`) names the same `run_uid`. A trial's every attempt
//! is a new job; its number is in `trial.json` only.
//!
//! # Exactly one end
//!
//! [`finish_run`] does a job's terminal state write itself. It appends
//! `RunEnded` under the ledger's lock only when the run has a `RunStarted` and no
//! `RunEnded` yet, so the launcher and a racing `blut cancel` end it once.
//! `RunEnded` is appended before the state is written: whoever sees a terminal
//! state finds the end already recorded.

use std::collections::BTreeMap;
use std::path::Path;

use blut_types::experiment::{TrialMarker, TrialRole};
use serde_json::Value;

use crate::error::{Result, TrainError};
use crate::framework::{PlanError, StageError};
use crate::jobs::JobState;
use crate::registry_args::ResolvedHandles;
use crate::run_facts::{RunFacts, run_uid_for};
use crate::run_ledger::{DatasetPin, Intent, Outcome, Record, RunIdentity, RunLedger, classify};
use crate::tenant::Tenant;

/// `<job>/run_attempt`: which `plan resume` attempt of the job runs now, from 2.
/// Absent while the first launch is the only one.
pub(crate) const ATTEMPT_FILE: &str = "run_attempt";

/// The argument a plain run's config fingerprint leaves out when its recipe
/// names none.
const DEFAULT_SEED_KEY: &str = "seed";

/// Parse `--intent`: `smoke`, `probe` or `campaign`.
pub(crate) fn parse_intent(text: &str) -> std::result::Result<Intent, String> {
    match text {
        "smoke" => Ok(Intent::Smoke),
        "probe" => Ok(Intent::Probe),
        "campaign" => Ok(Intent::Campaign),
        other => Err(format!(
            "unknown intent '{other}'; expected smoke, probe or campaign"
        )),
    }
}

/// Whether a launch with `facts` is a run the ledger records (D10).
pub(crate) fn records_run(facts: Option<&RunFacts>) -> bool {
    let Some(facts) = facts else {
        return false;
    };
    if facts.preflight {
        return false;
    }
    match facts.role {
        Some(TrialRole::Train) => true,
        Some(_) => false,
        None => facts.intent.is_some(),
    }
}

/// The run facts of a command that records its runs (`recipe run`, `plan
/// run`, `hpo run`): why it ran, and which arguments the config fingerprint
/// leaves out ([`seed_keys`]).
pub(crate) fn surface_facts(
    reg: &crate::framework::Catalog,
    recipe: &str,
    intent: Intent,
) -> RunFacts {
    RunFacts {
        intent: Some(intent),
        seed_keys: seed_keys(reg, recipe),
        ..RunFacts::default()
    }
}

/// The arguments a plain run's config fingerprint leaves out: the recipe's
/// `seed_arg` and `run_arg` ([`Catalog::experiment_hints`]), else `seed`. They
/// are what differs between replicates, so replicates of one config share a
/// fingerprint.
///
/// [`Catalog::experiment_hints`]: crate::framework::Catalog::experiment_hints
pub(crate) fn seed_keys(reg: &crate::framework::Catalog, recipe: &str) -> Vec<String> {
    let keys: Vec<String> = reg
        .experiment_hints(recipe)
        .map(|hints| hints.seed_arg.into_iter().chain(hints.run_arg).collect())
        .unwrap_or_default();
    if keys.is_empty() {
        vec![DEFAULT_SEED_KEY.to_string()]
    } else {
        keys
    }
}

/// What a launch knows when its run starts.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LaunchFacts<'a> {
    /// The recipe, plan or script it runs.
    pub(crate) recipe: &'a str,
    /// The arguments it was compiled with, registry handles resolved.
    pub(crate) args: &'a Value,
    /// The experiment it was launched under (`--experiment`). The run facts'
    /// own experiment wins.
    pub(crate) experiment: Option<&'a str>,
    /// What the launcher knows about the run.
    pub(crate) run_facts: Option<&'a RunFacts>,
    /// What the registry handles in the arguments resolved to.
    pub(crate) handles: Option<&'a ResolvedHandles>,
}

/// Record the start of the run of the job whose custody `receipt` proves
/// recorded (docs/EXPORT_BOUNDARY.md §4.1), when its launch is a run
/// ([`records_run`]). Returns its `run_uid`, or `None` when nothing was
/// written. Starting a run that already started writes nothing more.
///
/// Call it after the job's launch provenance is written: the git SHA, the code
/// identity and the start time come from there.
pub(crate) fn start_run(
    receipt: &crate::custody::CustodyReceipt,
    tenant: &Tenant,
    facts: &LaunchFacts<'_>,
) -> Result<Option<String>> {
    let job_id = receipt.job_id();
    let Some(run_facts) = facts.run_facts.filter(|f| records_run(Some(*f))) else {
        return Ok(None);
    };
    let job_dir = crate::paths::jobs_dir()?.join(job_id);
    let provenance = crate::jobs::read_provenance_at(&job_dir)?;
    let attempt = run_facts.resume_attempt.unwrap_or(1);
    let run_uid = run_uid_for(job_id, attempt);
    let seed_keys = if run_facts.seed_keys.is_empty() {
        vec![DEFAULT_SEED_KEY.to_string()]
    } else {
        run_facts.seed_keys.clone()
    };
    let fingerprint = run_facts.config_fingerprint.clone().unwrap_or_else(|| {
        crate::exp::fingerprint::arm_fingerprint(facts.recipe, facts.args, &seed_keys)
    });
    let identity = RunIdentity {
        blut_job_id: job_id.to_string(),
        git_sha: provenance.as_ref().and_then(|p| p.git_sha.clone()),
        config_fingerprint: Some(fingerprint),
        ..RunIdentity::default()
    };
    let started = provenance
        .as_ref()
        .map(|p| p.started_unix)
        .unwrap_or_else(now_unix);
    let mut record = Record::run_started(
        run_uid.clone(),
        facts.recipe,
        run_facts.intent.unwrap_or(Intent::Probe),
        started,
        tenant.to_string(),
        identity,
    );
    if let Record::RunStarted {
        experiment,
        seed,
        arm,
        trial,
        parent_run_uid,
        attempt: resume_attempt,
        datasets,
        code_identity,
        host,
        track,
        ..
    } = &mut record
    {
        *experiment = run_facts
            .experiment
            .clone()
            .or_else(|| facts.experiment.map(str::to_string));
        *seed = run_facts
            .seed
            .and_then(|s| i64::try_from(s).ok())
            .or_else(|| seed_in_args(facts.args, &seed_keys));
        arm.clone_from(&run_facts.arm);
        trial.clone_from(&run_facts.trial_id);
        if attempt > 1 {
            *parent_run_uid = Some(job_id.to_string());
            *resume_attempt = Some(attempt);
        }
        *datasets = facts.handles.map(dataset_pins).unwrap_or_default();
        *code_identity = provenance
            .as_ref()
            .and_then(|p| p.code_identity.as_ref())
            .map(|identity| hex(&identity.digest()));
        *host = Some(crate::host_identity::hostname());
        track.clone_from(&run_facts.track);
    }
    append_once(
        &record,
        |r| matches!(r, Record::RunStarted { run_uid: uid, .. } if *uid == run_uid),
    )?;
    Ok(Some(run_uid))
}

/// The variables the processes of the next `plan resume` of job `job_id`
/// (in `job_dir`) get, as [`resume_run`] will return them, without counting
/// the attempt or touching the ledger: what its custody is judged with
/// before it holds its admission and lock (docs/EXPORT_BOUNDARY.md §3.2).
pub(crate) fn resume_env(job_id: &str, job_dir: &Path) -> Result<Vec<(String, String)>> {
    let (attempt, facts) = resume_facts(job_dir)?;
    Ok(facts.env(job_id, job_dir, attempt))
}

/// The other jobs of the trial job `job_id` (in `job_dir`) belongs to, by
/// its `trial.json`, that the experiment ledger records as started: each was
/// handed the scratch its resume is handed again (`BLUT_TRIAL_DIR`), so the
/// resume is judged with them (G11). None for a job of no trial.
pub(crate) fn resume_trial_jobs(job_id: &str, job_dir: &Path) -> Result<Vec<String>> {
    let Some(marker) = crate::exp::marker::read_trial_marker(job_dir)? else {
        return Ok(Vec::new());
    };
    let read = crate::exp::ledger::ExpLedger::at(crate::paths::exp_ledger_path()?).read()?;
    Ok(crate::run_facts::trial_jobs(
        &read,
        &marker.exp,
        &marker.trial_id,
        job_id,
    ))
}

/// The next resume's attempt number and run facts: the trial's, from its
/// `trial.json`, with that attempt.
fn resume_facts(job_dir: &Path) -> Result<(u32, RunFacts)> {
    let attempt = current_attempt(job_dir).saturating_add(1);
    let marker = crate::exp::marker::read_trial_marker(job_dir)?;
    let mut facts = marker.as_ref().map(facts_of_marker).unwrap_or_default();
    facts.resume_attempt = Some(attempt);
    Ok((attempt, facts))
}

/// A `plan resume` of job `job_id` (in `job_dir`) is about to run: count the
/// attempt, and start its run when the launch it continues was one. Returns the
/// variables its processes get (`BLUT_RUN_UID=<job>~a<n>`, `BLUT_JOB_ID=<job>`,
/// and the trial's from its `trial.json`), for [`ExecCtx::with_run_env`].
///
/// The attempt before it ends here if nothing ended it (its driver died with
/// the machine): in the job's terminal state, else `failed`.
///
/// Call it once the resume holds its admission and lock: a resume refused
/// before that is no attempt.
///
/// [`ExecCtx::with_run_env`]: crate::framework::ExecCtx::with_run_env
pub(crate) fn resume_run(job_id: &str, job_dir: &Path) -> Result<Vec<(String, String)>> {
    let previous = crate::jobs::read_state(job_id)
        .ok()
        .filter(|state| {
            matches!(
                state,
                JobState::Done | JobState::Failed | JobState::Cancelled
            )
        })
        .unwrap_or(JobState::Failed);
    end_run(job_id, previous, &OutcomeSrc::State)?;
    let (attempt, facts) = resume_facts(job_dir)?;
    let path = job_dir.join(ATTEMPT_FILE);
    crate::framework::cache::write_atomic(&path, attempt.to_string().as_bytes())
        .map_err(|source| TrainError::Io { path, source })?;

    let read = ledger()?.read()?;
    let original = read
        .records
        .into_iter()
        .find(|record| matches!(record, Record::RunStarted { run_uid, .. } if run_uid == job_id));
    if let Some(mut record) = original {
        let run_uid = run_uid_for(job_id, attempt);
        if let Record::RunStarted {
            run_uid: uid,
            started_unix,
            parent_run_uid,
            attempt: resume_attempt,
            code_identity,
            host,
            ..
        } = &mut record
        {
            uid.clone_from(&run_uid);
            *started_unix = now_unix();
            *parent_run_uid = Some(job_id.to_string());
            *resume_attempt = Some(attempt);
            *code_identity = Some(hex(crate::framework::code_identity::current_digest()));
            *host = Some(crate::host_identity::hostname());
        }
        append_once(
            &record,
            |r| matches!(r, Record::RunStarted { run_uid: uid, .. } if *uid == run_uid),
        )?;
    }
    Ok(facts.env(job_id, job_dir, attempt))
}

/// What a terminal state's outcome is read from.
#[derive(Debug, Clone, Copy)]
pub(crate) enum OutcomeSrc<'a> {
    /// The state alone: done is `completed`, cancelled `killed`, failed
    /// `failed`.
    State,
    /// The error the plan ended with, for a failed run: an out-of-memory
    /// failure is `oom`, a divergence kill `diverged`.
    Plan(&'a PlanError),
}

/// End job `job_id` in `state`: record the end of its run, when it has one
/// that has not ended, then write the state. Only the state write's error is
/// returned; a ledger that cannot be written is reported on stderr, so a
/// finished run is never turned into a failed one by its record.
pub(crate) fn finish_run(job_id: &str, state: JobState, src: &OutcomeSrc<'_>) -> Result<()> {
    debug_assert!(
        matches!(
            state,
            JobState::Done | JobState::Failed | JobState::Cancelled
        ),
        "finish_run with the live state {state:?}"
    );
    if let Err(e) = end_run(job_id, state, src) {
        eprintln!("warning: could not record the end of job {job_id} in the run ledger: {e}");
    }
    crate::jobs::write_state(job_id, state)
}

/// Append the `RunEnded` of job `job_id`'s current run, unless it has none or
/// it already ended.
fn end_run(job_id: &str, state: JobState, src: &OutcomeSrc<'_>) -> Result<()> {
    let job_dir = crate::paths::jobs_dir()?.join(job_id);
    let run_uid = run_uid_for(job_id, current_attempt(&job_dir));
    let read = ledger()?.read()?;
    let mut started = None;
    for record in &read.records {
        match record {
            Record::RunStarted {
                run_uid: uid,
                intent,
                started_unix,
                identity,
                ..
            } if *uid == run_uid => started = Some((*intent, *started_unix, identity.clone())),
            Record::RunEnded { run_uid: uid, .. } if *uid == run_uid => return Ok(()),
            _ => {}
        }
    }
    let Some((intent, started_unix, identity)) = started else {
        return Ok(());
    };
    let ended_unix = now_unix();
    let duration_secs = u64::try_from(ended_unix.saturating_sub(started_unix)).unwrap_or(0);
    let record = Record::RunEnded {
        schema: crate::run_ledger::SCHEMA.to_string(),
        run_uid: run_uid.clone(),
        ended_unix,
        duration_secs,
        outcome: outcome_of(state, src),
        tier: classify(intent, duration_secs, None).tier,
        identity,
        metrics: final_metrics(job_id, &job_dir),
    };
    append_once(
        &record,
        |r| matches!(r, Record::RunEnded { run_uid: uid, .. } if *uid == run_uid),
    )
}

/// The outcome of a run that ended in `state`.
fn outcome_of(state: JobState, src: &OutcomeSrc<'_>) -> Outcome {
    match (state, src) {
        (JobState::Done, _) => Outcome::Completed,
        (JobState::Cancelled, _) => Outcome::Killed,
        (_, OutcomeSrc::Plan(error)) => outcome_of_plan_error(error),
        (_, OutcomeSrc::State) => Outcome::Failed,
    }
}

fn outcome_of_plan_error(error: &PlanError) -> Outcome {
    match error {
        PlanError::StageFailed { source, .. } => outcome_of_stage_error(source),
        PlanError::Cancelled => Outcome::Killed,
        _ => Outcome::Failed,
    }
}

fn outcome_of_stage_error(error: &StageError) -> Outcome {
    match error {
        StageError::OutOfMemory { .. } => Outcome::Oom,
        StageError::Diverged { .. } => Outcome::Diverged,
        StageError::Cancelled => Outcome::Killed,
        StageError::Preempted { .. } => Outcome::Preempted,
        other => match crate::framework::extract_failure_summary(other) {
            Some(summary) if is_oom_code(&summary.code) => Outcome::Oom,
            _ => Outcome::Failed,
        },
    }
}

/// A cookbook's failure code for running out of memory: `OOM`, or one with
/// `OOM` as a word of it (`E_OOM`, `OOM_KILLED`).
fn is_oom_code(code: &str) -> bool {
    code.split(['_', '-', '.', ':'])
        .any(|word| word.eq_ignore_ascii_case("oom"))
}

/// The run's headline metrics: the trainer's summary values, else the final
/// value of each metric its nodes reported (`step = -1` in lineage, the
/// largest across nodes, as `blut compare` shows it; for an HPO search, across
/// the best trial's nodes). Non-finite values are left out (D5).
fn final_metrics(job_id: &str, job_dir: &Path) -> BTreeMap<String, f64> {
    headline(crate::framework::track::summary_values(job_dir), || {
        lineage_finals(job_id, job_dir)
    })
}

/// `summary`, else `fallback()`, without non-finite values: JSON has no
/// number for them, and a reader that meets anything else counts the line as
/// malformed (D5).
fn headline(
    summary: BTreeMap<String, f64>,
    fallback: impl FnOnce() -> BTreeMap<String, f64>,
) -> BTreeMap<String, f64> {
    let mut metrics = if summary.is_empty() {
        fallback()
    } else {
        summary
    };
    metrics.retain(|_, value| value.is_finite());
    metrics
}

fn lineage_finals(job_id: &str, job_dir: &Path) -> BTreeMap<String, f64> {
    let rows = match crate::framework::lineage::fold_metrics_at(job_dir) {
        Ok(rows) => rows,
        Err(e) => {
            tracing::warn!("final metrics of {job_id}: {e}");
            return BTreeMap::new();
        }
    };
    let headline = crate::hpo::results::job_headline_trial(job_id).map(|(_, nodes)| nodes);
    let mut out: BTreeMap<String, f64> = BTreeMap::new();
    for row in rows.into_iter().filter(|row| row.step == -1) {
        if let Some(nodes) = &headline
            && !u32::try_from(row.node_idx).is_ok_and(|idx| nodes.contains(&idx))
        {
            continue;
        }
        out.entry(row.metric)
            .and_modify(|value| *value = value.max(row.value))
            .or_insert(row.value);
    }
    out
}

/// The attempt of the job in `job_dir` in progress: the number in
/// [`ATTEMPT_FILE`], else 1.
fn current_attempt(job_dir: &Path) -> u32 {
    std::fs::read_to_string(job_dir.join(ATTEMPT_FILE))
        .ok()
        .and_then(|text| text.trim().parse::<u32>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(1)
}

/// The run facts a resume gives a trial's job back, from its `trial.json`.
fn facts_of_marker(marker: &TrialMarker) -> RunFacts {
    RunFacts {
        experiment: Some(marker.exp.clone()),
        arm: Some(marker.arm.clone()),
        trial_id: Some(marker.trial_id.clone()),
        seed: Some(marker.seed),
        seed_index: Some(marker.seed_index),
        role: Some(marker.role),
        purpose: Some(marker.purpose),
        trial_attempt: Some(marker.trial_attempt),
        config_fingerprint: Some(marker.config_fingerprint.clone()).filter(|fp| !fp.is_empty()),
        champion: marker.champion.clone(),
        model_node: marker.model_node,
        ..RunFacts::default()
    }
}

/// The seed of a plain run: the first of `keys` (dotted paths) whose value in
/// `args` is a whole number no larger than `i64::MAX`.
fn seed_in_args(args: &Value, keys: &[String]) -> Option<i64> {
    keys.iter().find_map(|key| {
        let mut value = args;
        for part in key.split('.') {
            value = value.get(part)?;
        }
        value.as_u64().and_then(|seed| i64::try_from(seed).ok())
    })
}

fn dataset_pins(handles: &ResolvedHandles) -> Vec<DatasetPin> {
    handles
        .datasets
        .iter()
        .map(|d| {
            DatasetPin::new(
                format!("dataset://{}@{}", d.name, d.version),
                &d.name,
                &d.version,
                &d.manifest_sha256,
            )
        })
        .collect()
}

/// The run ledger at its usual place.
fn ledger() -> Result<RunLedger> {
    Ok(RunLedger::at(RunLedger::default_path()?))
}

/// Append `record` unless a line already in the ledger matches `exists`,
/// deciding under the ledger's lock.
fn append_once(record: &Record, exists: impl Fn(&Record) -> bool) -> Result<()> {
    let mut present = false;
    let appended = ledger()?.append_checked(record, |read| {
        if read.records.iter().any(&exists) {
            present = true;
            return Err(TrainError::other("already recorded"));
        }
        Ok(())
    });
    match appended {
        Err(_) if present => Ok(()),
        other => other,
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn now_unix() -> i64 {
    jiff::Timestamp::now().as_second()
}

/// A sandbox for the crate's tests of run records: the environment lock, and
/// every state directory a launch writes in a temp dir.
#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};

    use serde_json::Value;

    /// Holds [`crate::TEST_ENV_LOCK`] and points the state directories into a
    /// temp dir for its life, restoring the environment on drop.
    pub(crate) struct Sandbox {
        dir: tempfile::TempDir,
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Sandbox {
        pub(crate) fn new() -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let mut sandbox = Self {
                dir,
                saved: Vec::new(),
                _lock: lock,
            };
            let root = sandbox.root().to_path_buf();
            for (name, rel) in [
                ("HOME", "home"),
                ("BLUT_ADMISSION_DIR", "admission"),
                ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
                ("LAMU_TRAIN_JOBS_DIR", "jobs"),
                ("LAMU_TRAIN_DATA_DIR", "data"),
                ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
                ("BLUT_REGISTRY_DB", "registry.db"),
                ("BLUT_EXP_STATE_DIR", "exp-state"),
                ("BLUT_EXP_DIR", "exp"),
                ("BLUT_CODE_DIR", "code"),
                ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
                ("XDG_DATA_HOME", "xdg-data"),
                ("XDG_CACHE_HOME", "xdg-cache"),
                ("XDG_CONFIG_HOME", "xdg-config"),
                ("XDG_STATE_HOME", "xdg-state"),
            ] {
                sandbox.set(name, Some(root.join(rel).into()));
            }
            std::fs::create_dir_all(root.join("jobs")).unwrap();
            std::fs::create_dir_all(root.join("work")).unwrap();
            sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
            sandbox.set("BLUT_SYSTEMCTL", Some("no-systemctl".into()));
            sandbox.set("BLUT_REMOTE_CACHE", None);
            sandbox
        }

        fn set(&mut self, key: &'static str, value: Option<std::ffi::OsString>) {
            self.saved.push((key, std::env::var_os(key)));
            // SAFETY: TEST_ENV_LOCK serializes env mutation in this crate.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }

        pub(crate) fn root(&self) -> &Path {
            self.dir.path()
        }

        /// A scratch directory for the commands of a test's plans.
        #[cfg(unix)]
        pub(crate) fn work(&self) -> PathBuf {
            self.root().join("work")
        }

        /// A running job `id` with its launch provenance, as a launch leaves
        /// it before its run starts.
        pub(crate) fn job(&self, id: &str) -> PathBuf {
            let dir = crate::paths::job_dir(id).unwrap();
            crate::jobs::write_provenance(id, None).unwrap();
            crate::jobs::write_state(id, crate::jobs::JobState::Running).unwrap();
            dir
        }

        /// Record an Open custody for job `id` (as a launch does first) and
        /// hand back its receipt: what [`crate::run_record::start_run`]
        /// takes. Once per job: a custody record is created once.
        pub(crate) fn custody(&self, id: &str) -> crate::custody::CustodyReceipt {
            crate::custody::gate::JudgedLaunch::judge_by(
                crate::custody::gate::testing::RuleJudge::new(),
                id,
                &crate::paths::jobs_dir().unwrap().join(id),
                &crate::tenant::Tenant::default(),
                crate::custody::LaunchInputs::default(),
                None,
                &[],
            )
            .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
            .unwrap()
        }

        /// Every ledger line, as JSON.
        pub(crate) fn ledger(&self) -> Vec<Value> {
            std::fs::read_to_string(self.root().join("data").join("run-ledger.jsonl"))
                .unwrap_or_default()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }

        /// The ledger's lines of `kind` (`run_started`, `run_ended`) for
        /// `run_uid`.
        pub(crate) fn records(&self, kind: &str, run_uid: &str) -> Vec<Value> {
            self.ledger()
                .into_iter()
                .filter(|r| r["kind"] == kind && r["run_uid"] == run_uid)
                .collect()
        }

        /// `blut exp ledger verify` over the sandbox's ledger.
        pub(crate) async fn verify(&self) {
            let argv = ["blut", "exp", "ledger", "verify"]
                .map(String::from)
                .to_vec();
            crate::cli::run_from(crate::framework::Catalog::new(), argv)
                .await
                .expect("ledger verify");
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
                // SAFETY: the lock is still held.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    // The env lock is a std Mutex held across awaits, as in the crate's other
    // env-pinning tests; no other task contends for it.
    #![allow(clippy::await_holding_lock)]

    use super::test_support::Sandbox;
    use super::*;
    use blut_types::experiment::TrialPurpose;
    use serde_json::json;

    fn plan_facts() -> RunFacts {
        RunFacts {
            intent: Some(Intent::Probe),
            ..RunFacts::default()
        }
    }

    /// Start job `job`'s run, recording its custody the first time, as a
    /// launch does.
    fn start(sandbox: &Sandbox, job: &str, facts: &RunFacts) -> Option<String> {
        let launch = LaunchFacts {
            recipe: "r",
            args: &json!({"seed": 4, "lr": 1}),
            experiment: None,
            run_facts: Some(facts),
            handles: None,
        };
        thread_local! {
            static RECEIPTS: std::cell::RefCell<
                std::collections::HashMap<std::path::PathBuf, crate::custody::CustodyReceipt>,
            > = Default::default();
        }
        RECEIPTS.with(|receipts| {
            let mut receipts = receipts.borrow_mut();
            let receipt = receipts
                .entry(sandbox.root().join(job))
                .or_insert_with(|| sandbox.custody(job));
            start_run(receipt, &Tenant::default(), &launch).unwrap()
        })
    }

    #[test]
    fn outcomes_follow_the_state_and_the_error() {
        let stage = |source: StageError| PlanError::StageFailed {
            idx: 0,
            stage: "s".into(),
            source,
        };
        let oom = stage(StageError::OutOfMemory {
            detail: "cuda".into(),
        });
        let diverged = stage(StageError::Diverged {
            detail: "loss=nan".into(),
        });
        let coded = stage(StageError::Backend(anyhow::Error::new(
            crate::framework::error_domain::StageFailure::new("E_OOM", "lamquant"),
        )));
        let other = stage(StageError::BadInput("x".into()));
        let failed = |error: &PlanError| outcome_of(JobState::Failed, &OutcomeSrc::Plan(error));
        assert_eq!(failed(&oom), Outcome::Oom);
        assert_eq!(failed(&diverged), Outcome::Diverged);
        assert_eq!(failed(&coded), Outcome::Oom, "an OOM FailureSummary");
        assert_eq!(failed(&other), Outcome::Failed);
        let handed_off = stage(StageError::Preempted {
            detail: "exited 75".into(),
        });
        assert_eq!(failed(&handed_off), Outcome::Preempted);
        assert_eq!(failed(&PlanError::Cancelled), Outcome::Killed);
        let state = |s: JobState| outcome_of(s, &OutcomeSrc::State);
        assert_eq!(state(JobState::Done), Outcome::Completed);
        assert_eq!(state(JobState::Cancelled), Outcome::Killed);
        assert_eq!(state(JobState::Failed), Outcome::Failed);
        assert_eq!(
            outcome_of(JobState::Cancelled, &OutcomeSrc::Plan(&oom)),
            Outcome::Killed
        );
        for code in ["OOM", "E_OOM", "oom_killed", "cuda.oom"] {
            assert!(is_oom_code(code), "{code}");
        }
        for code in ["ZOOM", "E_BOOM", "E_ROOM_FULL", ""] {
            assert!(!is_oom_code(code), "{code}");
        }
    }

    #[test]
    fn only_runs_are_recorded() {
        let role = |role: TrialRole| RunFacts {
            role: Some(role),
            ..RunFacts::default()
        };
        assert!(!records_run(None));
        assert!(!records_run(Some(&RunFacts::default())), "a bare blut run");
        assert!(records_run(Some(&plan_facts())));
        assert!(records_run(Some(&role(TrialRole::Train))));
        assert!(!records_run(Some(&role(TrialRole::Eval))));
        assert!(!records_run(Some(&role(TrialRole::ChampionEval))));
        let preflight = RunFacts {
            preflight: true,
            ..role(TrialRole::Train)
        };
        assert!(!records_run(Some(&preflight)));
        assert_eq!(parse_intent("campaign"), Ok(Intent::Campaign));
        assert!(parse_intent("real").is_err());
    }

    /// The trainer's summary may hold NaN; the record never does, and its line
    /// still reads as blut 0.3 declared `RunEnded`.
    #[test]
    fn a_nan_summary_value_is_left_out() {
        let summary = BTreeMap::from([
            ("acc".to_string(), 0.5),
            ("loss".to_string(), f64::NAN),
            ("grad".to_string(), f64::INFINITY),
        ]);
        let metrics = headline(summary, || unreachable!("the summary is used"));
        assert_eq!(metrics, BTreeMap::from([("acc".to_string(), 0.5)]));
        let fallback = headline(BTreeMap::new(), || {
            BTreeMap::from([("x".to_string(), f64::NEG_INFINITY), ("y".to_string(), 1.0)])
        });
        assert_eq!(fallback, BTreeMap::from([("y".to_string(), 1.0)]));

        #[allow(dead_code)]
        #[derive(serde::Deserialize)]
        #[serde(tag = "kind", rename_all = "snake_case")]
        enum Mirror03 {
            RunEnded {
                schema: String,
                run_uid: String,
                ended_unix: i64,
                duration_secs: u64,
                outcome: String,
                tier: String,
                identity: serde_json::Value,
                #[serde(default)]
                metrics: BTreeMap<String, f64>,
            },
        }
        let record = Record::RunEnded {
            schema: crate::run_ledger::SCHEMA.into(),
            run_uid: "j".into(),
            ended_unix: 2,
            duration_secs: 1,
            outcome: Outcome::Completed,
            tier: crate::run_ledger::Tier::Scratch,
            identity: RunIdentity::default(),
            metrics,
        };
        let line = serde_json::to_string(&record).unwrap();
        let Mirror03::RunEnded { metrics, .. } = serde_json::from_str(&line).unwrap();
        assert_eq!(metrics.len(), 1, "{line}");
    }

    #[tokio::test]
    async fn a_racing_cancel_ends_the_run_once() {
        let sandbox = Sandbox::new();
        sandbox.job("j1");
        assert_eq!(start(&sandbox, "j1", &plan_facts()), Some("j1".to_string()));
        assert_eq!(start(&sandbox, "j1", &plan_facts()), Some("j1".to_string()));
        assert_eq!(sandbox.records("run_started", "j1").len(), 1, "idempotent");

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
        let enders: Vec<_> = [JobState::Cancelled, JobState::Done]
            .into_iter()
            .map(|state| {
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    finish_run("j1", state, &OutcomeSrc::State).unwrap();
                })
            })
            .collect();
        for ender in enders {
            ender.join().unwrap();
        }
        assert_eq!(sandbox.records("run_ended", "j1").len(), 1);

        // `blut cancel` of a job whose driver is gone ends its run killed,
        // and the launcher that ends it after that adds nothing.
        sandbox.job("j2");
        start(&sandbox, "j2", &plan_facts());
        crate::jobs::cancel_job("j2", std::time::Duration::ZERO)
            .await
            .unwrap();
        finish_run("j2", JobState::Done, &OutcomeSrc::State).unwrap();
        let ended = sandbox.records("run_ended", "j2");
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0]["outcome"], "killed");
        sandbox.verify().await;
    }

    #[tokio::test]
    async fn recovery_fails_the_run_and_a_resume_closes_a_dangling_attempt() {
        let sandbox = Sandbox::new();
        let dir = sandbox.job("j3");
        start(&sandbox, "j3", &plan_facts());
        crate::broker::recover::fail_job("j3", &dir, "interrupted by reboot").unwrap();
        let ended = sandbox.records("run_ended", "j3");
        assert_eq!(ended.len(), 1);
        assert_eq!(ended[0]["outcome"], "failed");
        assert_eq!(crate::jobs::read_state("j3").unwrap(), JobState::Failed);

        // A run whose driver died with the machine has no end; the resume
        // ends it failed, then starts attempt 2.
        let dir = sandbox.job("j4");
        let marker = TrialMarker::new(
            "digits",
            "default",
            "conv",
            3,
            0,
            TrialRole::Train,
            TrialPurpose::Challenger,
        )
        .with_trial_attempt(2u32);
        crate::exp::marker::write_trial_marker(&dir, &marker).unwrap();
        start(&sandbox, "j4", &plan_facts());
        let env: BTreeMap<String, String> = resume_run("j4", &dir).unwrap().into_iter().collect();
        assert_eq!(sandbox.records("run_ended", "j4")[0]["outcome"], "failed");
        let started = sandbox.records("run_started", "j4~a2");
        assert_eq!(started.len(), 1);
        assert_eq!(
            (&started[0]["parent_run_uid"], &started[0]["attempt"]),
            (&json!("j4"), &json!(2))
        );
        assert_eq!(env["BLUT_RUN_UID"], "j4~a2");
        assert_eq!(env["BLUT_JOB_ID"], "j4");
        assert_eq!(env["BLUT_TRIAL"], marker.trial_id);
        finish_run("j4", JobState::Done, &OutcomeSrc::State).unwrap();
        assert_eq!(
            sandbox.records("run_ended", "j4~a2")[0]["outcome"],
            "completed"
        );

        // A job whose first launch was no run gets its variables and no record.
        let dir = sandbox.job("j5");
        let env: BTreeMap<String, String> = resume_run("j5", &dir).unwrap().into_iter().collect();
        assert_eq!(env["BLUT_RUN_UID"], "j5~a2");
        assert!(sandbox.records("run_started", "j5~a2").is_empty());
        sandbox.verify().await;
    }

    /// The trial launches through the seams the trial driver uses
    /// (`launch_trial_plan`, `launch_preflight_plan`), each a one-node plan of
    /// `true`.
    #[cfg(unix)]
    #[tokio::test]
    async fn trial_launches_record_by_role() {
        use crate::cli::launch_options::LaunchOptions;
        let sandbox = Sandbox::new();
        let mut reg = crate::framework::Catalog::new();
        crate::commands::register(&mut reg);
        let plan = || {
            let node = crate::commands::spec::CommandSpec::from_argv(
                "run",
                vec!["true".to_string()],
                sandbox.work(),
            );
            let spec = crate::framework::plan_spec::PlanSpec {
                name: "trial-plan".into(),
                nodes: vec![crate::framework::plan_spec::SpecNode::new(
                    <crate::commands::stage::CommandStage as crate::framework::stage::Stage>::NAME,
                    serde_json::to_value(node).unwrap(),
                )],
                edges: Vec::new(),
                expansions: Vec::new(),
                condition_gates: Vec::new(),
                version: crate::framework::plan_spec::PLAN_SPEC_VERSION,
            };
            crate::registry_db::typecheck(&reg, &spec).unwrap()
        };
        let facts = |role: TrialRole| RunFacts {
            intent: Some(Intent::Campaign),
            experiment: Some("digits".into()),
            arm: Some("conv".into()),
            trial_id: Some("digits.conv.s3".into()),
            seed: Some(3),
            seed_index: Some(0),
            role: Some(role),
            purpose: Some(TrialPurpose::Challenger),
            trial_attempt: Some(2),
            config_fingerprint: Some("fp".into()),
            champion: Some(blut_types::experiment::ChampionRef::new("m0")),
            ..RunFacts::default()
        };
        let launch = |facts: RunFacts| LaunchOptions::default().with_run_facts(facts);
        let marker_of = |job: &str| {
            crate::exp::marker::read_trial_marker(&sandbox.root().join("jobs").join(job)).unwrap()
        };

        // A bare plan writes nothing.
        let bare = crate::cli::launch_trial_plan(
            &reg,
            "trial-plan",
            plan(),
            Tenant::default(),
            None,
            LaunchOptions::default(),
        )
        .await
        .unwrap();
        assert!(sandbox.ledger().is_empty(), "{:?}", sandbox.ledger());
        assert!(marker_of(&bare).is_none());

        // Train: both records, under the job's own id.
        let train = crate::cli::launch_trial_plan(
            &reg,
            "trial-plan",
            plan(),
            Tenant::default(),
            None,
            launch(facts(TrialRole::Train)),
        )
        .await
        .unwrap();
        let started = sandbox.records("run_started", &train);
        assert_eq!(started.len(), 1, "{:?}", sandbox.ledger());
        assert_eq!(sandbox.records("run_ended", &train).len(), 1);
        assert_eq!(started[0]["experiment"], "digits");
        assert_eq!(started[0]["arm"], "conv");
        assert_eq!(started[0]["trial"], "digits.conv.s3");
        assert_eq!(started[0]["seed"], 3);
        assert_eq!(started[0]["intent"], "campaign");
        assert_eq!(started[0]["identity"]["config_fingerprint"], "fp");
        assert!(started[0].get("attempt").is_none(), "{}", started[0]);
        let marker = marker_of(&train).expect("trial.json");
        assert_eq!((marker.role, marker.trial_attempt), (TrialRole::Train, 2));

        // Eval and champion-eval: trial.json with the role, no record.
        for role in [TrialRole::Eval, TrialRole::ChampionEval] {
            let job = crate::cli::launch_trial_plan(
                &reg,
                "trial-plan",
                plan(),
                Tenant::default(),
                None,
                launch(facts(role)),
            )
            .await
            .unwrap();
            assert_eq!(marker_of(&job).expect("trial.json").role, role);
            assert!(sandbox.records("run_started", &job).is_empty());
        }

        // A preflight's smoke run: nothing at all.
        let preflight = crate::cli::launch_preflight_plan(
            &reg,
            "trial-plan",
            plan(),
            Tenant::default(),
            launch(facts(TrialRole::Train)),
        )
        .await
        .unwrap_or_else(|_| panic!("the preflight runs"));
        assert!(sandbox.records("run_started", &preflight).is_empty());
        assert!(marker_of(&preflight).is_none());

        assert_eq!(sandbox.ledger().len(), 2, "{:?}", sandbox.ledger());
        sandbox.verify().await;
    }
}
