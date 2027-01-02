// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Recovery after a reboot (#142, P142-durable; docs/GENERAL_RUNNER.md,
//! "Recovery").
//!
//! A reboot ends every blut process and every unit it started, but a job's
//! directory, its host-queue tickets and its pause records survive. `blut
//! queue recover` looks for jobs whose state still reads `running` and whose
//! driver record ([`crate::jobs::record_driver`]) names an earlier boot, and
//! decides for each:
//!
//! - **requeue**: nothing was running. The job resumes, and each waiting
//!   node's host ticket is adopted with its place in the queue
//!   ([`crate::broker::ledger`]);
//! - **restore-paused**: a node is paused. Its pause record stays, so the
//!   resumed job holds it at the pause gate until `blut resume`;
//! - **relaunch**: a node was running and may run again
//!   ([`StageSemantics::may_rerun`](blut_types::semantics::StageSemantics::may_rerun)).
//!   It starts again, an ML stage from its newest checkpoint;
//! - **fail**: an at-most-once node already started (it was running, or it
//!   finished without a cached result). The job is marked failed with
//!   `interrupted by reboot: node <idx> (<label>) is at-most-once`;
//! - **skip**: the job cannot be resumed from here (no recorded plan or
//!   recipe, a recipe this binary does not know, a missing binary).
//!
//! A job that resumes is relaunched as `<binary> plan resume <job>` in a
//! transient user unit, `systemd-run --user --unit=blut-recover-<job>`,
//! through a `Relauncher`. `<binary>` is the one `launch.json` names: it
//! has the registry the job ran with. There is no resident process: `blut
//! queue install-recovery` writes a user systemd oneshot that runs `blut
//! queue recover` when the user manager starts, and the engine never enables
//! lingering.
//!
//! `blut plan resume` of a PlanSpec job runs the same rerun check
//! (`first_refusal`) in the binary that launched it.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, anyhow, bail};
use serde::Serialize;

use crate::framework::Catalog;
use crate::framework::graph::{NodeObservation, NodeStatus, PlanGraph};
use crate::framework::plan::CompiledPlan;
use crate::jobs::JobState;

/// The user unit `blut queue install-recovery` writes.
pub(crate) const RECOVERY_UNIT: &str = "blut-recover.service";

/// Prefix of the transient unit a recovered job is relaunched in.
pub(crate) const RELAUNCH_UNIT_PREFIX: &str = "blut-recover-";

/// The record recovery leaves in a job directory it acted on.
pub(crate) const RECOVERY_FILE: &str = "recovery.json";

const RECOVERY_SCHEMA: &str = "blut.recovery/v1";

/// The schema tag of `blut queue recover --json`.
pub(crate) const REPORT_SCHEMA: &str = "blut.queue-recover/v1";

/// Variables that place blut's state beyond the ones `blut schedule install`
/// writes into a unit ([`crate::schedule::ENVIRONMENT_ALLOWLIST`]): the host
/// admission state and `broker.toml`.
const STATE_ENVIRONMENT: &[&str] = &["BLUT_ADMISSION_DIR", "BLUT_BROKER_CONFIG", "XDG_STATE_HOME"];

/// Forwarded to a relaunched job only. The user manager's own environment is
/// minimal (the systemd containment backend forwards `PATH` and `HOME` too),
/// and the boot id override must agree between the recovering process and
/// the resumed one.
const RELAUNCH_ENVIRONMENT: &[&str] = &["PATH", "HOME", "BLUT_BOOT_ID"];

/// How long one `systemd-run` call may take.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const SYSTEMD_RUN_WAIT: Duration = Duration::from_secs(30);

// ── The rerun check ─────────────────────────────────────────────────────────

/// How a job's last run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Interruption {
    /// Its state reads `running` and its driver ran in an earlier boot.
    Reboot,
    /// Its state reads `running` and its driver is gone in this boot.
    Crash,
    /// The run ended with a final state (done, failed or cancelled).
    Ended,
}

impl Interruption {
    /// How the job in `job_dir`, whose state reads `state`, stopped. The
    /// caller has made sure no live driver runs it.
    pub(crate) fn of(job_dir: &Path, state: Option<JobState>) -> Self {
        if state != Some(JobState::Running) {
            return Self::Ended;
        }
        let current = crate::host_identity::boot_id();
        let earlier = crate::jobs::read_driver_info_at(job_dir)
            .ok()
            .flatten()
            .is_some_and(|driver| {
                crate::broker::ledger::is_previous_boot(
                    driver.boot_id.as_deref(),
                    current.as_deref(),
                )
            });
        if earlier { Self::Reboot } else { Self::Crash }
    }
}

/// What the rerun check needs to know about one plan node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NodeFacts {
    /// Whether the node's invocation may run again
    /// ([`StageSemantics::may_rerun`](blut_types::semantics::StageSemantics::may_rerun)).
    pub(crate) may_rerun: bool,
    /// Whether a finished run of the node is served from the cache: its
    /// stage caches this invocation and the node does not say `cache =
    /// "never"`.
    pub(crate) cached: bool,
}

/// [`NodeFacts`] of every node of `plan`, by executor index (topological
/// position: the `node_idx` of the status log and of `plan.json`).
pub(crate) fn node_facts(
    plan: &CompiledPlan,
) -> Result<Vec<NodeFacts>, crate::framework::error::PlanError> {
    let order = plan.topo_order()?;
    Ok(order
        .iter()
        .map(|&id| {
            let node = &plan.nodes[id as usize];
            NodeFacts {
                may_rerun: node.stage.semantics_erased(&node.args).may_rerun(),
                cached: node.control.cache != Some(blut_types::admission::CachePolicy::Never)
                    && node.stage.cacheable_erased(&node.args),
            }
        })
        .collect())
}

/// Whether a node in `status` had started running when its job stopped: it
/// was running or frozen. A node waiting for admission had not.
fn was_running(status: Option<NodeStatus>) -> bool {
    matches!(status, Some(NodeStatus::Running | NodeStatus::Paused))
}

/// Whether node `idx` would run a second time if its job resumed, and must
/// not: it is at-most-once, and it was running when the job stopped or it
/// finished without a cached result. A node served from the cache
/// (`skipped`) does not run again.
fn refused(observed: Option<&NodeObservation>, facts: NodeFacts) -> bool {
    let status = observed.and_then(|o| o.status);
    !facts.may_rerun && (was_running(status) || (status == Some(NodeStatus::Done) && !facts.cached))
}

/// A node's label: its stage's label for it, else its stage name.
fn label_of(graph: &PlanGraph, idx: usize) -> String {
    graph
        .nodes
        .iter()
        .find(|n| n.idx == idx)
        .map(|n| n.label.clone().unwrap_or_else(|| n.stage_name.clone()))
        .unwrap_or_else(|| "?".to_string())
}

/// The message a job fails with when its at-most-once node `idx` (`label`)
/// would run again, by how the job stopped.
fn refusal(cause: Interruption, idx: usize, label: &str) -> String {
    match cause {
        Interruption::Reboot => {
            format!("interrupted by reboot: node {idx} ({label}) is at-most-once")
        }
        Interruption::Crash => format!("interrupted: node {idx} ({label}) is at-most-once"),
        Interruption::Ended => {
            format!("node {idx} ({label}) is at-most-once and already ran; start a new run")
        }
    }
}

/// The first node of a job that may not run again, as the message the job
/// fails with; `None` when every node may. `observed` and `facts` are by
/// executor index.
pub(crate) fn first_refusal(
    graph: &PlanGraph,
    observed: &[NodeObservation],
    facts: &[NodeFacts],
    cause: Interruption,
) -> Option<String> {
    facts
        .iter()
        .enumerate()
        .find(|(idx, facts)| refused(observed.get(*idx), **facts))
        .map(|(idx, _)| refusal(cause, idx, &label_of(graph, idx)))
}

/// Mark the job `job_id` (in `job_dir`) failed with `message`, and record
/// why in its `recovery.json`. Its run, when it has one that has not ended,
/// ends `failed`.
pub(crate) fn fail_job(job_id: &str, job_dir: &Path, message: &str) -> anyhow::Result<()> {
    write_record(job_dir, "fail", Some(message));
    crate::run_record::finish_run(
        job_id,
        JobState::Failed,
        &crate::run_record::OutcomeSrc::State,
    )
    .with_context(|| format!("write Failed state for {job_id}"))
}

/// Write `recovery.json` into `job_dir`. Best effort: a failure is logged.
fn write_record(job_dir: &Path, decision: &str, message: Option<&str>) {
    let record = serde_json::json!({
        "schema": RECOVERY_SCHEMA,
        "decision": decision,
        "message": message,
        "boot_id": crate::host_identity::boot_id(),
        "at_unix_ms": now_unix_ms(),
    });
    let path = job_dir.join(RECOVERY_FILE);
    let tmp = job_dir.join(format!(".{RECOVERY_FILE}.tmp"));
    let written = serde_json::to_vec_pretty(&record)
        .map_err(std::io::Error::other)
        .and_then(|body| std::fs::write(&tmp, body))
        .and_then(|()| std::fs::rename(&tmp, &path));
    if let Err(e) = written {
        tracing::warn!("write {}: {e}", path.display());
    }
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

// ── Decisions ───────────────────────────────────────────────────────────────

/// What recovery does with one job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Resume it; its waiting nodes keep their place in the queue.
    Requeue,
    /// Resume it; a paused node stays paused.
    RestorePaused,
    /// Resume it; a node that was running runs again.
    Relaunch,
    /// Mark it failed with this message: an at-most-once node already started.
    Fail(String),
    /// Leave it, for this reason.
    Skip(String),
}

impl Decision {
    /// The decision's name in `blut queue recover` output.
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            Decision::Requeue => "requeue",
            Decision::RestorePaused => "restore-paused",
            Decision::Relaunch => "relaunch",
            Decision::Fail(_) => "fail",
            Decision::Skip(_) => "skip",
        }
    }

    /// The message of a fail or a skip.
    pub(crate) fn message(&self) -> Option<&str> {
        match self {
            Decision::Fail(message) | Decision::Skip(message) => Some(message),
            _ => None,
        }
    }

    /// Whether the job is relaunched.
    pub(crate) fn resumes(&self) -> bool {
        matches!(
            self,
            Decision::Requeue | Decision::RestorePaused | Decision::Relaunch
        )
    }
}

/// What happens to one node when its job is recovered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NodeAction {
    /// It finished: the resumed job serves it from the cache or runs it again.
    Done,
    /// It failed, or did not run because of a failure: it runs again.
    Rerun,
    /// It had not started: it waits for admission again.
    Requeue,
    /// It is paused: it waits at the pause gate until unpaused.
    RestorePaused,
    /// It was running: it runs again.
    Relaunch,
    /// It is at-most-once and already started: the job fails.
    Fail,
}

impl NodeAction {
    fn as_str(self) -> &'static str {
        match self {
            NodeAction::Done => "done",
            NodeAction::Rerun => "rerun",
            NodeAction::Requeue => "requeue",
            NodeAction::RestorePaused => "restore-paused",
            NodeAction::Relaunch => "relaunch",
            NodeAction::Fail => "fail",
        }
    }
}

/// One node of a recovered job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NodeRecovery {
    pub(crate) idx: usize,
    pub(crate) label: String,
    /// Its folded status when the job stopped; `None` when no event named it.
    pub(crate) status: Option<NodeStatus>,
    pub(crate) action: NodeAction,
}

/// What happens to each node of a job, from its folded status, the nodes
/// with a pause record and, when known, the nodes' [`NodeFacts`]. Without
/// facts no node is refused here: the resumed job checks them itself.
fn classify(
    graph: &PlanGraph,
    observed: &[NodeObservation],
    facts: Option<&[NodeFacts]>,
    paused: &BTreeSet<u32>,
) -> Vec<NodeRecovery> {
    let mut nodes: Vec<&crate::framework::graph::PlanGraphNode> = graph.nodes.iter().collect();
    nodes.sort_by_key(|n| n.idx);
    nodes
        .into_iter()
        .map(|node| {
            let idx = node.idx;
            let observation = observed.get(idx);
            let status = observation.and_then(|o| o.status);
            let is_refused = facts
                .and_then(|facts| facts.get(idx))
                .is_some_and(|facts| refused(observation, *facts));
            let is_paused = u32::try_from(idx).is_ok_and(|i| paused.contains(&i));
            let action = if is_refused {
                NodeAction::Fail
            } else if matches!(status, Some(NodeStatus::Done | NodeStatus::Skipped)) {
                NodeAction::Done
            } else if status.is_some_and(NodeStatus::is_terminal) {
                NodeAction::Rerun
            } else if is_paused {
                NodeAction::RestorePaused
            } else if was_running(status) {
                NodeAction::Relaunch
            } else {
                NodeAction::Requeue
            };
            NodeRecovery {
                idx,
                label: node
                    .label
                    .clone()
                    .unwrap_or_else(|| node.stage_name.clone()),
                status,
                action,
            }
        })
        .collect()
}

/// A job's decision from its nodes': a refused node fails it; else a node
/// that runs again relaunches it; else a paused node restores it paused;
/// else it is requeued.
fn decide(nodes: &[NodeRecovery]) -> Decision {
    if let Some(node) = nodes.iter().find(|n| n.action == NodeAction::Fail) {
        return Decision::Fail(refusal(Interruption::Reboot, node.idx, &node.label));
    }
    let any = |action| nodes.iter().any(|n| n.action == action);
    if any(NodeAction::Relaunch) {
        Decision::Relaunch
    } else if any(NodeAction::RestorePaused) {
        Decision::RestorePaused
    } else {
        Decision::Requeue
    }
}

/// How a job recorded what it ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JobKind {
    /// `planspec.json`: a `plan run` or `blut run` job.
    PlanSpec,
    /// `recipe.json`: a registry recipe.
    Recipe,
}

/// One job of an earlier boot, and what recovery does with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct JobRecovery {
    pub(crate) job_id: String,
    pub(crate) job_dir: PathBuf,
    pub(crate) decision: Decision,
    pub(crate) nodes: Vec<NodeRecovery>,
    /// How the job is relaunched, when its decision resumes it.
    pub(crate) relaunch: Option<RelaunchRequest>,
}

/// Every job of an earlier boot, by job id, and what recovery does with it.
/// Such a job's state reads `running` and its driver record names a boot
/// other than this one; a record without a boot (written by an older blut)
/// is not recognised. `reg` compiles the jobs' plans to read their nodes'
/// semantics. `env` is what a relaunched job is given
/// ([`relaunch_environment`]).
pub(crate) fn plan_recovery(
    reg: &Catalog,
    env: &[(String, String)],
) -> anyhow::Result<Vec<JobRecovery>> {
    let Some(current) = crate::host_identity::boot_id() else {
        bail!(
            "this host has no boot id, so a job of an earlier boot cannot be told from a \
             live one (recovery reads /proc/sys/kernel/random/boot_id, Linux only)"
        );
    };
    let jobs_dir = crate::paths::jobs_dir().map_err(|e| anyhow!("jobs dir: {e}"))?;
    let entries = match std::fs::read_dir(&jobs_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e).with_context(|| format!("read {}", jobs_dir.display())),
    };
    let mut ids: Vec<String> = entries
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect();
    ids.sort();
    let mut out = Vec::new();
    for id in ids {
        let job_dir = jobs_dir.join(&id);
        let state = std::fs::read_to_string(job_dir.join("state"))
            .ok()
            .and_then(|body| JobState::parse_label(&body));
        if state != Some(JobState::Running) {
            continue;
        }
        let Some(driver) = crate::jobs::read_driver_info_at(&job_dir).ok().flatten() else {
            continue;
        };
        if !crate::broker::ledger::is_previous_boot(driver.boot_id.as_deref(), Some(&current)) {
            continue;
        }
        out.push(plan_job(reg, &id, &job_dir, env));
    }
    Ok(out)
}

/// The recovery of one job of an earlier boot.
fn plan_job(reg: &Catalog, job_id: &str, job_dir: &Path, env: &[(String, String)]) -> JobRecovery {
    let skip = |why: String| JobRecovery {
        job_id: job_id.to_string(),
        job_dir: job_dir.to_path_buf(),
        decision: Decision::Skip(why),
        nodes: Vec::new(),
        relaunch: None,
    };
    if let Some(recovery) = plan_trial_job(job_id, job_dir) {
        return recovery;
    }
    let kind = if job_dir.join("planspec.json").is_file() {
        JobKind::PlanSpec
    } else if job_dir.join("recipe.json").is_file() {
        JobKind::Recipe
    } else {
        return skip("it recorded no planspec.json or recipe.json to resume from".into());
    };
    if !valid_unit_job_id(job_id) {
        return skip(format!("job id {job_id:?} cannot name a systemd unit"));
    }
    let Some(graph) = PlanGraph::read_from(job_dir) else {
        return skip("it has no readable plan.json".into());
    };
    let lines = crate::jobs::read_status_lines_at(job_dir).unwrap_or_default();
    let observed = crate::framework::graph::fold_job(&graph, &lines);
    let paused: BTreeSet<u32> = crate::pause::paused_nodes(job_id)
        .unwrap_or_default()
        .into_iter()
        .collect();
    let binary = launch_binary(job_dir);
    let facts = compile_recorded(reg, job_dir, kind).and_then(|plan| {
        let facts = node_facts(&plan).map_err(|e| anyhow!("{e}"))?;
        if facts.len() != graph.nodes.len() {
            bail!(
                "plan.json has {} node(s), the recompiled plan {}",
                graph.nodes.len(),
                facts.len()
            );
        }
        Ok(facts)
    });
    let facts = match (facts, kind) {
        (Ok(facts), _) => Some(facts),
        // `plan resume` of a PlanSpec job checks again, in the binary that
        // launched it, which has its stages.
        (Err(_), JobKind::PlanSpec) => None,
        // The resume of a recipe job has no rerun check of its own.
        (Err(why), JobKind::Recipe) => {
            return skip(format!(
                "cannot read its nodes' semantics here ({why:#}); resume it with `{} plan \
                 resume {job_id}`",
                binary.display()
            ));
        }
    };
    let nodes = classify(&graph, &observed, facts.as_deref(), &paused);
    let decision = decide(&nodes);
    if decision.resumes() && !binary.is_file() {
        return skip(format!(
            "the binary that launched it, {}, is gone; resume it with `blut plan resume \
             {job_id}`",
            binary.display()
        ));
    }
    let relaunch = decision
        .resumes()
        .then(|| RelaunchRequest::new(job_id, &binary, env));
    JobRecovery {
        job_id: job_id.to_string(),
        job_dir: job_dir.to_path_buf(),
        decision,
        nodes,
        relaunch,
    }
}

/// The recovery of a job of a trial (its directory holds `trial.json`, EX-driver):
/// its driver starts again, as `<binary> exp trial run <exp> <trial>` in the
/// trial's own unit ([`crate::exp::unit::spawn_driver`]). The driver, not `plan
/// resume`, decides: it stops what is left of the job, records it lost, and
/// starts the next attempt. `None` for any other job.
fn plan_trial_job(job_id: &str, job_dir: &Path) -> Option<JobRecovery> {
    let marker = crate::exp::marker::read_trial_marker(job_dir)
        .ok()
        .flatten()?;
    let nodes = PlanGraph::read_from(job_dir)
        .map(|graph| {
            let lines = crate::jobs::read_status_lines_at(job_dir).unwrap_or_default();
            let observed = crate::framework::graph::fold_job(&graph, &lines);
            classify(&graph, &observed, None, &BTreeSet::new())
        })
        .unwrap_or_default();
    Some(JobRecovery {
        job_id: job_id.to_string(),
        job_dir: job_dir.to_path_buf(),
        decision: Decision::Relaunch,
        nodes,
        relaunch: Some(RelaunchRequest::trial(
            job_id,
            &launch_binary(job_dir),
            &marker.exp,
            &marker.trial_id,
        )),
    })
}

/// Compile the plan a job recorded against `reg`.
fn compile_recorded(reg: &Catalog, job_dir: &Path, kind: JobKind) -> anyhow::Result<CompiledPlan> {
    match kind {
        JobKind::PlanSpec => {
            let path = job_dir.join("planspec.json");
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("read {}", path.display()))?;
            let spec: crate::framework::plan_spec::PlanSpec =
                serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
            crate::registry_db::typecheck(reg, &spec).map_err(|e| anyhow!("{e}"))
        }
        JobKind::Recipe => {
            let path = job_dir.join("recipe.json");
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("read {}", path.display()))?;
            let marker: serde_json::Value =
                serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
            let name = marker
                .get("name")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| anyhow!("{} names no recipe", path.display()))?;
            let recipe = reg
                .find(name)
                .ok_or_else(|| anyhow!("recipe '{name}' is not in this binary's registry"))?;
            let args = marker.get("args").cloned().unwrap_or_default();
            (recipe.compile_fn)(args).map_err(|e| anyhow!("recipe '{name}' compile: {e}"))
        }
    }
}

/// The binary that launched the job (`launch.json`'s `binary`), else this
/// one.
fn launch_binary(job_dir: &Path) -> PathBuf {
    std::fs::read_to_string(job_dir.join(crate::cli::launch_options::LAUNCH_FILE))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|launch| {
            launch
                .get("binary")
                .and_then(serde_json::Value::as_str)
                .map(PathBuf::from)
        })
        .or_else(|| std::env::current_exe().ok())
        .unwrap_or_else(|| PathBuf::from("blut"))
}

/// A job id that can name a unit: `[A-Za-z0-9_.-]`, not starting with `.`
/// or `-`. Every id `jobs::new_job_id` makes can.
fn valid_unit_job_id(job_id: &str) -> bool {
    !job_id.is_empty()
        && !job_id.starts_with(['.', '-'])
        && job_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

// ── Relaunch ────────────────────────────────────────────────────────────────

/// How one job is relaunched: `argv` (`<binary> plan resume <job>`) in a
/// transient user unit named `unit`, given `env`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RelaunchRequest {
    pub(crate) job_id: String,
    pub(crate) unit: String,
    pub(crate) argv: Vec<String>,
    pub(crate) env: Vec<(String, String)>,
    /// `(experiment, trial)` when the job belongs to a trial: its driver is
    /// started instead ([`crate::exp::unit::spawn_driver`]).
    pub(crate) trial: Option<(String, String)>,
}

impl RelaunchRequest {
    fn new(job_id: &str, binary: &Path, env: &[(String, String)]) -> Self {
        Self {
            job_id: job_id.to_string(),
            unit: format!("{RELAUNCH_UNIT_PREFIX}{job_id}"),
            argv: vec![
                binary.display().to_string(),
                "plan".into(),
                "resume".into(),
                job_id.to_string(),
            ],
            env: env.to_vec(),
            trial: None,
        }
    }

    /// The driver of trial `trial` of `exp`, which job `job_id` belongs to:
    /// `<binary> exp trial run <exp> <trial>` in the trial's unit. The driver
    /// unit forwards its own environment, so `env` is empty.
    fn trial(job_id: &str, binary: &Path, exp: &str, trial: &str) -> Self {
        Self {
            job_id: job_id.to_string(),
            unit: crate::exp::unit::driver_unit_name(exp, trial),
            argv: vec![
                binary.display().to_string(),
                "exp".into(),
                "trial".into(),
                "run".into(),
                exp.to_string(),
                trial.to_string(),
            ],
            env: Vec::new(),
            trial: Some((exp.to_string(), trial.to_string())),
        }
    }
}

/// Why a relaunch failed.
#[derive(Debug)]
pub(crate) enum RelaunchError {
    /// This platform has no user systemd.
    #[cfg_attr(target_os = "linux", allow(dead_code))]
    Unsupported,
    /// `systemd-run` failed.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Failed(String),
}

impl std::fmt::Display for RelaunchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RelaunchError::Unsupported => {
                f.write_str("relaunching a job needs user systemd, which this platform lacks")
            }
            RelaunchError::Failed(why) => f.write_str(why),
        }
    }
}

/// Starts a recovered job: [`SystemdRun`] in production, a fake in tests.
pub(crate) trait Relauncher {
    /// Start `request`'s command detached; return once it has started.
    fn relaunch(&self, request: &RelaunchRequest) -> Result<(), RelaunchError>;
}

/// Relaunches through `systemd-run --user` ([`systemd_run_argv`]).
pub(crate) struct SystemdRun;

/// The `systemd-run` arguments that start `request`, its unit given the
/// `properties` (`-p`; the OOM backstop,
/// [`oom_backstop_properties`](crate::containment::systemd::oom_backstop_properties)).
/// Every `$` of the command is doubled: systemd expands `$NAME` in a
/// service's command line.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn systemd_run_argv(request: &RelaunchRequest, properties: &[String]) -> Vec<String> {
    let mut argv = vec![
        "--user".to_string(),
        format!("--unit={}", request.unit),
        "--collect".to_string(),
        format!("--description=blut recover {}", request.job_id),
    ];
    for property in properties {
        argv.push("-p".to_string());
        argv.push(property.clone());
    }
    argv.extend(
        request
            .env
            .iter()
            .map(|(name, value)| format!("--setenv={name}={value}")),
    );
    argv.push("--".to_string());
    argv.extend(request.argv.iter().map(|arg| arg.replace('$', "$$")));
    argv
}

impl Relauncher for SystemdRun {
    #[cfg(target_os = "linux")]
    fn relaunch(&self, request: &RelaunchRequest) -> Result<(), RelaunchError> {
        if let Some((exp, trial)) = &request.trial {
            let attempts = blut_types::experiment::RetrySpec::default().attempts;
            let class = blut_types::admission::QueueClass::Batch;
            return crate::exp::unit::spawn_driver(exp, trial, attempts, class)
                .map(|_| ())
                .map_err(|e| RelaunchError::Failed(format!("{e:#}")));
        }
        let mut cmd = std::process::Command::new("systemd-run");
        let backstop = crate::containment::systemd::oom_backstop_properties(
            crate::containment::systemd::user_manager_oom_score_adjust,
        );
        cmd.args(systemd_run_argv(request, &backstop))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let out = run_bounded(cmd, SYSTEMD_RUN_WAIT)
            .map_err(|e| RelaunchError::Failed(format!("systemd-run: {e}")))?;
        if out.status.success() {
            Ok(())
        } else {
            Err(RelaunchError::Failed(format!(
                "systemd-run --user --unit={} failed ({}): {}",
                request.unit,
                out.status,
                String::from_utf8_lossy(&out.stderr).trim()
            )))
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn relaunch(&self, _request: &RelaunchRequest) -> Result<(), RelaunchError> {
        Err(RelaunchError::Unsupported)
    }
}

/// Run `cmd` to completion, killing it after `limit`.
#[cfg(target_os = "linux")]
fn run_bounded(
    mut cmd: std::process::Command,
    limit: Duration,
) -> std::io::Result<std::process::Output> {
    use std::io::Read;
    fn drain(pipe: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        })
    }
    let mut child = cmd.spawn()?;
    let stdout = drain(child.stdout.take());
    let stderr = drain(child.stderr.take());
    let deadline = std::time::Instant::now() + limit;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!("no answer within {}s", limit.as_secs()),
            ));
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    Ok(std::process::Output {
        status,
        stdout: stdout.join().unwrap_or_default(),
        stderr: stderr.join().unwrap_or_default(),
    })
}

/// The allow-listed state variables set in this process's environment
/// (read through `lookup`), in list order: what `blut queue
/// install-recovery` writes into its unit.
pub(crate) fn state_environment(
    lookup: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> anyhow::Result<Vec<(String, String)>> {
    capture(
        crate::schedule::ENVIRONMENT_ALLOWLIST
            .iter()
            .chain(STATE_ENVIRONMENT),
        lookup,
    )
}

/// [`state_environment`] plus `PATH`, `HOME` and `BLUT_BOOT_ID`: what a
/// relaunched job is given.
pub(crate) fn relaunch_environment(
    lookup: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> anyhow::Result<Vec<(String, String)>> {
    capture(
        crate::schedule::ENVIRONMENT_ALLOWLIST
            .iter()
            .chain(STATE_ENVIRONMENT)
            .chain(RELAUNCH_ENVIRONMENT),
        lookup,
    )
}

/// Each of `names` that `lookup` finds, once, in order. A value that is not
/// UTF-8 or holds a control character is refused, naming the variable.
fn capture<'a>(
    names: impl Iterator<Item = &'a &'static str>,
    lookup: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> anyhow::Result<Vec<(String, String)>> {
    let mut out: Vec<(String, String)> = Vec::new();
    for name in names {
        if out.iter().any(|(seen, _)| seen == name) {
            continue;
        }
        let Some(value) = lookup(name) else {
            continue;
        };
        let value = value
            .into_string()
            .map_err(|_| anyhow!("${name} is not valid UTF-8"))?;
        if value.chars().any(char::is_control) {
            bail!("${name} contains a control character");
        }
        out.push(((*name).to_string(), value));
    }
    Ok(out)
}

// ── Acting on the decisions ─────────────────────────────────────────────────

/// What recovery did with one job it acted on.
#[derive(Debug)]
pub(crate) struct Applied {
    pub(crate) job_id: String,
    /// `Err` when the job could not be failed or relaunched.
    pub(crate) result: Result<(), String>,
}

/// Act on `plans`: fail the jobs whose decision is fail, relaunch the ones
/// that resume through `relauncher`, and leave the skipped ones. Each job
/// failed or relaunched gets a `recovery.json`.
pub(crate) fn apply(plans: &[JobRecovery], relauncher: &dyn Relauncher) -> Vec<Applied> {
    // Presence state from before the reboot is stale: no node it froze is
    // frozen any more (0.4 scheduling track).
    if let Ok(dir) = crate::paths::locate_admission_state_dir() {
        crate::broker::presence_tick::on_recover(&dir);
    }
    let mut out = Vec::new();
    for plan in plans {
        let result = match (&plan.decision, &plan.relaunch) {
            (Decision::Fail(message), _) => {
                fail_job(&plan.job_id, &plan.job_dir, message).map_err(|e| format!("{e:#}"))
            }
            (decision, Some(request)) if decision.resumes() => match relauncher.relaunch(request) {
                Ok(()) => {
                    write_record(&plan.job_dir, decision.as_str(), None);
                    Ok(())
                }
                Err(e) => Err(e.to_string()),
            },
            _ => continue,
        };
        out.push(Applied {
            job_id: plan.job_id.clone(),
            result,
        });
    }
    out
}

// ── Reports ─────────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct NodeView<'a> {
    idx: usize,
    label: &'a str,
    status: &'static str,
    action: &'static str,
}

#[derive(Serialize)]
struct RelaunchView<'a> {
    unit: &'a str,
    argv: &'a [String],
}

#[derive(Serialize)]
struct JobView<'a> {
    job_id: &'a str,
    decision: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    relaunch: Option<RelaunchView<'a>>,
    nodes: Vec<NodeView<'a>>,
}

/// `blut queue recover --json`: schema [`REPORT_SCHEMA`], this boot's id,
/// whether it was a dry run, and per job its decision, message, relaunch
/// unit and command, and each node's status and action.
pub(crate) fn report_json(
    plans: &[JobRecovery],
    boot_id: Option<&str>,
    dry_run: bool,
) -> serde_json::Value {
    let jobs: Vec<JobView<'_>> = plans
        .iter()
        .map(|plan| JobView {
            job_id: &plan.job_id,
            decision: plan.decision.as_str(),
            message: plan.decision.message(),
            relaunch: plan.relaunch.as_ref().map(|r| RelaunchView {
                unit: &r.unit,
                argv: &r.argv,
            }),
            nodes: plan
                .nodes
                .iter()
                .map(|node| NodeView {
                    idx: node.idx,
                    label: &node.label,
                    status: node.status.map_or("pending", NodeStatus::as_str),
                    action: node.action.as_str(),
                })
                .collect(),
        })
        .collect();
    serde_json::json!({
        "schema": REPORT_SCHEMA,
        "boot_id": boot_id,
        "dry_run": dry_run,
        "jobs": jobs,
    })
}

/// `blut queue recover` as text: one line per job, then a count.
pub(crate) fn report_text(plans: &[JobRecovery], dry_run: bool) -> String {
    let mut out = String::new();
    for plan in plans {
        let detail = match (plan.decision.message(), &plan.relaunch) {
            (Some(message), _) => message.to_string(),
            (None, Some(request)) => format!("{} (unit {})", request.argv.join(" "), request.unit),
            (None, None) => String::new(),
        };
        out.push_str(&format!(
            "{}  {:<14}  {detail}\n",
            plan.job_id,
            plan.decision.as_str()
        ));
    }
    let resumed = plans.iter().filter(|p| p.decision.resumes()).count();
    let failed = plans
        .iter()
        .filter(|p| matches!(p.decision, Decision::Fail(_)))
        .count();
    let (resume, fail) = if dry_run {
        ("would resume", "would fail")
    } else {
        ("resume", "fail")
    };
    out.push_str(&format!(
        "{} job(s) of an earlier boot: {resume} {resumed}, {fail} {failed}, skip {}\n",
        plans.len(),
        plans.len() - resumed - failed
    ));
    out
}

// ── The recovery unit ───────────────────────────────────────────────────────

/// One word of a unit file command line: single-quoted, with `\` and `'`
/// escaped and `%` (specifiers) and `$` (expansion) doubled.
fn unit_quote(word: &str) -> String {
    let escaped = word
        .replace('\\', "\\\\")
        .replace('\'', "\\'")
        .replace('%', "%%")
        .replace('$', "$$");
    format!("'{escaped}'")
}

/// The text of [`RECOVERY_UNIT`]: a oneshot that runs `<binary> queue
/// recover` when the user manager starts, with the state variables `env`.
pub(crate) fn recovery_unit_text(
    binary: &Path,
    env: &[(String, String)],
) -> anyhow::Result<String> {
    let binary = binary.to_str().ok_or_else(|| {
        anyhow!("the binary path is not valid UTF-8; it cannot be written to a unit file")
    })?;
    if binary.chars().any(char::is_control) {
        bail!("the binary path contains a control character");
    }
    let mut unit = String::from(
        "[Unit]\n\
         Description=blut: resume queued and paused jobs after a reboot\n\n\
         [Service]\n\
         Type=oneshot\n",
    );
    for (name, value) in env {
        let escaped = value
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('%', "%%");
        unit.push_str(&format!("Environment=\"{name}={escaped}\"\n"));
    }
    unit.push_str(&format!(
        "ExecStart={} queue recover\n\n",
        unit_quote(binary)
    ));
    unit.push_str("[Install]\nWantedBy=default.target\n");
    Ok(unit)
}

/// Where [`RECOVERY_UNIT`] goes: `$XDG_CONFIG_HOME/systemd/user/`, else
/// `~/.config/systemd/user/`.
pub(crate) fn recovery_unit_path() -> anyhow::Result<PathBuf> {
    let base = dirs::config_dir().ok_or_else(|| anyhow!("cannot resolve ~/.config"))?;
    Ok(base.join("systemd").join("user").join(RECOVERY_UNIT))
}

/// Write [`RECOVERY_UNIT`] for `binary` with `env`, atomically, and return
/// its path. Nothing is enabled: that, and lingering, are the user's choice.
pub(crate) fn install_recovery_unit(
    binary: &Path,
    env: &[(String, String)],
) -> anyhow::Result<PathBuf> {
    let text = recovery_unit_text(binary, env)?;
    let path = recovery_unit_path()?;
    let dir = path
        .parent()
        .ok_or_else(|| anyhow!("{} has no parent", path.display()))?;
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let tmp = dir.join(format!(".{RECOVERY_UNIT}.tmp"));
    std::fs::write(&tmp, text).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, &path).with_context(|| format!("write {}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::spec::CommandSpec;
    use crate::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
    use blut_types::semantics::Effect;
    use std::cell::RefCell;

    /// Pins the jobs, admission and boot id to a temp dir while held.
    struct Sandbox {
        dir: tempfile::TempDir,
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
        _lock: std::sync::MutexGuard<'static, ()>,
    }

    impl Sandbox {
        fn new(boot: &str) -> Self {
            let lock = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let dir = tempfile::tempdir().unwrap();
            let mut sandbox = Self {
                saved: Vec::new(),
                _lock: lock,
                dir,
            };
            let root = sandbox.dir.path().to_path_buf();
            sandbox.set("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into_os_string());
            // `fail_job` ends the job's run in the run ledger (EX-runrec).
            sandbox.set("LAMU_TRAIN_DATA_DIR", root.join("data").into_os_string());
            sandbox.set(
                "BLUT_ADMISSION_DIR",
                root.join("admission").into_os_string(),
            );
            sandbox.set(
                "BLUT_BROKER_CONFIG",
                root.join("absent.toml").into_os_string(),
            );
            sandbox.set("BLUT_BOOT_ID", boot.into());
            std::fs::create_dir_all(root.join("jobs")).unwrap();
            sandbox
        }

        fn set(&mut self, key: &'static str, value: std::ffi::OsString) {
            self.saved.push((key, std::env::var_os(key)));
            // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
            unsafe { std::env::set_var(key, value) };
        }

        fn jobs(&self) -> PathBuf {
            self.dir.path().join("jobs")
        }
    }

    impl Drop for Sandbox {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..).rev() {
                // SAFETY: TEST_ENV_LOCK is still held.
                unsafe {
                    match value {
                        Some(value) => std::env::set_var(key, value),
                        None => std::env::remove_var(key),
                    }
                }
            }
        }
    }

    fn registry() -> Catalog {
        let mut reg = Catalog::new();
        crate::commands::register(&mut reg);
        reg
    }

    /// A one-command plan whose node is labelled `label` with `effect`.
    fn spec(label: &str, effect: Effect, cwd: &Path) -> PlanSpec {
        let command = CommandSpec::from_argv("n", vec!["true".into()], cwd.to_path_buf())
            .with_label(Some(label.to_string()))
            .with_effect(effect);
        PlanSpec {
            name: label.to_string(),
            nodes: vec![SpecNode::new(
                "command",
                serde_json::to_value(&command).unwrap(),
            )],
            edges: Vec::new(),
            expansions: Vec::new(),
            condition_gates: Vec::new(),
            version: PLAN_SPEC_VERSION,
        }
    }

    /// A job of boot `boot` that ran `spec` and whose status log is `lines`.
    fn job(
        jobs: &Path,
        id: &str,
        spec: &PlanSpec,
        boot: &str,
        binary: &Path,
        lines: &[serde_json::Value],
    ) -> PathBuf {
        let dir = jobs.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("state"), "running").unwrap();
        std::fs::write(dir.join("driver"), format!("4000000 77 boot={boot}")).unwrap();
        std::fs::write(dir.join("planspec.json"), serde_json::to_vec(spec).unwrap()).unwrap();
        let plan = crate::registry_db::typecheck(&registry(), spec).unwrap();
        plan.graph_structure().unwrap().write_to(&dir).unwrap();
        std::fs::write(
            dir.join("launch.json"),
            serde_json::json!({
                "schema": "blut.launch/v1",
                "code_identity": "00",
                "binary": binary,
                "host": "h",
            })
            .to_string(),
        )
        .unwrap();
        let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
        std::fs::write(dir.join("status.jsonl"), body).unwrap();
        dir
    }

    fn begin() -> serde_json::Value {
        serde_json::json!({"kind": "stage_begin", "node_idx": 0, "stage_name": "command"})
    }

    /// Records every request instead of starting anything.
    #[derive(Default)]
    struct FakeRelauncher {
        seen: RefCell<Vec<RelaunchRequest>>,
    }

    impl Relauncher for FakeRelauncher {
        fn relaunch(&self, request: &RelaunchRequest) -> Result<(), RelaunchError> {
            self.seen.borrow_mut().push(request.clone());
            Ok(())
        }
    }

    #[test]
    fn read_driver_parses_every_record_form() {
        let parse = |body: &str| {
            crate::jobs::parse_driver_record(body)
                .map(|d| (d.identity.pid, d.identity.start_time, d.boot_id))
        };
        assert_eq!(parse("42"), Some((42, None, None)));
        assert_eq!(parse("42 9001"), Some((42, Some(9001), None)));
        assert_eq!(parse("42 boot=b-1"), Some((42, None, Some("b-1".into()))));
        assert_eq!(
            parse("42 9001 boot=b-1\n"),
            Some((42, Some(9001), Some("b-1".into())))
        );
        // A record written before boot ids: the pre-change format.
        assert_eq!(parse("42 9001\n"), Some((42, Some(9001), None)));
        assert_eq!(parse("boot=b-1"), None);
        assert_eq!(parse(""), None);
    }

    #[test]
    fn the_driver_record_names_its_boot_and_still_reads_as_an_identity() {
        let sandbox = Sandbox::new("boot-now");
        let id = "20261209-000000-000000099";
        std::fs::create_dir_all(sandbox.jobs().join(id)).unwrap();
        let guard = crate::jobs::record_driver(id);
        let body = std::fs::read_to_string(sandbox.jobs().join(id).join("driver")).unwrap();
        assert!(body.ends_with(" boot=boot-now"), "{body}");
        let info = crate::jobs::read_driver_info(id).unwrap().unwrap();
        assert_eq!(info.boot_id.as_deref(), Some("boot-now"));
        assert_eq!(info.identity.pid, std::process::id());
        assert_eq!(
            crate::jobs::read_driver(id).unwrap(),
            Some(info.identity),
            "read_driver gives the same identity"
        );
        drop(guard);
    }

    #[test]
    fn a_boot_id_with_whitespace_is_left_out_of_the_record() {
        let me = crate::python_kill::ChildIdentity {
            pid: 7,
            pgid: 7,
            start_time: Some(8),
        };
        assert_eq!(crate::jobs::driver_record_body(&me, Some("a b")), "7 8");
        assert_eq!(
            crate::jobs::driver_record_body(&me, Some("ab")),
            "7 8 boot=ab"
        );
    }

    #[test]
    fn recovery_relaunches_resumable_jobs_and_fails_at_most_once_ones() {
        let sandbox = Sandbox::new("boot-after");
        let jobs = sandbox.jobs();
        let cwd = sandbox.dir.path();
        let binary = std::env::current_exe().unwrap();
        let queued = "20261209-000000-000000001";
        let running = "20261209-000000-000000002";
        let once = "20261209-000000-000000003";
        let live = "20261209-000000-000000004";
        job(
            &jobs,
            queued,
            &spec("q", Effect::AtLeastOnce, cwd),
            "boot-before",
            &binary,
            &[],
        );
        job(
            &jobs,
            running,
            &spec("r", Effect::AtLeastOnce, cwd),
            "boot-before",
            &binary,
            &[begin()],
        );
        let once_dir = job(
            &jobs,
            once,
            &spec("o", Effect::AtMostOnce, cwd),
            "boot-before",
            &binary,
            &[begin()],
        );
        // A job of this boot is not recovery's.
        job(
            &jobs,
            live,
            &spec("l", Effect::AtLeastOnce, cwd),
            "boot-after",
            &binary,
            &[begin()],
        );

        let env = vec![("PATH".to_string(), "/usr/bin".to_string())];
        let plans = plan_recovery(&registry(), &env).unwrap();
        let decisions: Vec<(&str, &str)> = plans
            .iter()
            .map(|p| (p.job_id.as_str(), p.decision.as_str()))
            .collect();
        assert_eq!(
            decisions,
            [(queued, "requeue"), (running, "relaunch"), (once, "fail")]
        );

        let fake = FakeRelauncher::default();
        let applied = apply(&plans, &fake);
        assert!(applied.iter().all(|a| a.result.is_ok()), "{applied:?}");
        let seen = fake.seen.borrow();
        let argv: Vec<&[String]> = seen.iter().map(|r| r.argv.as_slice()).collect();
        let bin = binary.display().to_string();
        assert_eq!(
            argv,
            [
                &[bin.clone(), "plan".into(), "resume".into(), queued.into()][..],
                &[bin.clone(), "plan".into(), "resume".into(), running.into()][..],
            ]
        );
        assert_eq!(seen[0].unit, format!("blut-recover-{queued}"));
        assert_eq!(seen[0].env, env);

        assert_eq!(
            std::fs::read_to_string(once_dir.join("state")).unwrap(),
            "failed"
        );
        let record: serde_json::Value =
            serde_json::from_slice(&std::fs::read(once_dir.join(RECOVERY_FILE)).unwrap()).unwrap();
        assert_eq!(record["decision"], "fail");
        assert_eq!(
            record["message"],
            "interrupted by reboot: node 0 (o) is at-most-once"
        );
        assert_eq!(
            std::fs::read_to_string(jobs.join(running).join("state")).unwrap(),
            "running",
            "a relaunched job keeps its state until its resume writes one"
        );
        assert!(jobs.join(running).join(RECOVERY_FILE).is_file());
    }

    #[test]
    fn systemd_run_gets_the_unit_the_environment_and_the_command() {
        let request = RelaunchRequest::new(
            "20261209-000000-000000001",
            Path::new("/opt/b$in/blut"),
            &[("LAMU_TRAIN_JOBS_DIR".to_string(), "/j obs".to_string())],
        );
        // M4: the runner hosts the engine and its library stages; its unit
        // gets the OOM backstop every unit BLUT starts gets (systemd, so
        // Linux only; the arguments are checked everywhere).
        let backstop = [
            "OOMScoreAdjust=500".to_string(),
            "OOMPolicy=kill".to_string(),
        ];
        #[cfg(target_os = "linux")]
        assert_eq!(
            crate::containment::systemd::oom_backstop_properties(|| Ok(100)),
            backstop
        );
        assert_eq!(
            systemd_run_argv(&request, &backstop),
            [
                "--user",
                "--unit=blut-recover-20261209-000000-000000001",
                "--collect",
                "--description=blut recover 20261209-000000-000000001",
                "-p",
                "OOMScoreAdjust=500",
                "-p",
                "OOMPolicy=kill",
                "--setenv=LAMU_TRAIN_JOBS_DIR=/j obs",
                "--",
                "/opt/b$$in/blut",
                "plan",
                "resume",
                "20261209-000000-000000001",
            ]
        );
    }

    #[test]
    fn the_environment_lists_only_allowed_variables_once() {
        let lookup = |name: &str| match name {
            "LAMU_TRAIN_JOBS_DIR" => Some("/jobs".into()),
            "BLUT_ADMISSION_DIR" => Some("/adm".into()),
            "BLUT_BOOT_ID" => Some("b".into()),
            "PATH" => Some("/bin".into()),
            "AWS_SECRET_ACCESS_KEY" => Some("never".into()),
            _ => None,
        };
        let names = |env: Vec<(String, String)>| -> Vec<String> {
            env.into_iter().map(|(name, _)| name).collect()
        };
        assert_eq!(
            names(state_environment(lookup).unwrap()),
            ["LAMU_TRAIN_JOBS_DIR", "BLUT_ADMISSION_DIR"]
        );
        assert_eq!(
            names(relaunch_environment(lookup).unwrap()),
            [
                "LAMU_TRAIN_JOBS_DIR",
                "BLUT_ADMISSION_DIR",
                "PATH",
                "BLUT_BOOT_ID"
            ]
        );
        let bad = |name: &str| (name == "XDG_STATE_HOME").then(|| "a\nb".into());
        assert!(state_environment(bad).is_err());
    }

    #[test]
    fn the_unit_quotes_its_command_and_environment() {
        let text = recovery_unit_text(
            Path::new("/opt/my tools/bl%ut"),
            &[("LAMU_TRAIN_JOBS_DIR".to_string(), "/j\"o%bs".to_string())],
        )
        .unwrap();
        assert_eq!(
            text,
            "[Unit]\n\
             Description=blut: resume queued and paused jobs after a reboot\n\n\
             [Service]\n\
             Type=oneshot\n\
             Environment=\"LAMU_TRAIN_JOBS_DIR=/j\\\"o%%bs\"\n\
             ExecStart='/opt/my tools/bl%%ut' queue recover\n\n\
             [Install]\n\
             WantedBy=default.target\n"
        );
    }

    #[test]
    fn a_paused_node_restores_paused_unless_another_runs_again() {
        let graph: PlanGraph = serde_json::from_value(serde_json::json!({
            "name": "p",
            "nodes": [
                {"idx": 0, "stage_name": "command", "args_summary": "", "label": "a"},
                {"idx": 1, "stage_name": "command", "args_summary": "", "label": "b"},
            ],
            "edges": [],
        }))
        .unwrap();
        let observed = |statuses: [Option<NodeStatus>; 2]| -> Vec<NodeObservation> {
            statuses
                .into_iter()
                .map(|status| NodeObservation {
                    status,
                    ..NodeObservation::default()
                })
                .collect()
        };
        let rerun = NodeFacts {
            may_rerun: true,
            cached: false,
        };
        let once = NodeFacts {
            may_rerun: false,
            cached: false,
        };
        let paused: BTreeSet<u32> = [0].into();
        let held = observed([Some(NodeStatus::Blocked), None]);
        assert_eq!(
            decide(&classify(&graph, &held, Some(&[rerun, rerun]), &paused)),
            Decision::RestorePaused
        );
        let frozen_and_running = observed([Some(NodeStatus::Paused), Some(NodeStatus::Running)]);
        assert_eq!(
            decide(&classify(
                &graph,
                &frozen_and_running,
                Some(&[rerun, rerun]),
                &paused
            )),
            Decision::Relaunch
        );
        // A frozen at-most-once node already started: the job fails.
        assert_eq!(
            decide(&classify(
                &graph,
                &frozen_and_running,
                Some(&[once, rerun]),
                &paused
            )),
            Decision::Fail("interrupted by reboot: node 0 (a) is at-most-once".into())
        );
        // An at-most-once node that finished with a cached result, or never
        // started, is fine; one that finished uncached is not.
        let done_and_waiting = observed([Some(NodeStatus::Done), Some(NodeStatus::Blocked)]);
        let cached_once = NodeFacts {
            may_rerun: false,
            cached: true,
        };
        let none = BTreeSet::new();
        assert_eq!(
            decide(&classify(
                &graph,
                &done_and_waiting,
                Some(&[cached_once, once]),
                &none
            )),
            Decision::Requeue
        );
        assert_eq!(
            first_refusal(
                &graph,
                &done_and_waiting,
                &[once, once],
                Interruption::Ended
            ),
            Some("node 0 (a) is at-most-once and already ran; start a new run".into())
        );
        // Without facts nothing is refused here.
        assert_eq!(
            decide(&classify(&graph, &frozen_and_running, None, &paused)),
            Decision::Relaunch
        );
    }

    /// A job of a trial (its `trial.json`, EX-driver) is not resumed: its
    /// trial's driver starts again in the trial's unit, and it decides.
    #[test]
    fn a_trial_job_relaunches_its_driver() {
        let dir = tempfile::tempdir().unwrap();
        let job = dir.path().join("20261218-000000-1");
        std::fs::create_dir_all(&job).unwrap();
        std::fs::write(
            job.join(crate::cli::launch_options::LAUNCH_FILE),
            r#"{"binary": "/opt/blut"}"#,
        )
        .unwrap();
        assert_eq!(plan_trial_job("20261218-000000-1", &job), None);

        let marker = blut_types::experiment::TrialMarker::new(
            "digits",
            "default",
            "conv",
            7,
            0,
            blut_types::experiment::TrialRole::Train,
            blut_types::experiment::TrialPurpose::Challenger,
        );
        crate::exp::marker::write_trial_marker(&job, &marker).unwrap();
        let recovery = plan_trial_job("20261218-000000-1", &job).expect("a trial job");
        assert_eq!(recovery.decision, Decision::Relaunch);
        let request = recovery.relaunch.expect("a relaunch");
        assert_eq!(
            request.argv,
            [
                "/opt/blut",
                "exp",
                "trial",
                "run",
                "digits",
                &marker.trial_id
            ]
        );
        assert_eq!(
            request.unit,
            crate::exp::unit::driver_unit_name("digits", &marker.trial_id)
        );
        assert_eq!(
            request.trial,
            Some(("digits".to_string(), marker.trial_id.clone()))
        );
        assert!(request.env.is_empty());
    }
}
