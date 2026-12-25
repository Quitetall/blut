// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! General-runner launch options (docs/GENERAL_RUNNER.md): the
//! `--needs`, `--class`, `--pool`, `--wait`, `--keep-going` and `--fail-fast`
//! flags, what the host's `broker.toml` adds to them, and their record in the
//! job directory (`launch.json`), which `plan resume` reads back.
//!
//! `launch.json` records how a job was launched, never what it ran with: no
//! argv, no environment values.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::sched::{SupersedeTag, TicketMeta};
use serde::{Deserialize, Serialize};

use crate::broker::host_admission::HostAdmission;
use crate::framework::FailurePolicy;
use crate::framework::control::ControlPolicy;
use crate::framework::plan_spec::PlanSpec;
use crate::run_facts::RunFacts;

/// The schema tag of `launch.json`.
pub(crate) const LAUNCH_SCHEMA: &str = "blut.launch/v1";
/// The file name of the launch record in a job directory.
pub(crate) const LAUNCH_FILE: &str = "launch.json";

/// The general runner's launch flags.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct LaunchFlags {
    /// Default host needs of every node that declares none, e.g.
    /// `cpu=2,ram=4G,gpu=1,vram=10G,pool=licence`.
    #[arg(long, value_name = "SPEC")]
    pub needs: Option<String>,
    /// Queue class: interactive, ci or batch.
    #[arg(long, value_name = "CLASS")]
    pub class: Option<String>,
    /// A named pool the job draws a slot from (repeatable).
    #[arg(long = "pool", value_name = "NAME")]
    pub pools: Vec<String>,
    /// How long a node may wait for host admission: `0` tries once, else a
    /// duration such as `90s` or `2h`.
    #[arg(long, value_name = "DURATION")]
    pub wait: Option<String>,
    /// Keep running every node that does not depend on a failed one.
    #[arg(long, conflicts_with = "fail_fast")]
    pub keep_going: bool,
    /// Stop the plan at the first failed node (the default, except for a
    /// `blut run` DAG file).
    #[arg(long)]
    pub fail_fast: bool,
    /// Refuse the launch, before any job exists, unless its custody is
    /// Open (exit 77).
    #[arg(long)]
    pub require_open: bool,
    /// The scheduling flags (docs/HOST_SCHEDULING.md). Boxed: the
    /// subcommand enums that flatten these flags stay small.
    #[command(flatten)]
    pub sched: Box<SchedLaunchFlags>,
}

/// The scheduling launch flags
/// (docs/HOST_SCHEDULING.md).
#[derive(clap::Args, Debug, Clone, Default)]
pub struct SchedLaunchFlags {
    /// Priority within the class, -8..=8; higher runs first.
    #[arg(
        long,
        value_name = "N",
        allow_negative_numbers = true,
        value_parser = clap::value_parser!(i8).range(-8..=8)
    )]
    pub priority: Option<i8>,
    /// The project the work is accounted to (default: the launch
    /// repository).
    #[arg(long, value_name = "NAME")]
    pub project: Option<String>,
    /// Supersede key: a later generation of it replaces this job.
    #[arg(long, value_name = "KEY")]
    pub supersede: Option<String>,
    /// The git ref the superseding work builds.
    #[arg(long, value_name = "REF", requires = "supersede")]
    pub supersede_ref: Option<String>,
    /// The generation of the supersede key.
    #[arg(long, value_name = "N", requires = "supersede")]
    pub generation: Option<u64>,
    /// The nodes may be frozen while the owner is present (batch only; a
    /// promise that they hold no lock another job waits on).
    #[arg(long)]
    pub freezable: bool,
    /// Start only after this job has finished (repeatable).
    #[arg(long = "after", value_name = "JOB")]
    pub after: Vec<String>,
    /// Keep the job directory this long after the job finishes.
    #[arg(long, value_name = "DURATION")]
    pub retain: Option<String>,
}

/// A control policy to launch with. `ControlPolicy` promises neither `Debug`
/// nor `Clone`, and [`LaunchOptions`] has both.
#[derive(Clone)]
pub(crate) struct ControlSlot(pub(crate) Arc<dyn ControlPolicy>);

impl std::fmt::Debug for ControlSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ControlSlot(..)")
    }
}

/// Launch options after parsing, and after [`resolve`](Self::resolve) the
/// host's configured admission.
#[derive(Debug, Clone, Default)]
pub(crate) struct LaunchOptions {
    failure_policy: Option<FailurePolicy>,
    class: Option<QueueClass>,
    pub(crate) default_needs: Option<ResourceNeeds>,
    pools: Vec<String>,
    wait: Option<Duration>,
    host_admission: Option<Arc<dyn HostAdmission>>,
    pub(crate) gpu_via_ledger: bool,
    node_slice: Option<String>,
    pub(crate) resume_spec: Option<PlanSpec>,
    /// The SSH hosts of `[hosts]` nodes may be placed on (#144).
    remote: Option<Arc<crate::framework::remote_exec::RemoteExecutor>>,
    /// The id the job gets, so it can be recorded before the job exists. `None`
    /// makes a new one.
    pub(crate) preset_job_id: Option<String>,
    /// Watches the run and may stop a branch of it.
    pub(crate) control: Option<ControlSlot>,
    /// How long the whole plan may take, waiting included.
    pub(crate) deadline: Option<Duration>,
    /// Which experiment, trial and attempt the run is.
    pub(crate) run_facts: Option<RunFacts>,
    /// What every node's ticket carries besides class and needs (0.4).
    pub(crate) ticket_meta: TicketMeta,
    /// Never nested under a parent lease, even when one is found (EX
    /// trials).
    pub(crate) top_level: bool,
    /// What `[queue.class.<class>]` sets for the nodes' units.
    pub(crate) node_class_settings: Option<crate::config::broker::classes::ClassSettings>,
    /// Whether declared `cpu=` takes in-process CPU permits
    /// (`[queue.admission] cpu` for the class).
    pub(crate) node_cpu_admission: bool,
    /// `[queue.admission] ram` for the class: whether the box's free RAM
    /// holds the launch on the host queue ([`Self::live_ram`]).
    node_ram_admission: bool,
    /// Keep the job directory this long after the job ends (`--retain`).
    pub(crate) retain: Option<Duration>,
    /// Refuse the launch unless its custody is Open (`--require-open`).
    pub(crate) require_open: bool,
}

/// `launch.json`: how a job was launched.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PersistedLaunch {
    schema: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    class: Option<QueueClass>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    default_needs: Option<ResourceNeeds>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pools: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    wait_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    failure_policy: Option<String>,
    /// Hex of the code identity digest of the binary that launched the job.
    code_identity: String,
    /// The launching binary's path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    binary: Option<String>,
    /// The boot the job was launched in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    boot_id: Option<String>,
    /// The host the job was launched on.
    host: String,
    /// What the job's tickets carry (0.4); left out when empty.
    #[serde(default, skip_serializing_if = "TicketMeta::is_empty")]
    ticket: TicketMeta,
    /// `--retain`, in seconds (0.4).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retain_secs: Option<u64>,
    /// `--wait unlimited` (0.4). `wait_secs` is then left out; without it the
    /// record is as 0.3 wrote it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    wait_unlimited: bool,
}

fn parse_class(text: &str) -> Result<QueueClass> {
    text.parse::<QueueClass>()
        .map_err(|e| anyhow!("--class {text}: {e}"))
}

/// `--wait unlimited`: a node waits for host admission until it is
/// admitted, cancelled or the plan's deadline passes. The executor's expiry
/// rule (`wait - waited`, saturating) never reaches zero for it.
pub(crate) const UNLIMITED_WAIT: Duration = Duration::MAX;

/// The word `--wait` takes for [`UNLIMITED_WAIT`].
const UNLIMITED_WORD: &str = "unlimited";

fn parse_wait(text: &str) -> Result<Duration> {
    match text.trim() {
        "0" => return Ok(Duration::ZERO),
        UNLIMITED_WORD => return Ok(UNLIMITED_WAIT),
        _ => {}
    }
    crate::human_duration::parse(text).map_err(|e| anyhow!("--wait {text}: {e}"))
}

/// How long a node of `class` waits for host admission when `--wait` is not
/// given: unlimited for interactive work, 6 h for ci and batch. An explicit
/// `--wait`, `unlimited` included, is never replaced by it.
fn default_wait(class: QueueClass) -> Option<Duration> {
    match class {
        QueueClass::Interactive => None,
        _ => Some(Duration::from_secs(6 * 3600)),
    }
}

impl LaunchOptions {
    /// Wait without limit for host admission unless a wait was given (EX
    /// trials: the trial's deadline bounds the wait instead).
    pub(crate) fn with_unlimited_wait_by_default(mut self) -> Self {
        if self.wait.is_none() {
            self.wait = Some(UNLIMITED_WAIT);
        }
        self
    }
}

fn policy_str(policy: FailurePolicy) -> &'static str {
    match policy {
        FailurePolicy::FailFast => "fail_fast",
        FailurePolicy::ContinueIndependent => "continue_independent",
    }
}

fn parse_policy(text: &str) -> Result<FailurePolicy> {
    match text {
        "fail_fast" => Ok(FailurePolicy::FailFast),
        "continue_independent" => Ok(FailurePolicy::ContinueIndependent),
        other => bail!("unknown failure policy '{other}'"),
    }
}

impl LaunchOptions {
    /// Parse the flags. Nothing about the host is read here.
    pub(crate) fn from_flags(flags: &LaunchFlags) -> Result<Self> {
        let default_needs = flags
            .needs
            .as_deref()
            .map(|spec| {
                spec.parse::<ResourceNeeds>()
                    .map_err(|e| anyhow!("--needs {spec}: {e}"))
            })
            .transpose()?;
        let failure_policy = match (flags.keep_going, flags.fail_fast) {
            (true, true) => bail!("--keep-going and --fail-fast conflict"),
            (true, false) => Some(FailurePolicy::ContinueIndependent),
            (false, true) => Some(FailurePolicy::FailFast),
            (false, false) => None,
        };
        Ok(Self {
            failure_policy,
            class: flags.class.as_deref().map(parse_class).transpose()?,
            default_needs,
            pools: flags.pools.clone(),
            wait: flags.wait.as_deref().map(parse_wait).transpose()?,
            ticket_meta: ticket_meta_of(&flags.sched)?,
            require_open: flags.require_open,
            retain: flags
                .sched
                .retain
                .as_deref()
                .map(|text| {
                    crate::human_duration::parse(text).map_err(|e| anyhow!("--retain {text}: {e}"))
                })
                .transpose()?,
            ..Self::default()
        })
    }

    /// Carry `meta` on every node's ticket (EX trials: project and priority
    /// from the experiment).
    pub(crate) fn with_ticket_meta(mut self, meta: TicketMeta) -> Self {
        self.ticket_meta = meta;
        self
    }

    /// Never run nested under a parent lease: keep this launch's class, slice
    /// and needs even when one is found (EX trials).
    pub(crate) fn top_level(mut self) -> Self {
        self.top_level = true;
        self
    }

    /// Refuse the launch unless its custody is Open (`--require-open`).
    pub(crate) fn with_require_open(mut self, require_open: bool) -> Self {
        self.require_open = require_open;
        self
    }

    /// What of these options a stage or the queue is handed, which the
    /// launch's custody judges (docs/EXPORT_BOUNDARY.md §3.1,
    /// `LaunchOptions`): the ticket's project, supersede key and `--after`
    /// jobs, the class, the pools, the deadline, and the experiment, arm
    /// and trial its run facts name (the ledgers and exports carry them).
    /// Null when none is set.
    pub(crate) fn judged(&self) -> serde_json::Value {
        let mut judged = serde_json::Map::new();
        if let Ok(meta) = serde_json::to_value(&self.ticket_meta)
            && meta.as_object().is_some_and(|meta| !meta.is_empty())
        {
            judged.insert("ticket".into(), meta);
        }
        if let Some(class) = self.class {
            judged.insert("class".into(), serde_json::json!(class.as_str()));
        }
        if !self.pools.is_empty() {
            judged.insert("pools".into(), serde_json::json!(self.pools));
        }
        if let Some(deadline) = self.deadline {
            judged.insert(
                "deadline_secs".into(),
                serde_json::json!(deadline.as_secs()),
            );
        }
        if let Some(facts) = &self.run_facts {
            let mut named = serde_json::Map::new();
            for (key, value) in [
                ("experiment", &facts.experiment),
                ("arm", &facts.arm),
                ("trial_id", &facts.trial_id),
            ] {
                if let Some(value) = value {
                    named.insert(key.into(), serde_json::json!(value));
                }
            }
            // The trial's earlier jobs, which were handed the scratch this
            // run is (`BLUT_TRIAL_DIR`, G11): each is judged as a job.
            if !facts.trial_jobs.is_empty() {
                named.insert("trial_jobs".into(), serde_json::json!(facts.trial_jobs));
            }
            if !named.is_empty() {
                judged.insert("run_facts".into(), serde_json::Value::Object(named));
            }
        }
        if judged.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::Value::Object(judged)
        }
    }

    /// Record the PlanSpec the job runs, so it can be resumed from it.
    pub(crate) fn with_resume_spec(mut self, spec: PlanSpec) -> Self {
        self.resume_spec = Some(spec);
        self
    }

    /// The queue class that was asked for.
    pub(crate) fn class(&self) -> Option<QueueClass> {
        self.class
    }

    /// How long the launch waits for admission: `--wait`, else the class
    /// default once resolved. `None` waits without limit.
    pub(crate) fn admission_wait(&self) -> Option<Duration> {
        self.wait
    }

    /// Whether the box's free RAM gates this launch, once resolved. On the
    /// host queue it does only for a class that gates `ram`
    /// (`[queue.admission]`, off by default since the owner's decision of
    /// 2026-12-19): the kernel and the class's cgroup limits share memory,
    /// and no launch is held or refused because other jobs use RAM at that
    /// instant. Without `broker.toml` there is no queue and the slice-1
    /// refusal stands.
    pub(crate) fn live_ram(&self) -> crate::broker::tenant_quota::LiveRam {
        if self.gpu_via_ledger && !self.node_ram_admission {
            crate::broker::tenant_quota::LiveRam::Shared
        } else {
            crate::broker::tenant_quota::LiveRam::Gate
        }
    }

    /// Set the queue class.
    pub(crate) fn with_class(mut self, class: QueueClass) -> Self {
        self.class = Some(class);
        self
    }

    /// Give the job this id.
    pub(crate) fn with_preset_job_id(mut self, job_id: impl Into<String>) -> Self {
        self.preset_job_id = Some(job_id.into());
        self
    }

    /// Let `policy` watch the run and stop a branch of it.
    pub(crate) fn with_control(mut self, policy: Arc<dyn ControlPolicy>) -> Self {
        self.control = Some(ControlSlot(policy));
        self
    }

    /// Bound the whole plan, waiting included.
    pub(crate) fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Say which experiment, trial and attempt the run is.
    pub(crate) fn with_run_facts(mut self, facts: RunFacts) -> Self {
        self.run_facts = Some(facts);
        self
    }

    /// Settle the options against the host: the queue class (`--class`,
    /// else interactive when stdin is a terminal, else batch), the default
    /// needs (`--needs` plus one slot of each `--pool`), the admission wait
    /// (`--wait`, else unlimited for interactive and 6 h for ci and batch),
    /// and what `broker.toml` configures: its admission layers, whether the
    /// ledger takes over GPU exclusivity, the class's slice, and the SSH
    /// hosts of `[hosts]` that nodes may be placed on (over `ssh`, or
    /// `$BLUT_SSH_PROGRAM`). With no `broker.toml` there is no host admission
    /// and no host, so neither the class nor the wait changes how the launch
    /// runs.
    pub(crate) fn resolve(self) -> Result<Self> {
        use std::io::IsTerminal;
        let configured = crate::broker::host_admission::configured()
            .map_err(|e| anyhow!("host admission: {e}"))?;
        let cfg = crate::config::broker::load().map_err(|e| anyhow!("{e}"))?;
        self.resolve_with(&cfg, configured, std::io::stdin().is_terminal())
    }

    /// [`resolve`](Self::resolve) against an explicit config and terminal.
    fn resolve_with(
        mut self,
        cfg: &crate::config::broker::BrokerConfig,
        configured: crate::broker::host_admission::ConfiguredAdmission,
        stdin_is_terminal: bool,
    ) -> Result<Self> {
        let class = self.class.unwrap_or(if stdin_is_terminal {
            QueueClass::Interactive
        } else {
            QueueClass::Batch
        });
        self.class = Some(class);
        if !self.pools.is_empty() {
            let mut needs = self.default_needs.take().unwrap_or_default();
            for pool in &self.pools {
                if let Some(source) = &cfg.source
                    && cfg.pools.get(pool).is_none()
                {
                    bail!("--pool {pool}: {} has no [pools.{pool}]", source.display());
                }
                needs.pools.entry(pool.clone()).or_insert(1);
            }
            self.default_needs = Some(needs);
        }
        // An explicit `--wait` is kept, `unlimited` included: only a launch
        // that gave none gets the class default.
        if self.wait.is_none() {
            self.wait = default_wait(class);
        }
        self.host_admission = configured.admission;
        self.gpu_via_ledger = configured.ledger_active;
        self.node_slice = crate::config::broker::pools::slice_for(cfg, class);
        self.remote = if cfg.hosts.is_empty() {
            None
        } else {
            let named = cfg.hosts.targets().map_err(|e| match &cfg.source {
                Some(source) => anyhow!("{}: {e}", source.display()),
                None => e,
            })?;
            Some(Arc::new(
                crate::framework::remote_exec::RemoteExecutor::named(
                    Arc::new(crate::ssh::transport::ProcessTransport::from_env()),
                    named,
                ),
            ))
        };
        self.resolve_sched(cfg)?;
        Ok(self)
    }

    /// Apply these options to an executor context. Unset options leave the
    /// context as it is.
    pub(crate) fn apply(&self, ctx: crate::framework::ExecCtx) -> crate::framework::ExecCtx {
        let mut ctx = ctx;
        if let Some(policy) = self.failure_policy {
            ctx = ctx.with_failure_policy(policy);
        }
        if let Some(class) = self.class {
            ctx = ctx.with_class(class);
        }
        if self.host_admission.is_some() {
            ctx = ctx.with_host_admission(self.host_admission.clone());
        }
        if self.wait.is_some() {
            ctx = ctx.with_admission_wait(self.wait);
        }
        if self.node_slice.is_some() {
            ctx.node_slice = self.node_slice.clone();
        }
        if self.remote.is_some() {
            ctx.remote = self.remote.clone();
        }
        self.apply_sched(ctx)
    }

    fn to_persisted(&self) -> PersistedLaunch {
        PersistedLaunch {
            schema: LAUNCH_SCHEMA.to_string(),
            class: self.class,
            default_needs: self.default_needs.clone(),
            pools: self.pools.clone(),
            wait_secs: self
                .wait
                .filter(|wait| *wait != UNLIMITED_WAIT)
                .map(|wait| wait.as_secs_f64()),
            failure_policy: self.failure_policy.map(|p| policy_str(p).to_string()),
            code_identity: crate::framework::code_identity::current_digest()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect(),
            binary: std::env::current_exe()
                .ok()
                .map(|path| path.display().to_string()),
            boot_id: crate::host_identity::boot_id(),
            host: crate::host_identity::hostname(),
            ticket: self.ticket_meta.clone(),
            retain_secs: self.retain.map(|retain| retain.as_secs()),
            wait_unlimited: self.wait == Some(UNLIMITED_WAIT),
        }
    }

    fn from_persisted_record(record: PersistedLaunch) -> Result<Self> {
        if record.schema != LAUNCH_SCHEMA {
            bail!(
                "launch record schema '{}' is not {LAUNCH_SCHEMA}",
                record.schema
            );
        }
        Ok(Self {
            failure_policy: record
                .failure_policy
                .as_deref()
                .map(parse_policy)
                .transpose()?,
            class: record.class,
            default_needs: record.default_needs,
            pools: record.pools,
            wait: match record.wait_unlimited {
                true => Some(UNLIMITED_WAIT),
                false => record
                    .wait_secs
                    .map(Duration::try_from_secs_f64)
                    .transpose()
                    .map_err(|e| anyhow!("launch record wait: {e}"))?,
            },
            ticket_meta: record.ticket,
            retain: record.retain_secs.map(Duration::from_secs),
            ..Self::default()
        })
    }

    /// The launch options recorded in `job_dir`, `None` for a job launched
    /// before `launch.json` existed.
    pub(crate) fn from_persisted(job_dir: &Path) -> Result<Option<Self>> {
        let path = job_dir.join(LAUNCH_FILE);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e).with_context(|| format!("read {}", path.display())),
        };
        let record: PersistedLaunch =
            serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        Self::from_persisted_record(record).map(Some)
    }

    /// Write `launch.json` into `job_dir` (atomically).
    pub(crate) fn persist(&self, job_dir: &Path) -> Result<()> {
        let path = job_dir.join(LAUNCH_FILE);
        let tmp = job_dir.join(format!(".{LAUNCH_FILE}.tmp"));
        let body = serde_json::to_vec_pretty(&self.to_persisted())?;
        std::fs::write(&tmp, body).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, &path).with_context(|| format!("write {}", path.display()))?;
        Ok(())
    }
}

/// The ticket metadata the scheduling flags ask for.
fn ticket_meta_of(flags: &SchedLaunchFlags) -> Result<TicketMeta> {
    let mut meta = TicketMeta::new()
        .with_freezable(flags.freezable)
        .with_after(flags.after.clone());
    if let Some(priority) = flags.priority {
        meta = meta
            .with_priority(priority)
            .map_err(|e| anyhow!("--priority: {e}"))?;
    }
    if let Some(project) = &flags.project {
        meta = meta.with_project(project.trim());
    }
    if let Some(key) = &flags.supersede {
        let mut tag = SupersedeTag::new(key, flags.generation.unwrap_or(0));
        if let Some(ref_name) = &flags.supersede_ref {
            tag = tag.with_ref_name(ref_name);
        }
        meta = meta.with_supersede(tag);
    } else if flags.supersede_ref.is_some() || flags.generation.is_some() {
        bail!("--supersede-ref and --generation need --supersede");
    }
    Ok(meta)
}

/// The project of the repository holding the launch directory: its remote
/// normalized ([`blut_types::sched::normalize_project`]), or for a
/// repository without one, `local:` and the main worktree's path, so every
/// worktree of one repository is one project.
fn launch_project() -> Option<String> {
    project_of_repo(&crate::broker::history::launch_repo()?)
}

/// [`launch_project`] from what the run's provenance records as its repo: a
/// remote URL, or the toplevel path of a repository without one.
fn project_of_repo(repo: &str) -> Option<String> {
    let path = Path::new(repo);
    if !path.is_absolute() {
        return Some(blut_types::sched::normalize_project(repo));
    }
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(path)
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    let common = String::from_utf8(out.stdout).ok()?;
    let common = Path::new(common.trim());
    let main = if out.status.success() && common.file_name().is_some_and(|n| n == ".git") {
        common.parent().unwrap_or(path)
    } else if out.status.success() && !common.as_os_str().is_empty() {
        // A bare repository's worktree: the common dir itself.
        common
    } else {
        path
    };
    Some(blut_types::sched::normalize_project(&format!(
        "{}{}",
        blut_types::sched::LOCAL_PROJECT_PREFIX,
        main.display()
    )))
}

/// The usage error of a `--freezable` launch the owner's rule refuses.
fn freezable_refusal(why: impl std::fmt::Display) -> anyhow::Error {
    super::exit::CliExit::new(
        super::exit::EXIT_USAGE,
        format!(
            "--freezable: {why}. Only batch work may be frozen, never CI, interactive, GPU, pool \
             or lock holders, or nested drivers (docs/HOST_SCHEDULING.md)"
        ),
    )
}

impl LaunchOptions {
    /// The 0.4 scheduling part of [`resolve`](Self::resolve): the project,
    /// the class settings, `[queue.default_needs]`, a parent lease, and the
    /// `--freezable` rule.
    fn resolve_sched(&mut self, cfg: &crate::config::broker::BrokerConfig) -> Result<()> {
        if cfg.source.is_some() {
            // A policy or backfill mode this build does not implement is
            // refused before anything is filed, as a typed refusal.
            crate::broker::queue_policy::Policy::from_config(&cfg.queue).map_err(|refusal| {
                anyhow::Error::new(refusal).context(match &cfg.source {
                    Some(source) => format!("{}", source.display()),
                    None => "broker.toml".to_string(),
                })
            })?;
        }
        let parent = if self.top_level {
            None
        } else {
            crate::broker::nested::parent_lease()
        };
        if let Some(parent) = &parent {
            // Nested: the parent's lease holds the cpu, ram and GPU; this
            // launch asks only for pools, in the parent's class and slice.
            self.class = Some(parent.class);
            self.node_slice = parent.slice.clone();
            self.default_needs = self.default_needs.take().map(|needs| {
                let mut pools = ResourceNeeds::new();
                pools.pools = needs.pools;
                pools
            });
        }
        let class = self.class.unwrap_or(QueueClass::Batch);
        if self.ticket_meta.project.is_none()
            && let Some(project) = launch_project()
        {
            self.ticket_meta.project = Some(project);
        }
        self.node_class_settings = crate::config::broker::classes::class_settings_for(cfg, class);
        let admission = cfg.queue.admission_for(class);
        self.node_cpu_admission = admission.cpu;
        self.node_ram_admission = admission.ram;
        if self.default_needs.is_none()
            && parent.is_none()
            && let Some(needs) = cfg.queue.default_needs(class)
        {
            self.default_needs = Some(needs.clone());
        }
        if self.ticket_meta.freezable {
            if class != QueueClass::Batch {
                return Err(freezable_refusal(format_args!(
                    "this launch is class {class}, not batch"
                )));
            }
            if let Some(pool) = self.pools.first().or_else(|| {
                self.default_needs
                    .as_ref()
                    .and_then(|needs| needs.pools.keys().next())
            }) {
                return Err(freezable_refusal(format_args!(
                    "this launch holds a slot of pool {pool}"
                )));
            }
            if self
                .default_needs
                .as_ref()
                .is_some_and(|needs| needs.gpu.count > 0 || needs.gpu.min_vram_mib > 0)
            {
                return Err(freezable_refusal("this launch needs a GPU"));
            }
            if parent.is_some() {
                return Err(freezable_refusal(
                    "this launch runs nested under a parent lease",
                ));
            }
        }
        Ok(())
    }

    /// The 0.4 scheduling part of [`apply`](Self::apply).
    fn apply_sched(&self, ctx: crate::framework::ExecCtx) -> crate::framework::ExecCtx {
        let mut ctx = ctx.with_ticket_meta(self.ticket_meta.clone());
        ctx.node_class_settings = self.node_class_settings.clone();
        ctx.node_cpu_admission = self.node_cpu_admission;
        ctx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn options_with_a_control_policy_still_clone_and_print() {
        let options = LaunchOptions::default()
            .with_control(Arc::new(crate::framework::control::KillOnNaN))
            .with_preset_job_id("20261210-120000-1")
            .with_deadline(Duration::from_secs(60))
            .with_run_facts(RunFacts::default());
        let copy = options.clone();
        assert_eq!(copy.preset_job_id.as_deref(), Some("20261210-120000-1"));
        assert_eq!(copy.deadline, Some(Duration::from_secs(60)));
        assert_eq!(copy.run_facts, Some(RunFacts::default()));
        let (a, b) = (options.control.as_ref(), copy.control.as_ref());
        assert!(Arc::ptr_eq(&a.unwrap().0, &b.unwrap().0));
        assert!(format!("{options:?}").contains("control: Some(ControlSlot(..))"));
    }

    /// The new options describe one launch. `launch.json` says how to launch
    /// the job again, and is as it was.
    #[test]
    fn launch_json_does_not_hold_the_trial_options() {
        let plain = LaunchOptions::default();
        let trial = LaunchOptions::default()
            .with_preset_job_id("20261210-120000-1")
            .with_deadline(Duration::from_secs(60))
            .with_run_facts(RunFacts::default());
        assert_eq!(plain.to_persisted(), trial.to_persisted());
    }

    #[derive(Parser, Debug)]
    struct Harness {
        #[command(flatten)]
        launch: LaunchFlags,
    }

    fn parse(args: &[&str]) -> std::result::Result<LaunchFlags, clap::Error> {
        Harness::try_parse_from(std::iter::once("t").chain(args.iter().copied())).map(|h| h.launch)
    }

    #[test]
    fn flags_parse_into_options() {
        let flags = parse(&[
            "--needs",
            "cpu=2,ram=4G",
            "--class",
            "batch",
            "--pool",
            "licence",
            "--pool",
            "scanner",
            "--wait",
            "90s",
            "--keep-going",
        ])
        .unwrap();
        let options = LaunchOptions::from_flags(&flags).unwrap();
        assert_eq!(options.class, Some(QueueClass::Batch));
        assert_eq!(
            options.default_needs,
            Some(
                ResourceNeeds::new()
                    .with_cpu_millis(2000)
                    .with_ram_bytes(4 << 30)
            )
        );
        assert_eq!(options.pools, vec!["licence", "scanner"]);
        assert_eq!(options.wait, Some(Duration::from_secs(90)));
        assert_eq!(
            options.failure_policy,
            Some(FailurePolicy::ContinueIndependent)
        );

        let zero = LaunchOptions::from_flags(&parse(&["--wait", "0"]).unwrap()).unwrap();
        assert_eq!(zero.wait, Some(Duration::ZERO), "0 means a single try");
        let none = LaunchOptions::from_flags(&parse(&[]).unwrap()).unwrap();
        assert!(none.failure_policy.is_none() && none.class.is_none() && none.wait.is_none());
    }

    #[test]
    fn bad_values_name_the_flag() {
        let err = LaunchOptions::from_flags(&parse(&["--class", "urgent"]).unwrap()).unwrap_err();
        assert!(err.to_string().contains("--class urgent"), "{err}");
        let err = LaunchOptions::from_flags(&parse(&["--needs", "cpu=lots"]).unwrap()).unwrap_err();
        assert!(err.to_string().contains("--needs cpu=lots"), "{err}");
        let err = LaunchOptions::from_flags(&parse(&["--wait", "soon"]).unwrap()).unwrap_err();
        assert!(err.to_string().contains("--wait soon"), "{err}");
    }

    #[test]
    fn keep_going_and_fail_fast_conflict() {
        let err = parse(&["--keep-going", "--fail-fast"]).unwrap_err();
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    fn broker(text: &str) -> crate::config::broker::BrokerConfig {
        let mut cfg: crate::config::broker::BrokerConfig = toml::from_str(text).unwrap();
        cfg.source = Some(std::path::PathBuf::from("/etc/test/broker.toml"));
        cfg
    }

    fn none() -> crate::broker::host_admission::ConfiguredAdmission {
        crate::broker::host_admission::ConfiguredAdmission::default()
    }

    #[test]
    fn class_defaults_to_the_terminal() {
        let cfg = crate::config::broker::BrokerConfig::default();
        let at_tty = LaunchOptions::default()
            .resolve_with(&cfg, none(), true)
            .unwrap();
        assert_eq!(at_tty.class, Some(QueueClass::Interactive));
        let piped = LaunchOptions::default()
            .resolve_with(&cfg, none(), false)
            .unwrap();
        assert_eq!(piped.class, Some(QueueClass::Batch));
        let flagged = LaunchOptions::from_flags(&parse(&["--class", "ci"]).unwrap())
            .unwrap()
            .resolve_with(&cfg, none(), true)
            .unwrap();
        assert_eq!(flagged.class, Some(QueueClass::Ci));
    }

    #[test]
    fn wait_defaults_by_class() {
        let cfg = crate::config::broker::BrokerConfig::default();
        let resolve = |args: &[&str]| {
            LaunchOptions::from_flags(&parse(args).unwrap())
                .unwrap()
                .resolve_with(&cfg, none(), false)
                .unwrap()
                .wait
        };
        assert_eq!(resolve(&["--class", "interactive"]), None, "unlimited");
        assert_eq!(
            resolve(&["--class", "ci"]),
            Some(Duration::from_secs(6 * 3600))
        );
        assert_eq!(resolve(&[]), Some(Duration::from_secs(6 * 3600)), "batch");
        assert_eq!(
            resolve(&["--class", "interactive", "--wait", "90s"]),
            Some(Duration::from_secs(90))
        );
        assert_eq!(
            resolve(&["--wait", "0"]),
            Some(Duration::ZERO),
            "0 stays a single try"
        );
    }

    #[test]
    fn pools_join_the_default_needs() {
        let cfg = broker("[pools.licence]\nslots = 2\n[pools.scanner]\nslots = 1\n");
        let options = LaunchOptions::from_flags(
            &parse(&[
                "--needs",
                "cpu=2,pool=licence:2",
                "--pool",
                "licence",
                "--pool",
                "scanner",
            ])
            .unwrap(),
        )
        .unwrap()
        .resolve_with(&cfg, none(), false)
        .unwrap();
        assert_eq!(
            options.default_needs,
            Some(
                ResourceNeeds::new()
                    .with_cpu_millis(2000)
                    .with_pool("licence", 2)
                    .with_pool("scanner", 1)
            )
        );
        let only_pool = LaunchOptions::from_flags(&parse(&["--pool", "scanner"]).unwrap())
            .unwrap()
            .resolve_with(&cfg, none(), false)
            .unwrap();
        assert_eq!(
            only_pool.default_needs,
            Some(ResourceNeeds::new().with_pool("scanner", 1))
        );
        let err = LaunchOptions::from_flags(&parse(&["--pool", "tape"]).unwrap())
            .unwrap()
            .resolve_with(&cfg, none(), false)
            .unwrap_err();
        assert!(err.to_string().contains("--pool tape"), "{err}");
    }

    #[test]
    fn slice_follows_the_class() {
        let cfg = broker("[queue.slices]\nci = \"ci.slice\"\n");
        let ci = LaunchOptions::from_flags(&parse(&["--class", "ci"]).unwrap())
            .unwrap()
            .resolve_with(&cfg, none(), true)
            .unwrap();
        assert_eq!(ci.node_slice.as_deref(), Some("ci.slice"));
        let ctx = ci.apply(crate::framework::ExecCtx::new(std::path::PathBuf::from(
            "/tmp/x",
        )));
        assert_eq!(ctx.node_slice.as_deref(), Some("ci.slice"));
        let interactive = LaunchOptions::default()
            .resolve_with(&cfg, none(), true)
            .unwrap();
        assert_eq!(interactive.node_slice, None);
    }

    #[test]
    fn hosts_give_the_context_a_remote_executor() {
        let cfg = broker("[hosts.gpu-box]\nssh = \"me@gpu-box.lan\"\nport = 2222\n[hosts.lab]\n");
        let options = LaunchOptions::default()
            .resolve_with(&cfg, none(), false)
            .unwrap();
        let ctx = options.apply(crate::framework::ExecCtx::new(std::path::PathBuf::from(
            "/tmp/x",
        )));
        let remote = ctx.remote.expect("a remote executor");
        let names: Vec<String> = remote
            .named_targets()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(names, ["gpu-box", "lab"]);
        let target = remote.by_name("gpu-box").unwrap();
        assert_eq!(target.host, "gpu-box.lan");
        assert_eq!(target.port, Some(2222));

        let without = LaunchOptions::default()
            .resolve_with(
                &crate::config::broker::BrokerConfig::default(),
                none(),
                false,
            )
            .unwrap();
        assert!(
            without
                .apply(crate::framework::ExecCtx::new(std::path::PathBuf::from(
                    "/tmp/x"
                )))
                .remote
                .is_none(),
            "no [hosts], no remote executor"
        );

        let err = LaunchOptions::default()
            .resolve_with(
                &broker("[hosts.bad]\nssh = \"-oProxyCommand=x\"\n"),
                none(),
                false,
            )
            .unwrap_err();
        let err = format!("{err:#}");
        assert!(
            err.contains("/etc/test/broker.toml") && err.contains("[hosts.bad]"),
            "{err}"
        );
    }

    #[test]
    fn persist_round_trips_without_argv_or_env() {
        let dir = tempfile::tempdir().unwrap();
        assert!(LaunchOptions::from_persisted(dir.path()).unwrap().is_none());
        let options = LaunchOptions::from_flags(
            &parse(&[
                "--needs",
                "cpu=1,ram=1G,gpu=1",
                "--class",
                "ci",
                "--wait",
                "2m",
                "--fail-fast",
            ])
            .unwrap(),
        )
        .unwrap();
        options.persist(dir.path()).unwrap();
        let back = LaunchOptions::from_persisted(dir.path()).unwrap().unwrap();
        assert_eq!(back.class, options.class);
        assert_eq!(back.default_needs, options.default_needs);
        assert_eq!(back.wait, options.wait);
        assert_eq!(back.failure_policy, options.failure_policy);

        let text = std::fs::read_to_string(dir.path().join(LAUNCH_FILE)).unwrap();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["schema"], LAUNCH_SCHEMA);
        let keys: Vec<&str> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        for forbidden in ["argv", "args", "env"] {
            assert!(!keys.contains(&forbidden), "{keys:?}");
        }
    }

    fn parent(class: QueueClass) -> crate::broker::nested::ParentLease {
        crate::broker::nested::ParentLease::for_test(
            blut_types::sched::LeaseParentRef::new("lease-1", "parent-job", 2),
            class,
            Some("parent.slice".into()),
        )
    }

    #[test]
    fn the_scheduling_flags_fill_the_ticket_metadata_and_persist() {
        let dir = tempfile::tempdir().unwrap();
        let options = LaunchOptions::from_flags(
            &parse(&[
                "--priority",
                "-3",
                "--project",
                "p",
                "--supersede",
                "k",
                "--supersede-ref",
                "refs/heads/x",
                "--generation",
                "3",
                "--freezable",
                "--after",
                "J",
                "--after",
                "K",
                "--retain",
                "2d",
            ])
            .unwrap(),
        )
        .unwrap();
        let meta = &options.ticket_meta;
        assert_eq!(meta.priority, -3);
        assert_eq!(meta.project.as_deref(), Some("p"));
        assert_eq!(
            meta.supersede,
            Some(SupersedeTag::new("k", 3).with_ref_name("refs/heads/x"))
        );
        assert!(meta.freezable);
        assert_eq!(meta.after, ["J", "K"]);
        assert_eq!(options.retain, Some(Duration::from_secs(2 * 86_400)));
        options.persist(dir.path()).unwrap();
        let back = LaunchOptions::from_persisted(dir.path()).unwrap().unwrap();
        assert_eq!(&back.ticket_meta, meta);
        assert_eq!(back.retain, options.retain);

        // Without the flags launch.json is as it was.
        LaunchOptions::default().persist(dir.path()).unwrap();
        let text = std::fs::read_to_string(dir.path().join(LAUNCH_FILE)).unwrap();
        assert!(
            !text.contains("ticket") && !text.contains("retain"),
            "{text}"
        );
    }

    #[test]
    fn bad_scheduling_flags_are_usage_errors() {
        for args in [
            &["--priority", "9"][..],
            &["--priority", "-9"][..],
            &["--supersede-ref", "refs/heads/x"][..],
            &["--generation", "2"][..],
        ] {
            assert!(parse(args).is_err(), "{args:?}");
        }
        let err = LaunchOptions::from_flags(&parse(&["--retain", "soon"]).unwrap()).unwrap_err();
        assert!(err.to_string().contains("--retain soon"), "{err}");
    }

    #[test]
    fn freezable_is_refused_under_a_parent_lease() {
        let cfg = crate::config::broker::BrokerConfig::default();
        crate::broker::nested::with_test_parent(parent(QueueClass::Batch), || {
            let err =
                LaunchOptions::from_flags(&parse(&["--class", "batch", "--freezable"]).unwrap())
                    .unwrap()
                    .resolve_with(&cfg, none(), false)
                    .unwrap_err();
            assert_eq!(super::super::exit::exit_code_of(&err), 2);
            assert!(err.to_string().contains("nested"), "{err}");
        });
        let ok = LaunchOptions::from_flags(&parse(&["--class", "batch", "--freezable"]).unwrap())
            .unwrap()
            .resolve_with(&cfg, none(), false)
            .unwrap();
        assert!(ok.ticket_meta.freezable);
    }

    #[test]
    fn a_nested_launch_takes_its_parents_class_and_asks_only_for_pools() {
        let cfg = crate::config::broker::BrokerConfig::default();
        let needs: ResourceNeeds = "cpu=2,ram=1G,gpu=1,pool=licence".parse().unwrap();
        crate::broker::nested::with_test_parent(parent(QueueClass::Ci), || {
            let mut options = LaunchOptions::default().with_class(QueueClass::Batch);
            options.default_needs = Some(needs.clone());
            let nested = options.resolve_with(&cfg, none(), false).unwrap();
            assert_eq!(nested.class, Some(QueueClass::Ci));
            assert_eq!(nested.node_slice.as_deref(), Some("parent.slice"));
            assert_eq!(
                nested.default_needs,
                Some(ResourceNeeds::new().with_pool("licence", 1))
            );

            // An EX trial: top-level, so it keeps its class, needs and project.
            let mut trial = LaunchOptions::default()
                .with_class(QueueClass::Batch)
                .with_ticket_meta(
                    TicketMeta::new()
                        .with_project("p")
                        .with_priority(3)
                        .unwrap(),
                )
                .top_level();
            trial.default_needs = Some(needs.clone());
            let trial = trial.resolve_with(&cfg, none(), false).unwrap();
            assert_eq!(trial.class, Some(QueueClass::Batch));
            assert_eq!(trial.default_needs, Some(needs.clone()));
            assert_eq!(trial.node_slice, None);
            assert_eq!(trial.ticket_meta.project.as_deref(), Some("p"));
            assert_eq!(trial.ticket_meta.priority, 3);
        });
    }

    #[test]
    fn queue_default_needs_apply_only_when_the_launch_declares_none() {
        let cfg = broker("[queue.default_needs]\nbatch = \"cpu=1,ram=2G\"\n");
        let filled = LaunchOptions::default()
            .resolve_with(&cfg, none(), false)
            .unwrap();
        assert_eq!(
            filled.default_needs,
            Some(
                ResourceNeeds::new()
                    .with_cpu_millis(1000)
                    .with_ram_bytes(2 << 30)
            )
        );
        let declared = LaunchOptions::from_flags(&parse(&["--needs", "cpu=3"]).unwrap())
            .unwrap()
            .resolve_with(&cfg, none(), false)
            .unwrap();
        assert_eq!(
            declared.default_needs,
            Some(ResourceNeeds::new().with_cpu_millis(3000))
        );
        let ci = LaunchOptions::from_flags(&parse(&["--class", "ci"]).unwrap())
            .unwrap()
            .resolve_with(&cfg, none(), false)
            .unwrap();
        assert_eq!(ci.default_needs, None, "only the class it names");
    }

    #[test]
    fn every_policy_resolves_at_launch() {
        for name in blut_types::sched::QueuePolicyName::ALL {
            let cfg = broker(&format!("[queue]\npolicy = \"{name}\"\n"));
            LaunchOptions::default()
                .resolve_with(&cfg, none(), false)
                .unwrap_or_else(|e| panic!("{name}: {e:#}"));
        }
    }

    #[test]
    fn class_settings_reach_the_context() {
        let cfg = broker("[queue.class.batch]\ncpu_weight = 50\n");
        let options = LaunchOptions::default()
            .resolve_with(&cfg, none(), false)
            .unwrap();
        let ctx = options.apply(crate::framework::ExecCtx::new(std::path::PathBuf::from(
            "/tmp/x",
        )));
        assert_eq!(
            ctx.node_class_settings.and_then(|s| s.cpu_weight),
            Some(crate::config::broker::classes::CpuWeight::Weight(50))
        );
    }

    /// `git` in `dir`, which must succeed.
    fn git(dir: &Path, args: &[&str]) {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(["-c", "commit.gpgsign=false"])
            .args(args)
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_INDEX_FILE")
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {out:?}");
    }

    #[test]
    fn every_worktree_of_one_repo_without_a_remote_is_one_project() {
        if std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let mut projects = Vec::new();
        for name in ["a", "b"] {
            let repo = root.path().join(name).join("code");
            std::fs::create_dir_all(&repo).unwrap();
            git(&repo, &["init", "-q"]);
            git(
                &repo,
                &[
                    "-c",
                    "user.name=t",
                    "-c",
                    "user.email=t@t",
                    "commit",
                    "-q",
                    "--allow-empty",
                    "-m",
                    "x",
                ],
            );
            let worktree = root.path().join(format!("{name}-wt"));
            git(
                &repo,
                &["worktree", "add", "-q", worktree.to_str().unwrap()],
            );
            let main = project_of_repo(repo.to_str().unwrap()).unwrap();
            let other = project_of_repo(worktree.to_str().unwrap()).unwrap();
            assert_eq!(main, other, "worktrees of {name}");
            assert!(main.starts_with("local:"), "{main}");
            projects.push(main);
        }
        assert_ne!(projects[0], projects[1], "two checkouts at two paths");
        assert_eq!(
            project_of_repo("git@github.com:o/r.git").as_deref(),
            Some("github.com/o/r")
        );
    }
}
