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
}

/// A control policy to launch with. `ControlPolicy` promises neither `Debug`
/// nor `Clone`, and [`LaunchOptions`] has both.
#[allow(dead_code)] // read by EX-launch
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
    #[allow(dead_code)] // read by EX-launch
    pub(crate) preset_job_id: Option<String>,
    /// Watches the run and may stop a branch of it.
    #[allow(dead_code)] // read by EX-launch
    pub(crate) control: Option<ControlSlot>,
    /// How long the whole plan may take, waiting included.
    #[allow(dead_code)] // read by EX-launch
    pub(crate) deadline: Option<Duration>,
    /// Which experiment, trial and attempt the run is.
    #[allow(dead_code)] // read by EX-launch, EX-runrec
    pub(crate) run_facts: Option<RunFacts>,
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
}

fn parse_class(text: &str) -> Result<QueueClass> {
    text.parse::<QueueClass>()
        .map_err(|e| anyhow!("--class {text}: {e}"))
}

fn parse_wait(text: &str) -> Result<Duration> {
    if text.trim() == "0" {
        return Ok(Duration::ZERO);
    }
    crate::human_duration::parse(text).map_err(|e| anyhow!("--wait {text}: {e}"))
}

/// How long a node of `class` waits for host admission when `--wait` is not
/// given: unlimited for interactive work, 6 h for ci and batch.
fn default_wait(class: QueueClass) -> Option<Duration> {
    match class {
        QueueClass::Interactive => None,
        _ => Some(Duration::from_secs(6 * 3600)),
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
            ..Self::default()
        })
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

    /// Set the queue class.
    pub(crate) fn with_class(mut self, class: QueueClass) -> Self {
        self.class = Some(class);
        self
    }

    /// Give the job this id.
    #[allow(dead_code)] // read by EX-driver
    pub(crate) fn with_preset_job_id(mut self, job_id: impl Into<String>) -> Self {
        self.preset_job_id = Some(job_id.into());
        self
    }

    /// Let `policy` watch the run and stop a branch of it.
    #[allow(dead_code)] // read by EX-driver
    pub(crate) fn with_control(mut self, policy: Arc<dyn ControlPolicy>) -> Self {
        self.control = Some(ControlSlot(policy));
        self
    }

    /// Bound the whole plan, waiting included.
    #[allow(dead_code)] // read by EX-driver
    pub(crate) fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Say which experiment, trial and attempt the run is.
    #[allow(dead_code)] // read by EX-driver, EX-runrec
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
        ctx
    }

    fn to_persisted(&self) -> PersistedLaunch {
        PersistedLaunch {
            schema: LAUNCH_SCHEMA.to_string(),
            class: self.class,
            default_needs: self.default_needs.clone(),
            pools: self.pools.clone(),
            wait_secs: self.wait.map(|wait| wait.as_secs_f64()),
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
            wait: record
                .wait_secs
                .map(Duration::try_from_secs_f64)
                .transpose()
                .map_err(|e| anyhow!("launch record wait: {e}"))?,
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
}
