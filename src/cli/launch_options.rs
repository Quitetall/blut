// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! General-runner launch options (docs/GENERAL_RUNNER.md): the hidden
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
use crate::framework::plan_spec::PlanSpec;

/// The schema tag of `launch.json`.
pub(crate) const LAUNCH_SCHEMA: &str = "blut.launch/v1";
/// The file name of the launch record in a job directory.
pub(crate) const LAUNCH_FILE: &str = "launch.json";

/// The general runner's launch flags. Hidden until the runner ships.
#[derive(clap::Args, Debug, Clone, Default)]
pub struct LaunchFlags {
    /// Default host needs of every node that declares none, e.g.
    /// `cpu=2,ram=4G,gpu=1,vram=10G,pool=licence`.
    #[arg(long, hide = true, value_name = "SPEC")]
    pub needs: Option<String>,
    /// Queue class: interactive, ci or batch.
    #[arg(long, hide = true, value_name = "CLASS")]
    pub class: Option<String>,
    /// A named pool the job draws a slot from (repeatable).
    #[arg(long = "pool", hide = true, value_name = "NAME")]
    pub pools: Vec<String>,
    /// How long a node may wait for host admission: `0` tries once, else a
    /// duration such as `90s` or `2h`.
    #[arg(long, hide = true, value_name = "DURATION")]
    pub wait: Option<String>,
    /// Keep running every node that does not depend on a failed one.
    #[arg(long, hide = true, conflicts_with = "fail_fast")]
    pub keep_going: bool,
    /// Stop the plan at the first failed node (the default).
    #[arg(long, hide = true)]
    pub fail_fast: bool,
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

    /// Add what the host's `broker.toml` configures: its admission layers,
    /// whether the ledger takes over GPU exclusivity, and the class's slice.
    /// With no `broker.toml` nothing changes.
    pub(crate) fn resolve(mut self) -> Result<Self> {
        let configured = crate::broker::host_admission::configured()
            .map_err(|e| anyhow!("host admission: {e}"))?;
        self.host_admission = configured.admission;
        self.gpu_via_ledger = configured.ledger_active;
        let cfg = crate::config::broker::load().map_err(|e| anyhow!("{e}"))?;
        self.node_slice =
            crate::config::broker::pools::slice_for(&cfg, self.class.unwrap_or_default());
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
