// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The check of an arm before its first trial: static checks, then a short
//! capped run (docs/EXPERIMENTS.md, D19).
//!
//! It measures and never judges. No type here holds a score, so a preflight
//! cannot be used to peek at a result and costs no look.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// How bad a finding is.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FindingLevel {
    /// It stops a submit.
    Error,
    /// It is worth fixing.
    Warn,
    /// It is worth knowing.
    Note,
}

/// One thing a check or a run found.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Finding {
    /// A stable dotted id, such as `run.cuda_oom`. Programs match this; the
    /// texts are for people.
    pub code: String,
    /// How bad it is.
    pub level: FindingLevel,
    /// One plain sentence.
    pub title: String,
    /// More, such as a line of a traceback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    /// What to do about it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix: Option<String>,
}

impl Finding {
    /// Finding `code`, in words `title`.
    pub fn new(code: impl Into<String>, level: FindingLevel, title: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            level,
            title: title.into(),
            detail: None,
            fix: None,
        }
    }
}

builders!(Finding {
    with_detail(detail: Option<String>),
    with_fix(fix: Option<String>),
});

/// What a run used and how fast it went.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Measured {
    /// Peak GPU memory of the run's own processes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_peak_mib: Option<u64>,
    /// Peak host memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_peak_mib: Option<u64>,
    /// Time from the start to the first training step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_step_ms: Option<u64>,
    /// Median time per step after that.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_ms_p50: Option<f64>,
    /// Steps that were reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps_seen: Option<u64>,
    /// Mean GPU use, in percent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_util_mean: Option<f64>,
    /// Running time.
    pub wall_ms: u64,
}

impl Measured {
    /// A run of `wall_ms`.
    pub fn new(wall_ms: u64) -> Self {
        Self {
            wall_ms,
            ..Self::default()
        }
    }
}

builders!(Measured {
    with_vram_peak_mib(vram_peak_mib: Option<u64>),
    with_ram_peak_mib(ram_peak_mib: Option<u64>),
    with_first_step_ms(first_step_ms: Option<u64>),
    with_step_ms_p50(step_ms_p50: Option<f64>),
    with_steps_seen(steps_seen: Option<u64>),
    with_gpu_util_mean(gpu_util_mean: Option<f64>),
});

/// How long the real training run should take.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrainEstimate {
    /// The estimate.
    pub wall_ms: u64,
    /// The steps it is for.
    pub steps: u64,
    /// How it was made, in words.
    pub basis: String,
}

impl TrainEstimate {
    /// `steps` steps in `wall_ms`, by `basis`.
    pub fn new(wall_ms: u64, steps: u64, basis: impl Into<String>) -> Self {
        Self {
            wall_ms,
            steps,
            basis: basis.into(),
        }
    }
}

/// How a preflight ended. Only [`Failed`](Self::Failed) stops a submit.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PreflightOutcome {
    /// Everything ran: training, saving, loading and scoring.
    Passed,
    /// What ran was fine.
    Partial {
        /// What was not reached.
        unchecked: Vec<String>,
    },
    /// An error was seen.
    Failed,
    /// It did not run.
    Skipped {
        /// Why.
        reason: String,
    },
}

/// One preflight of an arm. It is reused for the same config, suite and host.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PreflightRecord {
    /// The arm.
    pub arm: String,
    /// The config that was checked.
    pub config_fingerprint: String,
    /// The suite it was checked with.
    pub suite_hash: String,
    /// How it ended.
    pub outcome: PreflightOutcome,
    /// What it found.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub findings: Vec<Finding>,
    /// What the smoke run used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured: Option<Measured>,
    /// How long training should take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimate: Option<TrainEstimate>,
    /// The GPU memory need it filled in, when nobody declared one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_mib_filled: Option<u64>,
    /// Its jobs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub job_ids: Vec<String>,
    /// Where it ran.
    pub host: String,
    /// GPU time it used.
    pub gpu_ms: u64,
}

impl PreflightRecord {
    /// The check of `arm` on `host`, which ended as `outcome`.
    pub fn new(
        arm: impl Into<String>,
        config_fingerprint: impl Into<String>,
        suite_hash: impl Into<String>,
        host: impl Into<String>,
        outcome: PreflightOutcome,
    ) -> Self {
        Self {
            arm: arm.into(),
            config_fingerprint: config_fingerprint.into(),
            suite_hash: suite_hash.into(),
            outcome,
            findings: Vec::new(),
            measured: None,
            estimate: None,
            vram_mib_filled: None,
            job_ids: Vec::new(),
            host: host.into(),
            gpu_ms: 0,
        }
    }
}

builders!(PreflightRecord {
    with_findings(findings: Vec<Finding>),
    with_measured(measured: Option<Measured>),
    with_estimate(estimate: Option<TrainEstimate>),
    with_vram_mib_filled(vram_mib_filled: Option<u64>),
    with_job_ids(job_ids: Vec<String>),
    with_gpu_ms(gpu_ms: u64),
});
