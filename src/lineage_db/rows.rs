// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The rows the lineage index stores and returns.

use super::*;

/// One run's provenance row.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunRow {
    pub job_id: String,
    pub recipe: String,
    pub config_fingerprint: Option<String>,
    pub git_sha: Option<String>,
    pub started_unix: Option<i64>,
    pub ended_unix: Option<i64>,
    pub outcome: Option<String>,
    pub host: Option<String>,
    pub gpu_name: Option<String>,
    pub ram_gib: Option<i64>,
    pub vram_mib: Option<i64>,
    /// ADR 0096 owning tenant (`project[/domain]`). Empty ⇒ recorded as
    /// `default` (the flat namespace). A `clinical`/`restricted` tenant is
    /// fail-closed excluded from any export (ADR 0061/0099).
    #[serde(default)]
    pub tenant: String,
    /// Explicit experiment/campaign name. Legacy rows fall back to `recipe`.
    #[serde(default)]
    pub experiment: Option<String>,
    /// Canonical recipe args JSON. Missing on legacy/imported runs.
    #[serde(default)]
    pub args_json: Option<String>,
}

/// Latest indexed materialization for one partition cell (ADR 0101). The
/// append-only `<recipe>~<set>.status.jsonl` plus the referenced job remain the
/// canonical record; this row is the query-optimized projection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionStatusRow {
    pub tenant: String,
    pub recipe: String,
    pub partition_set: String,
    pub partition_key: String,
    pub job_id: String,
    pub outcome: String,
    pub resolved_args_json: String,
    pub input_fingerprint: String,
    pub recorded_unix: i64,
}

/// FRESHNESS verdict for a run's code (Phase G): was this output built by a
/// different engine commit than the running binary? `Stale` means a re-run
/// would re-execute (the cache key includes the build commit); `Unknown`
/// means the run records no build commit, or either binary was built
/// without git (not stale — just unverifiable). `git_sha`, `built_sha` and
/// `head` hold engine build commits.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "freshness", rename_all = "snake_case")]
pub enum CodeFreshness {
    Fresh { git_sha: String },
    Stale { built_sha: String, head: String },
    Unknown,
}

/// A build commit that identifies code: `build.rs` stamps `unknown` when the
/// engine is built without git (a crates.io source, a tarball).
pub(super) fn is_known_build(hash: &str) -> bool {
    !hash.is_empty() && hash != "unknown"
}

/// Pure freshness verdict (testable without a real build): compare a run's
/// recorded build commit against the running binary's.
pub(super) fn freshness_verdict(recorded: Option<String>, head: Option<String>) -> CodeFreshness {
    match (recorded, head) {
        (Some(r), Some(h)) if r == h => CodeFreshness::Fresh { git_sha: r },
        (Some(r), Some(h)) => CodeFreshness::Stale {
            built_sha: r,
            head: h,
        },
        // No recorded SHA, or no git HEAD to compare against.
        _ => CodeFreshness::Unknown,
    }
}

impl CodeFreshness {
    pub fn tag(&self) -> &'static str {
        match self {
            CodeFreshness::Fresh { .. } => "FRESH",
            CodeFreshness::Stale { .. } => "STALE",
            CodeFreshness::Unknown => "UNKNOWN",
        }
    }
    pub fn is_stale(&self) -> bool {
        matches!(self, CodeFreshness::Stale { .. })
    }
}

/// One materialized artifact (a stage output), located by content hash.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRow {
    pub job_id: String,
    pub stage_idx: i64,
    pub stage_name: String,
    pub content_hash: String,
    pub kind: String,
    pub schema_ver: i64,
    pub sidecar_path: Option<String>,
    pub produced_unix: Option<i64>,
}

/// One stage's input→output content-hash edge (the lineage graph).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EdgeRow {
    pub job_id: String,
    pub to_idx: i64,
    pub input_hash: String,
    pub output_hash: String,
}

/// One metric sample (E1). `step = -1` marks the per-(job,node) FINAL value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricRow {
    pub job_id: String,
    pub node_idx: i64,
    pub step: i64,
    pub metric: String,
    pub value: f64,
    pub wall_unix: Option<i64>,
    /// Drawn from a line that said it carries restricted data, or from a
    /// track record written before the engine kept that mark
    /// (docs/EXPORT_BOUNDARY.md §9). Local views show it; no export reads it
    /// ([`LineageDb::open_final_metrics`](crate::lineage_db::LineageDb::open_final_metrics)).
    /// A row read without the field is restricted (fail closed).
    #[serde(default = "restricted_unless_said")]
    pub restricted: bool,
}

/// A metric row's `restricted` when it has none.
fn restricted_unless_said() -> bool {
    true
}

/// One parameter of a job (EX-track-store), from its track file.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParamRow {
    pub job_id: String,
    /// The node; `-1` for the whole job.
    pub node_idx: i64,
    /// Its dotted name.
    pub key: String,
    /// Its value, as JSON.
    pub value: String,
    /// Who recorded it: `engine`, `trainer` or `sdk`.
    pub origin: String,
    /// The node's stage, when the record names it.
    pub stage: Option<String>,
}

impl ParamRow {
    /// Parameter `key` = `value` (JSON) of node `node_idx` of `job_id`,
    /// recorded by `origin`.
    pub fn new(
        job_id: impl Into<String>,
        node_idx: i64,
        key: impl Into<String>,
        value: impl Into<String>,
        origin: impl Into<String>,
    ) -> Self {
        Self {
            job_id: job_id.into(),
            node_idx,
            key: key.into(),
            value: value.into(),
            origin: origin.into(),
            stage: None,
        }
    }

    /// The node's stage.
    pub fn with_stage(mut self, stage: Option<String>) -> Self {
        self.stage = stage;
        self
    }
}

/// One system/GPU gauge sample (E2). `gpu_util` is the first-class saturation
/// signal.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GaugeRow {
    pub job_id: String,
    pub node_idx: i64,
    pub wall_unix: i64,
    pub gpu_util: Option<f64>,
    pub gpu_mem_mib: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    pub gpu_power_w: Option<f64>,
    pub host_ram_mib: Option<f64>,
    pub host_disk_free_mib: Option<f64>,
}

/// The first-class GPU-saturation summary for a run (owner directive): the mean
/// utilization over its samples + the fraction of samples below the
/// "wasted" floor. `gpu_wasted ≈ 0` is the optimization target.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct GpuSaturation {
    pub samples: usize,
    /// Mean `gpu_util` (%) over the run's gauge samples.
    pub saturation: f64,
    /// Fraction of samples with `gpu_util` below the floor — wasted GPU.
    pub wasted: f64,
}

/// One hop of an upstream trace: the artifact + the run that produced it.
#[derive(Clone, Debug, Serialize)]
pub struct TraceStep {
    pub artifact: ArtifactRow,
    pub run: Option<RunRow>,
}
