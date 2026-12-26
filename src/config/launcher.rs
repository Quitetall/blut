// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! blut-owned `Launcher` abstraction: build the OS command that runs a
//! sweep job, optionally inside a resource-capped container.

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;
use std::time::Duration;

use crate::containment::{CapSpec, ContainedChild};
use crate::error::{Result, TrainError};

mod local;
mod ray;
mod slurm;
mod target;

pub use local::*;
pub use ray::*;
pub use slurm::*;
pub use target::*;

/// Which launcher produced a [`WrappedCommand`]. Lets a backend pick the right
/// liveness / OOM-peak handling for the placement mechanism: systemd's
/// `Memory peak:` stderr line + cgroup for `Local`, exit-code / `sacct` for
/// `Slurm`, the Ray job status for `Ray`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LauncherKind {
    Local,
    Slurm,
    Ray,
}

/// State of a remote job, as reported by the scheduler.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum JobState {
    /// Job is queued or running.
    Running,
    /// Job completed successfully.
    Succeeded,
    /// Job failed (non-zero exit, OOM, timeout, etc). The string carries
    /// the scheduler-reported reason (e.g. `"OutOfMemory"`, `"TIMEOUT"`).
    Failed(String),
    /// Job was cancelled by the user or the scheduler.
    Cancelled,
    /// State could not be determined from the scheduler's output.
    Unknown(String),
}

/// A handle to a running remote job. The runner calls [`poll`](Self::poll) in
/// a loop and [`stream`](Self::stream) to receive log lines for metric
/// parsing. Implementations are *synchronous* — no async runtime required — so
/// the runner can drive them from a plain thread alongside the blocking
/// orchestrator path.
pub trait RemoteJob: Send + Sync {
    /// The scheduler-assigned job ID (Slurm job-id, Ray submission-id, etc).
    fn id(&self) -> &str;

    /// Query the current job state. Called in a loop by the runner.
    fn poll(&self) -> Result<JobState>;

    /// Stream log lines to the provided sink. The sink receives each stdout
    /// line (the runner feeds it to `parse_step_update` for `BLUT_METRIC`
    /// extraction). This is a *blocking* call that returns when the job
    /// finishes or is cancelled.
    fn stream(&self, sink: &dyn Fn(&str)) -> Result<()>;

    /// Cancel the running job.
    fn cancel(&self) -> Result<()>;
}

/// Backend-AGNOSTIC launch spec: the program + argv + env a launcher prepends
/// around the inner command. A backend builds its OWN process from this — a
/// `std::process::Command` for simple spawns, or a `tokio::process::Command`
/// with `pre_exec`/piped-stdout for the async status-streaming + OOM-classify
/// path. So the launcher owns command CONSTRUCTION; the backend owns process
/// MANAGEMENT. This split is what lets the same launcher feed both the blocking
/// CLI path and the streaming trainer path without the trait knowing about
/// tokio or the broker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WrappedCommand {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub kind: LauncherKind,
}

/// Build the launch spec that runs a unit of work, optionally on a remote
/// scheduler. Implementors produce a [`WrappedCommand`]; the trait derives the
/// `std::process::Command` + spawn conveniences from it.
pub trait Launcher {
    /// The launcher prefix + env wrapping `inner` (program + args), under the
    /// named `unit`. The backend-agnostic core. The same as
    /// [`wrap_env`](Self::wrap_env) with no variables handed: a launcher
    /// that runs the job elsewhere hands it none of the caller's.
    fn wrap(&self, unit: &str, inner: &[String]) -> Result<WrappedCommand>;

    /// [`wrap`](Self::wrap) for a job the caller hands `env`: the variables
    /// it sets for the job, which come back first in
    /// [`WrappedCommand::env`] (the launcher's own follow and win), for the
    /// caller to set on the launcher's process. A launcher that runs the job
    /// on a cluster hands the job these and no other variable of the
    /// caller's that it can withhold (docs/EXPORT_BOUNDARY.md §4.4): Slurm
    /// exports `PATH`, `HOME` and these names only (`srun --export`), and
    /// starts the job in the BLUT job's directory (`BLUT_JOB_DIR` among
    /// them). Ray's client forwards no variable at all; a Ray job gets only
    /// its runtime environment. Setting a variable on the launcher's process
    /// without handing it here does not reach a cluster job.
    fn wrap_env(
        &self,
        unit: &str,
        inner: &[String],
        env: &[(String, String)],
    ) -> Result<WrappedCommand> {
        let mut wrapped = self.wrap(unit, inner)?;
        let own = std::mem::take(&mut wrapped.env);
        wrapped.env = env.to_vec();
        wrapped.env.extend(own);
        Ok(wrapped)
    }

    /// A `std::process::Command` from [`wrap`](Self::wrap), for callers that
    /// inspect/spawn directly. The async backends build a `tokio` command from
    /// `wrap` instead (so they can stream status + classify OOM per `kind`).
    fn build_command(&self, unit: &str, inner: &[String]) -> Result<Command> {
        self.build_command_env(unit, inner, &[])
    }

    /// [`build_command`](Self::build_command) from
    /// [`wrap_env`](Self::wrap_env): the variables `env` are set on the
    /// command, and a cluster job is handed them.
    fn build_command_env(
        &self,
        unit: &str,
        inner: &[String],
        env: &[(String, String)],
    ) -> Result<Command> {
        let w = self.wrap_env(unit, inner, env)?;
        let mut c = Command::new(&w.program);
        c.args(&w.args);
        for (k, v) in &w.env {
            c.env(k, v);
        }
        Ok(c)
    }

    /// Build and spawn, returning the child process handle.
    fn launch(&self, unit: &str, inner: &[String]) -> Result<std::process::Child> {
        let mut c = self.build_command(unit, inner)?;
        c.spawn()
            .map_err(|e| TrainError::other(format!("launch {unit}: {e}")))
    }

    /// How many units this launcher can place CONCURRENTLY — the device
    /// parallelism a multi-cell sweep / partition scheduler packs against
    /// (Phase G). Default `1` (serialize); `Local` probes the visible GPU
    /// count, `Slurm` reports its per-job `--gpus`. ALWAYS ≥ 1 so a scheduler
    /// can always make progress (a no-GPU box still runs one cell at a time).
    fn capacity(&self) -> usize {
        1
    }

    /// The ORDERED set of device indices a multi-cell scheduler spreads cells
    /// across (Phase G). Default `0..capacity`; `LocalSystemd` honors
    /// `$BLUT_SCHED_DEVICES` to target a SUBSET (e.g. reserve some GPUs for
    /// other work). Backfill concurrency is `device_set().len()`, and cell `i`
    /// is pinned to `device_set()[i % len]`. Always ≥ 1 entry.
    fn device_set(&self) -> Vec<usize> {
        (0..self.capacity().max(1)).collect()
    }
}

/// Parse `$BLUT_SCHED_DEVICES` (comma-separated device indices → deduped,
/// first-seen order preserved) into a device set. `Err` on a non-numeric
/// token; an all-blank value is an error (unset means "all"). Indices are
/// NOT range-checked against the GPU count — targeting a subset (or a
/// specific physical GPU) is the whole point.
pub fn parse_sched_devices(s: &str) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::new();
    for tok in s.split(',').map(|t| t.trim()).filter(|t| !t.is_empty()) {
        let idx: usize = tok.parse().map_err(|_| {
            TrainError::other(format!(
                "BLUT_SCHED_DEVICES: '{tok}' is not a non-negative device index"
            ))
        })?;
        if !out.contains(&idx) {
            out.push(idx); // dedup, preserve first-seen order
        }
    }
    if out.is_empty() {
        return Err(TrainError::other(
            "BLUT_SCHED_DEVICES is set but holds no valid device indices",
        ));
    }
    Ok(out)
}

/// The scheduler device set: `$BLUT_SCHED_DEVICES` if set + valid, else
/// `0..capacity`. A malformed override falls back to `0..capacity` with a
/// warning (never panics a scheduler launch).
pub fn sched_device_set(capacity: usize) -> Vec<usize> {
    match std::env::var("BLUT_SCHED_DEVICES") {
        Ok(s) => parse_sched_devices(&s).unwrap_or_else(|e| {
            tracing::warn!("{e}; falling back to 0..{capacity}");
            (0..capacity.max(1)).collect()
        }),
        Err(_) => (0..capacity.max(1)).collect(),
    }
}

/// The number of GPUs VISIBLE to this process: `CUDA_VISIBLE_DEVICES` when set
/// (the authoritative visible set — empty string ⇒ no GPUs), else an
/// `nvidia-smi -L` probe, else 1 (assume the common single-device dev box when
/// we can't tell). Clamped to ≥ 1 for the scheduler-capacity use.
pub fn local_gpu_count() -> usize {
    if let Ok(v) = std::env::var("CUDA_VISIBLE_DEVICES") {
        // A device is each non-empty, comma-separated entry. "" ⇒ 0 GPUs.
        let n = v.split(',').filter(|s| !s.trim().is_empty()).count();
        return n.max(1); // ≥1: even with no GPU, a scheduler runs one cell.
    }
    // GPU discovery now goes through the single consolidated one-shot probe
    // (ADR 0087) — no separate `nvidia-smi -L` here. Honors BLUT_GPU_INVENTORY.
    crate::broker::gpu::GpuInventory::probe().len().max(1)
}

#[cfg(test)]
mod tests;
