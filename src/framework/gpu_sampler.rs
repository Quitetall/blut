// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Live GPU-saturation sampler (E2 — owner directive: "GPU must run
//! close to maximum, never wasted — and this must be MEASURED, not
//! assumed").
//!
//! While a GPU stage runs, a background task polls `nvidia-smi` and emits one
//! `StageStep{kind:"gpu_gauge"}` event per sample through the [`StatusHub`]
//! broadcast: every [`FAST_INTERVAL`] for the first [`FAST_WINDOW`], so a short
//! preflight sees its peak, then every [`SAMPLE_INTERVAL`]. The status writer
//! lands those in `status.jsonl`; at run-end
//! [`fold_gauges`](crate::framework::lineage::fold_gauges) ingests them
//! into the `gauges` table, where `gpu_saturation` / `gpu_wasted` are
//! derived (see [`LineageDb::gpu_saturation`](crate::lineage_db::LineageDb::gpu_saturation)).
//!
//! A node granted devices is sampled on those (`nvidia-smi -i`): the
//! `gpu_util`, `gpu_mem_mib`, `gpu_temp_c` and `gpu_power_w` of a sample are
//! the first granted device's, as they were the first listed device's before.
//! `run_mem_mib` is the GPU memory of the run itself on its devices: the memory
//! of the processes that were not on them when the sampler started (see
//! [`RunMemory`]).
//!
//! When utilization stays below [`STARVED_UTIL_PCT`] for
//! [`STARVED_CONSECUTIVE`] consecutive samples spanning at least
//! `STARVED_CONSECUTIVE × SAMPLE_INTERVAL`, the sampler emits a
//! one-shot `kind:"gpu_starved"` sentinel, so the known decode-bound,
//! GPU-starved training failure mode is LOUD and immediate instead of a
//! silent waste.
//!
//! Best-effort and side-effect-free on the run: a missing / failing
//! `nvidia-smi` simply yields no samples, and the poll cadence is
//! independent of the trainer's own epoch events.

use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::json;

use crate::framework::status::{StageEvent, StatusHub};

/// Poll cadence after [`FAST_WINDOW`]. 2 s keeps overhead negligible (one
/// short-lived subprocess every 2 s) while still resolving multi-second
/// starvation windows — finer than that buys nothing for a GPU that holds
/// util for whole epochs.
pub const SAMPLE_INTERVAL: Duration = Duration::from_secs(2);

/// Poll cadence for the first [`FAST_WINDOW`] of a node, so a run of a few
/// seconds (a preflight) still shows its peak memory.
pub const FAST_INTERVAL: Duration = Duration::from_millis(500);

/// How long a node is sampled every [`FAST_INTERVAL`].
pub const FAST_WINDOW: Duration = Duration::from_secs(30);

/// Below this GPU-utilization %, a sample counts as "wasted". This is
/// also the conventional floor `blut`'s GPU-saturation surfaces pass to
/// [`gpu_saturation`](crate::lineage_db::LineageDb::gpu_saturation) for
/// the `gpu_wasted` fraction.
pub const STARVED_UTIL_PCT: f64 = 25.0;

/// Consecutive sub-floor samples before the one-shot starvation sentinel
/// fires, and the streak must also span `STARVED_CONSECUTIVE ×
/// SAMPLE_INTERVAL` (≈ 10 s), so the faster first samples do not make it
/// fire sooner. Re-arms once util recovers above the floor.
pub const STARVED_CONSECUTIVE: u32 = 5;

/// The program the sampler runs.
pub const NVIDIA_SMI: &str = "nvidia-smi";

// Static invariants (checked at compile time): the "wasted" floor is a
// real sub-saturation threshold, so a fully-utilized GPU is never
// flagged starved, and the sentinel needs at least one sub-floor sample.
const _: () = assert!(STARVED_UTIL_PCT > 0.0 && STARVED_UTIL_PCT < 100.0);
const _: () = assert!(STARVED_CONSECUTIVE >= 1);

/// The time between a sample and the next, `elapsed` after the sampler
/// started.
pub fn interval_at(elapsed: Duration) -> Duration {
    if elapsed < FAST_WINDOW {
        FAST_INTERVAL
    } else {
        SAMPLE_INTERVAL
    }
}

/// One `nvidia-smi` reading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuSample {
    /// SM utilization, percent.
    pub util: f64,
    /// Device memory in use, MiB.
    pub mem_mib: f64,
    /// Core temperature, °C.
    pub temp_c: f64,
    /// Board power draw, W (0.0 if the device reports `[N/A]`).
    pub power_w: f64,
}

/// One `nvidia-smi` call for all four fields at once (one subprocess per
/// tick, not one per field). `None` when nvidia-smi is absent, exits
/// non-zero, or the row doesn't parse — the caller treats that as "no
/// sample this tick" and keeps polling.
///
/// The first device `nvidia-smi` lists; [`sample_devices`] reads the ones a
/// node was granted.
pub fn sample_gpu() -> Option<GpuSample> {
    sample_devices(OsStr::new(NVIDIA_SMI), &[])?
        .into_iter()
        .next()
}

/// One reading of each of `devices` (by `nvidia-smi` index), in the order
/// `program` lists them; every device when `devices` is empty. `None` when
/// the program fails or a row does not parse.
pub fn sample_devices(program: &OsStr, devices: &[usize]) -> Option<Vec<GpuSample>> {
    let mut args = vec![
        "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw".to_string(),
        "--format=csv,noheader,nounits".to_string(),
    ];
    args.extend(device_args(devices));
    let text = run(program, &args)?;
    let samples = text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(parse_sample)
        .collect::<Option<Vec<_>>>()?;
    (!samples.is_empty()).then_some(samples)
}

/// One process on a GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeApp {
    /// Its pid, as `nvidia-smi` sees it.
    pub pid: u32,
    /// Its device memory, MiB. `None` when the device reports `[N/A]`.
    pub used_mib: Option<u64>,
}

/// The processes on `devices` (every device when empty). `None` when the
/// program fails; an empty list when there are none.
pub fn compute_apps(program: &OsStr, devices: &[usize]) -> Option<Vec<ComputeApp>> {
    let mut args = vec![
        "--query-compute-apps=pid,used_memory".to_string(),
        "--format=csv,noheader,nounits".to_string(),
    ];
    args.extend(device_args(devices));
    let text = run(program, &args)?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(parse_app)
        .collect()
}

/// `-i 0,2` for `devices`, nothing for none.
fn device_args(devices: &[usize]) -> Vec<String> {
    if devices.is_empty() {
        return Vec::new();
    }
    let list = devices
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    vec!["-i".to_string(), list]
}

/// `program args`'s stdout, `None` when it cannot run or exits non-zero.
fn run(program: &OsStr, args: &[String]) -> Option<String> {
    let out = std::process::Command::new(program)
        .args(args)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Parse one CSV row (`util, mem.used, temp, power.draw`). Split out so
/// the field handling — including the `[N/A]` power reading some GPUs
/// emit — is unit-testable without an nvidia-smi on the box.
fn parse_sample(line: &str) -> Option<GpuSample> {
    let mut it = line.split(',').map(|f| f.trim());
    let util = it.next()?.parse().ok()?;
    let mem_mib = it.next()?.parse().ok()?;
    let temp_c = it.next()?.parse().ok()?;
    // `power.draw` reads "[N/A]" on some GPUs / VMs — tolerate it as 0.0
    // rather than dropping the whole (otherwise-useful) sample.
    let power_w = it.next().and_then(|p| p.parse().ok()).unwrap_or(0.0);
    Some(GpuSample {
        util,
        mem_mib,
        temp_c,
        power_w,
    })
}

/// Parse one `pid, used_memory` row. `[N/A]` memory is `None`.
fn parse_app(line: &str) -> Option<ComputeApp> {
    let mut it = line.split(',').map(str::trim);
    let pid = it.next()?.parse().ok()?;
    let used_mib = it.next().and_then(|m| m.parse().ok());
    Some(ComputeApp { pid, used_mib })
}

/// The GPU memory of one run, from what was on its devices when it started.
///
/// A later sample adds up the memory of the processes that were not there at
/// the start. When one of them reports `[N/A]`, or the process list cannot be
/// read, it is the devices' memory now minus at the start instead.
#[derive(Clone, Debug, PartialEq)]
pub struct RunMemory {
    before: BTreeSet<u32>,
    device_mib_before: f64,
}

impl RunMemory {
    /// What was on the devices at the start: `apps` (`None` when unknown) and
    /// their memory in use, `device_mib`.
    pub fn at_start(apps: Option<&[ComputeApp]>, device_mib: f64) -> Self {
        Self {
            before: apps.unwrap_or_default().iter().map(|app| app.pid).collect(),
            device_mib_before: device_mib,
        }
    }

    /// The run's memory, MiB, now that `apps` are on the devices and they use
    /// `device_mib`.
    pub fn now(&self, apps: Option<&[ComputeApp]>, device_mib: f64) -> f64 {
        let difference = (device_mib - self.device_mib_before).max(0.0);
        let Some(apps) = apps else {
            return difference;
        };
        let mut sum = 0u64;
        for app in apps.iter().filter(|app| !self.before.contains(&app.pid)) {
            match app.used_mib {
                Some(mib) => sum += mib,
                None => return difference,
            }
        }
        sum as f64
    }
}

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Handle to a running sampler. Call [`stop`](GpuSamplerHandle::stop) at
/// the end of the run window. NOTE: a bare `drop` only *detaches* the
/// task (tokio semantics) — it keeps sampling until process exit — so
/// always `stop()` it. `run_node` does this on every exit path.
pub struct GpuSamplerHandle {
    task: tokio::task::JoinHandle<()>,
}

impl GpuSamplerHandle {
    /// Stop the sampler and await its teardown (idempotent). `abort()`
    /// cancels the task at its next await point; because the blocking
    /// `nvidia-smi` probe runs on a `spawn_blocking` thread (awaited),
    /// an abort during an in-flight probe DETACHES that probe (it
    /// finishes on the blocking pool, unobserved) and returns promptly —
    /// a hung nvidia-smi can never wedge `stop()` and, through it, the
    /// GPU permit. Aborting mid-loop cannot corrupt `status.jsonl`: every
    /// emitted event is a fully-serialized line.
    pub async fn stop(self) {
        self.task.abort();
        let _ = self.task.await;
    }
}

/// Spawn the periodic GPU sampler for one node. Emits `gpu_gauge`
/// samples (and at most one `gpu_starved` sentinel per starvation
/// episode) via `status` until [`stop`](GpuSamplerHandle::stop)ped.
///
/// The first sample is taken AFTER one [`FAST_INTERVAL`]; what is on the
/// device before that is the start [`RunMemory`] is measured from.
pub fn spawn_gpu_sampler(
    status: Arc<StatusHub>,
    node_idx: u32,
    stage_name: String,
) -> GpuSamplerHandle {
    spawn_gpu_sampler_on(status, node_idx, stage_name, Vec::new())
}

/// [`spawn_gpu_sampler`] for a node that holds `devices`, by `nvidia-smi`
/// index. Empty means they are not known: every device is read and the first
/// one's values are reported.
pub fn spawn_gpu_sampler_on(
    status: Arc<StatusHub>,
    node_idx: u32,
    stage_name: String,
    devices: Vec<usize>,
) -> GpuSamplerHandle {
    spawn_gpu_sampler_with(status, node_idx, stage_name, devices, NVIDIA_SMI.into())
}

/// [`spawn_gpu_sampler_on`] with `program` in place of `nvidia-smi`.
pub fn spawn_gpu_sampler_with(
    status: Arc<StatusHub>,
    node_idx: u32,
    stage_name: String,
    devices: Vec<usize>,
    program: OsString,
) -> GpuSamplerHandle {
    let task = tokio::spawn(async move {
        let started = Instant::now();
        let probe = {
            let program = program.clone();
            let devices = devices.clone();
            move || {
                let samples = sample_devices(&program, &devices);
                let apps = compute_apps(&program, &devices);
                (samples, apps)
            }
        };
        // What is on the devices before the run puts anything there.
        let memory = match tokio::task::spawn_blocking(probe.clone()).await {
            Ok((samples, apps)) => {
                let device_mib = samples.as_deref().map_or(0.0, total_mem);
                RunMemory::at_start(apps.as_deref(), device_mib)
            }
            Err(_) => RunMemory::at_start(None, 0.0),
        };
        let mut low_streak: u32 = 0;
        let mut low_for = Duration::ZERO;
        let mut starved_fired = false;
        loop {
            let interval = interval_at(started.elapsed());
            tokio::time::sleep(interval).await;
            // Run the blocking nvidia-smi off the async worker pool. A
            // hung probe then strands a blocking thread, NOT a runtime
            // worker — and an `abort()` during the probe detaches it so
            // `stop()` returns promptly (no GPU-permit deadlock).
            let (samples, apps) = match tokio::task::spawn_blocking(probe.clone()).await {
                Ok(s) => s,
                Err(_) => continue, // probe task cancelled/panicked → skip tick
            };
            let Some(samples) = samples else {
                continue;
            };
            let s = samples[0];
            let run_mem = memory.now(apps.as_deref(), total_mem(&samples));
            let wall = now_unix();
            status.emit(StageEvent::StageStep {
                node_idx,
                stage_name: stage_name.clone(),
                update: json!({
                    "kind": "gpu_gauge",
                    "wall_unix": wall,
                    "gpu_util": s.util,
                    "gpu_mem_mib": s.mem_mib,
                    "gpu_temp_c": s.temp_c,
                    "gpu_power_w": s.power_w,
                    "run_mem_mib": run_mem,
                }),
            });
            // Starvation sentinel: one loud event per sustained sub-floor
            // episode (not per-sample spam), so a decode-bound run that
            // starves the GPU surfaces immediately in the Log pane /
            // status.jsonl. Re-arm only after util recovers.
            if s.util < STARVED_UTIL_PCT {
                low_streak += 1;
                low_for += interval;
                let sustained = low_streak >= STARVED_CONSECUTIVE
                    && low_for >= SAMPLE_INTERVAL * STARVED_CONSECUTIVE;
                if sustained && !starved_fired {
                    starved_fired = true;
                    status.emit(StageEvent::StageStep {
                        node_idx,
                        stage_name: stage_name.clone(),
                        update: json!({
                            "kind": "gpu_starved",
                            "wall_unix": wall,
                            "gpu_util": s.util,
                            "samples_below": low_streak,
                            "floor_pct": STARVED_UTIL_PCT,
                        }),
                    });
                }
            } else {
                low_streak = 0;
                low_for = Duration::ZERO;
                starved_fired = false;
            }
        }
    });
    GpuSamplerHandle { task }
}

/// The memory in use on all of `samples`' devices, MiB.
fn total_mem(samples: &[GpuSample]) -> f64 {
    samples.iter().map(|s| s.mem_mib).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_well_formed_row() {
        let s = parse_sample("97, 18432, 71, 312.50").unwrap();
        assert_eq!(s.util, 97.0);
        assert_eq!(s.mem_mib, 18432.0);
        assert_eq!(s.temp_c, 71.0);
        assert_eq!(s.power_w, 312.50);
    }

    #[test]
    fn tolerates_na_power_draw() {
        // Some GPUs / VMs report power.draw as "[N/A]" — the sample is
        // still useful for util/mem/temp, so we keep it with power 0.0.
        let s = parse_sample("3, 512, 40, [N/A]").unwrap();
        assert_eq!(s.util, 3.0);
        assert_eq!(s.power_w, 0.0);
    }

    #[test]
    fn rejects_short_or_garbage_rows() {
        assert!(parse_sample("").is_none());
        assert!(parse_sample("not,a,number").is_none());
        // Missing temp+power → too short (util+mem only).
        assert!(parse_sample("50, 1024").is_none());
    }
}

#[cfg(test)]
mod run_memory_tests {
    use super::*;

    const fn app(pid: u32, used_mib: Option<u64>) -> ComputeApp {
        ComputeApp { pid, used_mib }
    }

    #[test]
    fn the_first_half_minute_is_sampled_faster() {
        assert_eq!(interval_at(Duration::ZERO), FAST_INTERVAL);
        assert_eq!(interval_at(Duration::from_secs(29)), FAST_INTERVAL);
        assert_eq!(interval_at(FAST_WINDOW), SAMPLE_INTERVAL);
    }

    #[test]
    fn parses_compute_apps_with_na_memory() {
        assert_eq!(parse_app("4242, 704"), Some(app(4242, Some(704))));
        assert_eq!(parse_app("4242, [N/A]"), Some(app(4242, None)));
        assert_eq!(parse_app("x, 1"), None);
        assert_eq!(device_args(&[]), Vec::<String>::new());
        assert_eq!(
            device_args(&[1, 3]),
            vec!["-i".to_string(), "1,3".to_string()]
        );
    }

    #[test]
    fn only_processes_new_since_the_start_count() {
        let start = [app(100, Some(500))];
        let memory = RunMemory::at_start(Some(&start), 3000.0);
        let now = [app(100, Some(900)), app(200, Some(704)), app(201, Some(16))];
        assert_eq!(memory.now(Some(&now), 4600.0), 720.0);
        // Nothing new yet.
        assert_eq!(memory.now(Some(&start), 3000.0), 0.0);
    }

    #[test]
    fn na_memory_or_no_list_falls_back_to_the_difference() {
        let start = [app(100, Some(500))];
        let memory = RunMemory::at_start(Some(&start), 3000.0);
        let now = [app(100, Some(500)), app(200, None)];
        assert_eq!(memory.now(Some(&now), 3900.0), 900.0);
        assert_eq!(memory.now(None, 3400.0), 400.0);
        // Never below zero, when another process freed memory.
        assert_eq!(memory.now(None, 2000.0), 0.0);
        let unknown = RunMemory::at_start(None, 1000.0);
        assert_eq!(unknown.now(Some(&[app(7, Some(50))]), 1100.0), 50.0);
    }
}
