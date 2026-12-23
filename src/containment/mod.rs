// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Pluggable process containment. Where a hard backend is available it enforces
//! the selected memory cap; the broker separately estimates admission. Neither
//! layer is an OOM-proof guarantee, and the bare fallback applies no cap.
//!
//! BLUT's original containment was hardcoded to `systemd-run --user` + cgroup
//! v2. That works on a developer's systemd Linux box but FAILS on cloud /
//! container hosts (k8s pods, CI runners) where the `systemd-run` binary is on
//! PATH but the `--user` bus is offline — the old `containment_available()`
//! probed the BINARY, not the BUS, so it reported "available" and then died at
//! runtime. This module fixes that and makes containment a TRAIT with several
//! backends, chosen by a probing factory:
//!
//!   - [`systemd::SystemdCgroup`] — the original path (systemd `--user` +
//!     cgroup-v2 `MemoryMax`). Best on a developer Linux box.
//!   - [`cgroup2::CgroupV2Direct`] — write a delegated cgroup-v2 subtree
//!     directly, no systemd. Works on cloud boxes that delegate the subtree.
//!   - [`rlimit::RlimitAddressSpace`] — a portable `setrlimit(RLIMIT_AS)` cap
//!     via a `pre_exec` hook. No root, no cgroup, no systemd; works on
//!     locked-down containers and macOS. Weaker (caps address space, not RSS
//!     of the whole tree) but a REAL cap.
//!   - [`bare::Bare`] — no cap; the admission gate is the only floor. Last
//!     resort, loud warning.
//!   - `windows::WindowsJobObject` — one Windows Job Object per run: a
//!     tree-wide committed-memory cap, tree kill, and peak
//!     (`#[cfg(windows)]`; the only backend the Windows factory selects
//!     before `Bare`). It needs [`Containment::after_spawn`] after the spawn.
//!
//! The `Launcher` trait (in `config::launcher`) is ORTHOGONAL: it answers
//! "which MACHINE runs this" (local / Slurm / Ray); `Containment` answers "how
//! is THIS-box memory capped". A local run is placed by `LocalSystemd` and
//! capped by whichever `Containment` the factory selects.
//!
//! [`ContainedChild`] is the one-value way to run a wrapped command: it
//! spawns through [`spawn_attached`] and keeps the backend and teardown handle
//! until the child exits. `LocalSystemd::spawn_contained` (in
//! `config::launcher`) builds one from the launcher's memory knobs.

pub mod bare;
#[cfg(target_os = "linux")]
pub mod cgroup2;
mod contained;
pub mod freezer;
pub mod memsize;
pub mod node_caps;
#[cfg(unix)]
pub mod rlimit;
#[cfg(target_os = "linux")]
pub mod systemd;
#[cfg(windows)]
pub mod windows;

use std::path::{Path, PathBuf};

pub use contained::{ContainedChild, Signaller};

use crate::error::Result;

/// Whether `--slice=` takes `name` as one slice unit: `[A-Za-z0-9_.:-]+`
/// ending in `.slice`, with something before the suffix, at most 255 bytes
/// (systemd's unit-name limit). A pure name check, defined on every OS so a
/// config validates the same everywhere; only the Linux systemd backend
/// passes the slice on. A `-` separates the levels of a slice
/// hierarchy: `blut-test.slice` sits under `blut.slice`.
pub(crate) fn valid_slice_name(name: &str) -> bool {
    name.len() <= 255
        && name
            .strip_suffix(".slice")
            .is_some_and(|stem| !stem.is_empty())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '-'))
}

/// Probe result for a containment backend. The three-state shape is the BUG
/// FIX: the old `bool` conflated "mechanism present and usable" with "mechanism
/// present but unusable right now", so a box with the `systemd-run` binary but
/// no user bus reported `true` and then failed at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Availability {
    /// Fully usable (systemd bus up / cgroup subtree writable / etc.).
    Present,
    /// Mechanism present but unusable NOW: `systemd-run` on PATH but the
    /// `--user` bus is offline; cgroup-v2 mounted but the subtree is read-only.
    /// The factory treats this as "not this backend — try the next", and a
    /// genuinely-contained run with a derivable unit REFUSES (never silently
    /// runs uncapped) — see the runner's fail-closed integration.
    BusOffline,
    /// Mechanism absent: no `systemd-run`, no cgroup-v2 mount, wrong OS.
    Unavailable,
}

/// The memory knobs, in BYTES. Each backend formats / applies them in its
/// native units (systemd memsize string, cgroup decimal bytes, `RLIMIT_AS`
/// rlim_t). `None` = leave that knob at the system default.
///
/// The general runner (#138) adds the slice a unit runs in and CPU and IO
/// weights, which only the systemd backend renders, as unit properties on
/// `.service` units. The 0.4 per-class settings (`[queue.class.<class>]`,
/// [`node_caps`]) add the idle CPU weight and the OOM properties, also
/// systemd only. A memory knob of `u64::MAX` is systemd's `infinity`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CapSpec {
    /// Hard cap → the process/tree is OOM-killed if it exceeds this.
    pub mem_max: Option<u64>,
    /// Soft throttle (reclaim pressure). Not all backends honor it.
    pub mem_high: Option<u64>,
    /// Swap ceiling (small = fail-fast instead of thrash). cgroup/systemd only.
    pub swap_max: Option<u64>,
    /// The systemd slice the unit runs in (`Slice=`).
    pub slice: Option<String>,
    /// Relative CPU weight (`CPUWeight=`).
    pub cpu_weight: Option<u64>,
    /// CPU quota in percent of one core (`CPUQuota=`).
    pub cpu_quota_pct: Option<u32>,
    /// Relative IO weight (`IOWeight=`).
    pub io_weight: Option<u64>,
    /// The idle CPU weight (`CPUWeight=idle`, the cgroup's `cpu.idle`): the
    /// unit runs only on CPU time nothing else wants. Never together with
    /// [`cpu_weight`](Self::cpu_weight).
    pub cpu_idle: bool,
    /// `OOMScoreAdjust=`, 0..=1000. A user manager cannot give a unit less
    /// than its own value.
    pub oom_score_adjust: Option<u16>,
    /// `OOMPolicy=`: what systemd does with the unit when the kernel OOM
    /// killer kills one of its processes.
    pub oom_policy: Option<crate::config::broker::classes::OomPolicy>,
}

impl CapSpec {
    /// No caps: every knob at the system default.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set (or clear) the hard memory cap.
    pub fn with_mem_max(mut self, bytes: Option<u64>) -> Self {
        self.mem_max = bytes;
        self
    }

    /// Set (or clear) the soft memory throttle.
    pub fn with_mem_high(mut self, bytes: Option<u64>) -> Self {
        self.mem_high = bytes;
        self
    }

    /// Set (or clear) the swap ceiling.
    pub fn with_swap_max(mut self, bytes: Option<u64>) -> Self {
        self.swap_max = bytes;
        self
    }

    /// Set (or clear) the slice.
    pub fn with_slice(mut self, slice: Option<String>) -> Self {
        self.slice = slice;
        self
    }

    /// Set (or clear) the CPU weight.
    pub fn with_cpu_weight(mut self, weight: Option<u64>) -> Self {
        self.cpu_weight = weight;
        self
    }

    /// Set (or clear) the CPU quota in percent.
    pub fn with_cpu_quota_pct(mut self, pct: Option<u32>) -> Self {
        self.cpu_quota_pct = pct;
        self
    }

    /// Set (or clear) the IO weight.
    pub fn with_io_weight(mut self, weight: Option<u64>) -> Self {
        self.io_weight = weight;
        self
    }

    /// Set (or clear) the idle CPU weight.
    pub fn with_cpu_idle(mut self, idle: bool) -> Self {
        self.cpu_idle = idle;
        self
    }

    /// Set (or clear) the OOM score adjustment.
    pub fn with_oom_score_adjust(mut self, adjust: Option<u16>) -> Self {
        self.oom_score_adjust = adjust;
        self
    }

    /// Set (or clear) the OOM policy.
    pub fn with_oom_policy(
        mut self,
        policy: Option<crate::config::broker::classes::OomPolicy>,
    ) -> Self {
        self.oom_policy = policy;
        self
    }
}

/// Where this backend's peak-RAM measurement comes from, so the runner knows
/// whether to scrape a stderr line, read a file post-wait, or record nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PeakSource {
    /// systemd-run prints `Memory peak: <N>` on stderr at unit stop → the
    /// runner's stderr pump scrapes it via [`Containment::parse_peak`].
    StderrLine,
    /// Read a file (cgroup `memory.peak` / Windows `PeakJobMemoryUsed`) AFTER
    /// wait(), via [`Containment::read_peak`].
    CgroupFile,
    /// No trustworthy peak (Bare / RLIMIT_AS). The runner records Uncontained.
    None,
}

/// Backend-owned teardown state, threaded back to `after_spawn`/`cancel`/
/// `read_peak`/`cleanup`. systemd keys off the unit name (the runner already
/// has it); cgroup2 needs the created leaf dir; the Windows backend holds the
/// Job Object; rlimit/bare need nothing.
#[derive(Clone, Debug, Default)]
pub struct TeardownHandle {
    /// The cgroup-v2 leaf directory created for this run (cgroup2 backend).
    pub cgroup_path: Option<PathBuf>,
    /// The run's Job Object (Windows backend). Shared by clones; the job is
    /// closed, and by `KILL_ON_JOB_CLOSE` every process left in it killed,
    /// when the last clone drops.
    #[cfg(windows)]
    pub(crate) job: Option<std::sync::Arc<windows::JobHandle>>,
}

/// The constructed child command + the metadata the runner needs to manage it.
/// The runner sets pipes / `pre_exec_setsid` / `kill_on_drop` on `command`
/// exactly as before — the backend only constructs it (and may install an
/// ADDITIONAL `pre_exec` hook, e.g. cgroup-join / setrlimit).
pub struct WrappedRun {
    pub command: tokio::process::Command,
    pub peak_source: PeakSource,
    pub teardown: TeardownHandle,
}

/// A pluggable process-containment mechanism. Object-safe (no `async_trait`):
/// `cancel` returns the teardown COMMAND for the runner to spawn, rather than
/// being `async` itself. Construction-only — the runner owns the process.
pub trait Containment: Send + Sync {
    /// Stable id for logging / the `BLUT_CONTAINMENT` echo.
    fn kind(&self) -> &'static str;

    /// Probe usability. Should be cheap + internally cached where it shells
    /// out (the user-manager / cgroup-delegation state doesn't change
    /// mid-process).
    fn available(&self) -> Availability;

    /// Build the child command + teardown metadata. `program` is the executable
    /// (e.g. `python3`); `args` is the full argv after it (e.g.
    /// `[script, ...]` or `[-m, torch.distributed.run, ..., script, ...]` for a
    /// DDP run). `unit` is the runner-derived identity (`blut-<job>-<stage>`),
    /// already sanitized to `[A-Za-z0-9_-]`. `env` carries `PYTHONPATH` +
    /// `BLUT_*` identity that must reach the child. Errors if the backend can't
    /// construct (e.g. cgroup mkdir/delegation refused).
    fn wrap_command(
        &self,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env: &[(String, String)],
        unit: &str,
        caps: &CapSpec,
    ) -> Result<WrappedRun>;

    /// Finish containment on the child the caller just spawned from
    /// [`WrappedRun::command`]. Call it immediately after a successful
    /// `spawn()`, before waiting on the child, and treat an `Err` as a failed
    /// spawn (the backend has already killed the child; wait on it, then call
    /// [`Containment::cleanup`]). [`spawn_attached`] does all of this.
    ///
    /// Default `Ok(())`: the Unix backends contain the child before `exec`
    /// (wrapper binary or `pre_exec` hook) and need nothing afterwards. The
    /// Windows Job Object backend assigns the child (started suspended by
    /// [`Containment::before_spawn`]) to the job here, then lets it run.
    fn after_spawn(
        &self,
        _child: &tokio::process::Child,
        _teardown: &TeardownHandle,
    ) -> Result<()> {
        Ok(())
    }

    /// Adjust the wrapped command immediately before it is spawned. Default
    /// no-op. The Windows Job Object backend starts the child suspended so
    /// [`Containment::after_spawn`] can assign it before it runs.
    /// [`spawn_attached`] calls both.
    fn before_spawn(&self, _command: &mut tokio::process::Command) {}

    /// Parse a peak from a stderr line (StderrLine backends). Default `None`.
    fn parse_peak(&self, _line: &str) -> Option<u64> {
        None
    }

    /// Read the peak post-wait for CgroupFile backends (reads `memory.peak`).
    /// Default `None`.
    fn read_peak(&self, _teardown: &TeardownHandle) -> Option<u64> {
        None
    }

    /// Whether a stderr line reports how the kernel treated the tree
    /// (StderrLine backends): `Some(true)` for an OOM kill, `Some(false)` for
    /// any other reported result. Default `None`: the line says nothing.
    fn parse_oom_kill(&self, _line: &str) -> Option<bool> {
        None
    }

    /// The kernel's count of OOM kills in the tree, read post-wait for
    /// CgroupFile backends (`oom_kill` in `memory.events`). Default `None`:
    /// the backend cannot tell.
    fn read_oom_kills(&self, _teardown: &TeardownHandle) -> Option<u64> {
        None
    }

    /// PRIMARY teardown: the command that kills the contained tree
    /// (`systemctl --user stop <unit>` / a `cgroup.kill` write). `None` when
    /// the backend has no out-of-band teardown (rlimit/bare) — the runner's
    /// `killpg` fallback handles those. Spawned by the runner; best-effort.
    fn cancel(&self, _unit: &str, _teardown: &TeardownHandle) -> Option<tokio::process::Command> {
        None
    }

    /// Remove the per-run resource after wait() (rmdir the empty cgroup leaf).
    /// No-op for systemd (`--collect` reaps), rlimit, and bare. Best-effort.
    fn cleanup(&self, _teardown: &TeardownHandle) {}
}

/// Spawn `command` (normally a [`WrappedRun::command`] after the caller has
/// set pipes etc.) and run [`Containment::after_spawn`] on the child. On an
/// attach failure the child has already been killed by the backend; it is
/// reaped here and the error returned, so the caller never holds a child that
/// is outside its containment. `cleanup` remains the caller's job, exactly as
/// after any other failed spawn.
///
/// A failed `spawn()` is returned as [`TrainError::Io`](crate::error::TrainError::Io)
/// with the program as `path` and the OS error as `source`, so a caller can
/// still tell a missing program (`ErrorKind::NotFound`) from other failures.
pub async fn spawn_attached(
    backend: &dyn Containment,
    command: &mut tokio::process::Command,
    teardown: &TeardownHandle,
) -> Result<tokio::process::Child> {
    backend.before_spawn(command);
    let mut child = command
        .spawn()
        .map_err(|source| crate::error::TrainError::Io {
            path: PathBuf::from(command.as_std().get_program()),
            source,
        })?;
    if let Err(e) = backend.after_spawn(&child, teardown) {
        let _ = child.start_kill();
        let _ = child.wait().await;
        return Err(e);
    }
    Ok(child)
}

/// Select a containment backend. Probing order (the `auto` default):
///   `BLUT_NO_CONTAIN=1`            → [`bare::Bare`]
///   `BLUT_CONTAINMENT=<kind>`      → that backend, NO fallback (an explicit
///                                    name that's unusable surfaces as the
///                                    runner's fail-closed refusal — loud).
///   else AUTO: systemd-bus-Present → cgroup2-writable → rlimit → bare
///   (Linux/Unix), or windows-job-object → bare (Windows).
///
/// On a developer systemd box this is `SystemdCgroup`; on a cloud box with a
/// delegated cgroup it's `CgroupV2Direct`; on a locked-down container (this is
/// the common rented-GPU case) it's `RlimitAddressSpace` — a REAL cap, not
/// Bare; only a box with none of the above falls to `Bare` with a warning.
pub fn containment_for() -> Box<dyn Containment> {
    select_backend(false)
}

/// [`containment_for`], but the AUTO order never picks the systemd backend:
/// for a caller that needs something systemd on this host cannot give (see
/// `LocalSystemd::spawn_contained`). An explicit `BLUT_CONTAINMENT=systemd`
/// still selects it; the caller decides what to do with that.
#[cfg(target_os = "linux")]
pub(crate) fn containment_for_without_systemd() -> Box<dyn Containment> {
    select_backend(true)
}

fn select_backend(skip_systemd: bool) -> Box<dyn Containment> {
    #[cfg(not(target_os = "linux"))]
    let _ = skip_systemd;
    if crate::config::env_flag("BLUT_NO_CONTAIN") {
        return Box::new(bare::Bare);
    }

    match std::env::var("BLUT_CONTAINMENT").as_deref() {
        Ok("bare") => return Box::new(bare::Bare),
        #[cfg(target_os = "linux")]
        Ok("systemd") => return Box::new(systemd::SystemdCgroup),
        #[cfg(target_os = "linux")]
        Ok("cgroup2") => return Box::new(cgroup2::CgroupV2Direct),
        #[cfg(unix)]
        Ok("rlimit") => return Box::new(rlimit::RlimitAddressSpace),
        #[cfg(windows)]
        Ok("windows-job-object") => return Box::new(windows::WindowsJobObject),
        Ok("auto") | Err(_) => {}
        Ok(other) => {
            tracing::warn!("unknown BLUT_CONTAINMENT='{other}', using auto");
        }
    }

    // AUTO probe order. `Present` selects; `BusOffline`/`Unavailable` fall on.
    #[cfg(target_os = "linux")]
    {
        let sd = systemd::SystemdCgroup;
        if !skip_systemd && sd.available() == Availability::Present {
            return Box::new(sd);
        }
        let cg = cgroup2::CgroupV2Direct;
        if cg.available() == Availability::Present {
            tracing::info!("containment: systemd --user bus unavailable; using CgroupV2Direct");
            return Box::new(cg);
        }
    }
    #[cfg(unix)]
    {
        let rl = rlimit::RlimitAddressSpace;
        if rl.available() == Availability::Present {
            tracing::info!(
                "containment: no systemd bus / writable cgroup; using RLIMIT_AS \
                 (address-space cap)"
            );
            return Box::new(rl);
        }
    }

    #[cfg(windows)]
    {
        let job = windows::WindowsJobObject;
        if job.available() == Availability::Present {
            return Box::new(job);
        }
    }

    tracing::warn!(
        "containment: no systemd --user bus, no writable cgroup-v2 subtree, and \
         no RLIMIT_AS or Job Object — running BARE (admission-gated but NOT memory-capped; an \
         oversized run can OOM the box). Set BLUT_CONTAINMENT or fix delegation."
    );
    Box::new(bare::Bare)
}
