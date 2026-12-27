// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Resource probe for the admission gate (ADR 0046, slice-1).
//!
//! Cheap, best-effort reads of free RAM (`/proc/meminfo` MemAvailable)
//! and free VRAM (`nvidia-smi`). Independent of the TUI's
//! `SystemSnapshot` so the broker carries no coupling to the
//! presentation layer; the two probes share the same OS sources but
//! the broker only needs the admission levers (MemAvailable + free
//! VRAM), not the disk / utilization fields the TUI panel renders.
//!
//! `MemAvailable` already nets out RAM held by running units, so the
//! admission RAM test does not need a separate "sum of running blut
//! units" term (that cross-check is a display-only nicety the
//! `blut_admit.sh` operator message keeps; not load-bearing here).

/// Per-GPU resource information.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuInfo {
    /// GPU index.
    pub index: u32,
    /// GPU model name (e.g. "NVIDIA RTX 4090").
    pub model: String,
    /// Total VRAM, MiB.
    pub vram_total_mib: u64,
    /// Free VRAM, MiB.
    pub vram_free_mib: u64,
}

/// A best-effort snapshot of the admission-relevant OS resources.
/// Field absence (`None` / `0.0`) means "couldn't read it" — callers
/// treat a missing VRAM read as "no GPU constraint known" and a
/// missing RAM read as 0 free (fail-safe toward refusing).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResourceSnapshot {
    /// `/proc/meminfo` MemTotal, GiB.
    pub mem_total_gb: f64,
    /// `/proc/meminfo` MemAvailable, GiB. The RAM admission lever.
    pub mem_avail_gb: f64,
    /// `nvidia-smi` total VRAM, MiB (None = no nvidia-smi). Sum across all GPUs.
    pub vram_total_mib: Option<u64>,
    /// `nvidia-smi` free VRAM, MiB (None = no nvidia-smi). Sum across all GPUs.
    pub vram_free_mib: Option<u64>,
    /// Per-GPU information (empty if no nvidia-smi).
    pub gpus: Vec<GpuInfo>,
}

impl ResourceSnapshot {
    /// Probe live OS state. Never fails — missing tools degrade to
    /// `None` / `0.0` fields (fail-safe toward refusal on RAM).
    pub fn probe() -> Self {
        let mem_total_gb = probe_meminfo_kib("MemTotal:") / 1024.0 / 1024.0;
        let mem_avail_gb = probe_meminfo_kib("MemAvailable:") / 1024.0 / 1024.0;
        let gpus = probe_all_gpus();
        let vram_total_mib = if gpus.is_empty() {
            None
        } else {
            Some(gpus.iter().map(|g| g.vram_total_mib).sum())
        };
        let vram_free_mib = if gpus.is_empty() {
            None
        } else {
            Some(gpus.iter().map(|g| g.vram_free_mib).sum())
        };
        Self {
            mem_total_gb,
            mem_avail_gb,
            vram_total_mib,
            vram_free_mib,
            gpus,
        }
    }

    /// Get the number of GPUs available.
    pub fn gpu_count(&self) -> u32 {
        self.gpus.len() as u32
    }

    /// Get per-GPU info for device scheduling.
    pub fn gpus(&self) -> &[GpuInfo] {
        &self.gpus
    }
}

/// The text of `/proc/meminfo`, or of the file `BLUT_MEMINFO` names (tests
/// and containers point it at their own copy). `None` when it can't be read.
pub(crate) fn meminfo_text() -> Option<String> {
    meminfo_text_from(std::env::var_os(super::mem_admit::MEMINFO_ENV), |path| {
        std::fs::read_to_string(path).ok()
    })
}

/// [`meminfo_text`] with `named` as `BLUT_MEMINFO` and `read` reading a
/// file. A named file that cannot be read is an error in the log and
/// `/proc/meminfo` is read instead: a typo there must not leave RAM
/// ungated (M6), as a capacity with no reading is unbounded.
fn meminfo_text_from(
    named: Option<std::ffi::OsString>,
    read: impl Fn(&std::path::Path) -> Option<String>,
) -> Option<String> {
    let proc = std::path::Path::new("/proc/meminfo");
    match named.filter(|p| !p.is_empty()) {
        Some(path) => read(std::path::Path::new(&path)).or_else(|| {
            tracing::error!(
                "{}={} cannot be read; reading /proc/meminfo instead",
                super::mem_admit::MEMINFO_ENV,
                std::path::Path::new(&path).display()
            );
            read(proc)
        }),
        None => read(proc),
    }
}

fn probe_meminfo_kib(prefix: &str) -> f64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with(prefix))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|n| n.parse::<f64>().ok())
        })
        .unwrap_or(0.0)
}

/// Per-GPU info for admission's VRAM totals — sourced from the single
/// consolidated one-shot probe [`crate::broker::gpu::GpuInventory`] (ADR 0087),
/// mapping its richer `GpuDevice` down to the fields admission needs. All
/// `nvidia-smi` / `rocm-smi` shell-out now lives in `broker/gpu.rs`.
fn probe_all_gpus() -> Vec<GpuInfo> {
    crate::broker::gpu::GpuInventory::probe()
        .devices
        .into_iter()
        .map(|d| GpuInfo {
            index: d.index as u32,
            model: d.model,
            vram_total_mib: d.vram_total_mib,
            vram_free_mib: d.vram_free_mib,
        })
        .collect()
}

// ── readings for admission rules (#139) ────────────────────────────────

use super::rules::Reading;

/// Free RAM (`MemAvailable`, the source [`ResourceSnapshot::probe`] reads),
/// GiB, for the `ram_available_gib` rule metric. Unlike the snapshot, an
/// unreadable value is an error rather than 0. Missing off Linux.
pub fn mem_available_gib() -> Reading {
    if !cfg!(target_os = "linux") {
        return Reading::missing("free RAM is read from /proc/meminfo, which only Linux has");
    }
    let text = match std::fs::read_to_string("/proc/meminfo") {
        Ok(text) => text,
        Err(e) => return Reading::error(format!("/proc/meminfo: {e}")),
    };
    let kib = text
        .lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|n| n.parse::<f64>().ok());
    match kib {
        Some(kib) => Reading::Value(kib / 1024.0 / 1024.0),
        None => Reading::error("/proc/meminfo has no readable MemAvailable line"),
    }
}

/// The one-minute load average (`/proc/loadavg`). Missing off Linux.
pub fn load1() -> Reading {
    if !cfg!(target_os = "linux") {
        return Reading::missing(
            "the load average is read from /proc/loadavg, which only Linux has",
        );
    }
    match std::fs::read_to_string("/proc/loadavg") {
        Ok(text) => parse_load1(&text),
        Err(e) => Reading::error(format!("/proc/loadavg: {e}")),
    }
}

/// The first field of `/proc/loadavg` text.
fn parse_load1(text: &str) -> Reading {
    match text.split_whitespace().next().map(str::parse::<f64>) {
        Some(Ok(v)) => Reading::Value(v),
        _ => Reading::error(format!("/proc/loadavg reads `{}`", text.trim())),
    }
}

/// The CPUs this process may use (`std::thread::available_parallelism`).
pub fn cpu_count() -> Reading {
    match std::thread::available_parallelism() {
        Ok(n) => Reading::Value(n.get() as f64),
        Err(e) => Reading::error(format!("cpu count: {e}")),
    }
}

/// Free space for unprivileged users on the filesystem holding `path`, GiB
/// (`statvfs`: available blocks times the fragment size). Missing when `path`
/// does not exist, and off Unix; an error when it cannot be read.
pub fn disk_free_gib(path: &std::path::Path) -> Reading {
    match std::fs::metadata(path) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Reading::missing(format!("{} does not exist", path.display()));
        }
        Err(e) => return Reading::error(format!("{}: {e}", path.display())),
    }
    statvfs_free_gib(path)
}

#[cfg(unix)]
fn statvfs_free_gib(path: &std::path::Path) -> Reading {
    match nix::sys::statvfs::statvfs(path) {
        Ok(stat) => {
            let bytes = stat.blocks_available() as f64 * stat.fragment_size() as f64;
            Reading::Value(bytes / (1024.0 * 1024.0 * 1024.0))
        }
        Err(e) => Reading::error(format!("statvfs {}: {e}", path.display())),
    }
}

#[cfg(not(unix))]
fn statvfs_free_gib(path: &std::path::Path) -> Reading {
    Reading::missing(format!(
        "free disk space at {} is read with statvfs, which only Unix has",
        path.display()
    ))
}

// ── test seams ─────────────────────────────────────────────────────────

/// Names the directory read instead of `/sys/fs/cgroup` (a test seam).
pub const CGROUP_ROOT_ENV: &str = "BLUT_CGROUP_ROOT";
/// Names the directory read instead of `/proc/pressure` (a test seam).
pub const PROC_PRESSURE_ENV: &str = "BLUT_PROC_PRESSURE";
/// Names the program run instead of `loginctl` (a test seam).
pub const LOGINCTL_ENV: &str = "BLUT_LOGINCTL";
/// Names the program run instead of `busctl` (a test seam, PT-GAME).
pub const BUSCTL_ENV: &str = "BLUT_BUSCTL";
/// Names the program run instead of `xprop` (a test seam, PT-GAME).
pub const XPROP_ENV: &str = "BLUT_XPROP";
/// Names the directory read instead of `/proc` by the process and foreign
/// GPU readings (a test seam, PT-GAME), and for `self/cgroup` by the CPU pin
/// (PT-PIN).
pub const PROC_ROOT_ENV: &str = "BLUT_PROC_ROOT";
/// Names the directory read instead of `/sys` by the CPU pin's E-core
/// detection (a test seam, PT-PIN); `blut host show` reads it for its probe.
pub const SYSFS_ROOT_ENV: &str = "BLUT_SYSFS_ROOT";

/// The test seams in force: where the PSI and logind readers look instead
/// of the host. Read only by [`seams`].
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Seams {
    /// `$BLUT_CGROUP_ROOT`: read instead of `/sys/fs/cgroup`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cgroup_root: Option<std::path::PathBuf>,
    /// `$BLUT_PROC_PRESSURE`: read instead of `/proc/pressure`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proc_pressure: Option<std::path::PathBuf>,
    /// `$BLUT_LOGINCTL`: run instead of `loginctl`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loginctl: Option<std::path::PathBuf>,
    /// `$BLUT_BUSCTL`: run instead of `busctl`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub busctl: Option<std::path::PathBuf>,
    /// `$BLUT_XPROP`: run instead of `xprop`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xprop: Option<std::path::PathBuf>,
    /// `$BLUT_PROC_ROOT`: read instead of `/proc`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proc_root: Option<std::path::PathBuf>,
    /// `$BLUT_SYSFS_ROOT`: read instead of `/sys`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sysfs_root: Option<std::path::PathBuf>,
}

impl Seams {
    fn from_env() -> Option<Self> {
        let var = |name: &str| {
            std::env::var_os(name)
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
        };
        let seams = Self {
            cgroup_root: var(CGROUP_ROOT_ENV),
            proc_pressure: var(PROC_PRESSURE_ENV),
            loginctl: var(LOGINCTL_ENV),
            busctl: var(BUSCTL_ENV),
            xprop: var(XPROP_ENV),
            proc_root: var(PROC_ROOT_ENV),
            sysfs_root: var(SYSFS_ROOT_ENV),
        };
        (seams != Self::default()).then_some(seams)
    }
}

/// How many [`SeamScope`]s are alive in this process.
static SEAM_SCOPES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// While one lives, [`seams`] honours the seam variables. Only the read-only
/// CLI entries take one (`blut queue rules`, `queue tick`, `host show`,
/// `host presence show`); a launch, its admission polls and its in-process
/// ticker never do.
#[must_use = "the seams are honoured only while the scope lives"]
#[derive(Debug)]
pub struct SeamScope(());

impl Drop for SeamScope {
    fn drop(&mut self) {
        SEAM_SCOPES.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Honour the seam variables until the scope drops.
pub fn allow_seams() -> SeamScope {
    SEAM_SCOPES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    SeamScope(())
}

/// The one reader of `$BLUT_CGROUP_ROOT`, `$BLUT_PROC_PRESSURE`,
/// `$BLUT_LOGINCTL`, `$BLUT_BUSCTL`, `$BLUT_XPROP`, `$BLUT_PROC_ROOT` and
/// (outside `blut host show`'s probe) `$BLUT_SYSFS_ROOT`. `None` unless a
/// [`SeamScope`] is alive (or in this crate's unit tests) and at least one
/// of them is set, so inside a launch the readers always read the host.
pub fn seams() -> Option<Seams> {
    let allowed = cfg!(test) || SEAM_SCOPES.load(std::sync::atomic::Ordering::SeqCst) > 0;
    if allowed { Seams::from_env() } else { None }
}

// ── interactive trigger readers (PT-GAME) ───────────────────────────────

/// How long `busctl` and each `xprop` call may run.
const TRIGGER_CALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Games registered with Feral GameMode, from its `ClientCount` property.
/// Missing while GameMode is not running (nothing owns or activates its bus
/// name) and without `busctl`.
pub fn gamemode_clients(seams: Option<&Seams>) -> Reading {
    let program = seams
        .and_then(|s| s.busctl.clone())
        .unwrap_or_else(|| std::path::PathBuf::from("busctl"));
    let mut cmd = std::process::Command::new(&program);
    cmd.args([
        "--user",
        "get-property",
        super::presence_triggers::GAMEMODE,
        super::presence_triggers::GAMEMODE_PATH,
        super::presence_triggers::GAMEMODE,
        "ClientCount",
    ]);
    match super::rules::run_for_stdout(&mut cmd, TRIGGER_CALL_TIMEOUT) {
        Ok(out) => super::presence_triggers::parse_busctl_int(&out),
        Err(Reading::Error(why)) if super::presence_triggers::gamemode_absent(&why) => {
            Reading::missing(format!("GameMode is not running ({why})"))
        }
        Err(reading) => reading,
    }
}

/// 1 while the active X11 window is fullscreen, else 0. Under Wayland this
/// sees XWayland windows only (most games under Proton or Wine are): no
/// Wayland protocol lets another client read a native window's state, and
/// a compositor's own interface (KWin scripting, GNOME Shell's `Eval`) is
/// not cheap or not open. Missing without a display or `xprop`.
pub fn fullscreen_window(seams: Option<&Seams>) -> Reading {
    let program = seams
        .and_then(|s| s.xprop.clone())
        .unwrap_or_else(|| std::path::PathBuf::from("xprop"));
    let run = |args: &[&str]| {
        let mut cmd = std::process::Command::new(&program);
        cmd.args(args);
        super::rules::run_for_stdout(&mut cmd, TRIGGER_CALL_TIMEOUT)
    };
    let root = match run(&["-root", "_NET_ACTIVE_WINDOW"]) {
        Ok(out) => out,
        Err(Reading::Error(why)) if why.contains("unable to open display") => {
            return Reading::missing(format!("no X display ({why})"));
        }
        Err(reading) => return reading,
    };
    let Some(window) = super::presence_triggers::parse_active_window(&root) else {
        return Reading::Value(0.0);
    };
    match run(&["-id", &window, "_NET_WM_STATE"]) {
        Ok(out) => Reading::Value(if super::presence_triggers::parse_fullscreen(&out) {
            1.0
        } else {
            0.0
        }),
        // The window closed between the two calls.
        Err(Reading::Error(why)) if why.contains("BadWindow") => Reading::Value(0.0),
        Err(reading) => reading,
    }
}

/// `/proc`, or `$BLUT_PROC_ROOT` under the test seams.
pub(crate) fn proc_root(seams: Option<&Seams>) -> std::path::PathBuf {
    seams
        .and_then(|s| s.proc_root.clone())
        .unwrap_or_else(|| std::path::PathBuf::from("/proc"))
}

/// How many processes named one of `names` run.
pub fn process_count(names: &[String], seams: Option<&Seams>) -> Reading {
    let root = proc_root(seams);
    if !cfg!(target_os = "linux") && seams.and_then(|s| s.proc_root.as_ref()).is_none() {
        return Reading::missing("the process scan reads /proc, which only Linux has");
    }
    let entries = match std::fs::read_dir(&root) {
        Ok(entries) => entries,
        Err(e) => return Reading::error(format!("read {}: {e}", root.display())),
    };
    let mut count = 0u64;
    for entry in entries.flatten() {
        let pid_dir = entry.path();
        let is_pid = entry
            .file_name()
            .to_str()
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()));
        if !is_pid {
            continue;
        }
        // A process that exits during the scan has no files: skip it.
        let comm = std::fs::read_to_string(pid_dir.join("comm")).unwrap_or_default();
        let comm = comm.trim_end_matches('\n');
        let argv0 = std::fs::read(pid_dir.join("cmdline"))
            .ok()
            .and_then(|c| super::presence_triggers::argv0_name(&c));
        if names
            .iter()
            .any(|n| super::presence_triggers::process_matches(n, comm, argv0.as_deref()))
        {
            count += 1;
        }
    }
    Reading::Value(count as f64)
}

// ── pressure stall information (PSI) ───────────────────────────────────

use super::rules::{PsiKind, PsiResource, PsiWindow};

const PROC_PRESSURE: &str = "/proc/pressure";
const CGROUP_ROOT: &str = "/sys/fs/cgroup";

/// The `window` average of the `kind` line of a PSI file, percent. A file
/// without that line (`/proc/pressure/cpu` before Linux 5.13 has no `full`
/// line; `irq` has only one) reads missing.
pub fn parse_psi(text: &str, kind: PsiKind, window: PsiWindow) -> Reading {
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        if fields.next() != Some(kind.as_str()) {
            continue;
        }
        let value = fields
            .filter_map(|field| field.split_once('='))
            .find(|(name, _)| *name == window.as_str())
            .map(|(_, value)| value);
        return match value.map(str::parse::<f64>) {
            Some(Ok(v)) if v.is_finite() => Reading::Value(v),
            Some(_) => Reading::error(format!("the `{}` line reads `{}`", kind.as_str(), line)),
            None => Reading::error(format!(
                "the `{}` line has no {}",
                kind.as_str(),
                window.as_str()
            )),
        };
    }
    Reading::missing(format!("no `{}` line", kind.as_str()))
}

/// The user manager's cgroup (`/user.slice/user-1000.slice/user@1000.service`)
/// from `/proc/self/cgroup` text; `None` when this process does not run under
/// a systemd user manager.
pub fn user_manager_cgroup(proc_self_cgroup: &str) -> Option<String> {
    let path = proc_self_cgroup
        .lines()
        .find_map(|line| line.strip_prefix("0::"))?;
    let mut prefix = String::new();
    for part in path.split('/').filter(|p| !p.is_empty()) {
        prefix.push('/');
        prefix.push_str(part);
        let is_manager = part
            .strip_prefix("user@")
            .and_then(|rest| rest.strip_suffix(".service"))
            .is_some_and(|uid| !uid.is_empty() && uid.chars().all(|c| c.is_ascii_digit()));
        if is_manager {
            return Some(prefix);
        }
    }
    None
}

/// A PSI reading: `cgroup` `/` is the whole host (`/proc/pressure`);
/// anything else is relative to the user manager's cgroup (`.` is that
/// cgroup itself), and may hold `*` and `?` wildcards, whose matches give
/// their maximum. No match reads missing.
pub fn psi(
    cgroup: &str,
    resource: PsiResource,
    kind: PsiKind,
    window: PsiWindow,
    seams: Option<&Seams>,
) -> Reading {
    if !cfg!(target_os = "linux") {
        return Reading::missing("pressure stall information is Linux only");
    }
    if cgroup == "/" {
        let dir = seams
            .and_then(|s| s.proc_pressure.clone())
            .unwrap_or_else(|| PROC_PRESSURE.into());
        return psi_file(&dir.join(resource.as_str()), kind, window);
    }
    let own = match std::fs::read_to_string("/proc/self/cgroup") {
        Ok(text) => text,
        Err(e) => return Reading::error(format!("/proc/self/cgroup: {e}")),
    };
    let Some(manager) = user_manager_cgroup(&own) else {
        return Reading::missing("this process does not run under a systemd user manager");
    };
    let root = seams
        .and_then(|s| s.cgroup_root.clone())
        .unwrap_or_else(|| CGROUP_ROOT.into());
    psi_under(
        &root.join(manager.trim_start_matches('/')),
        cgroup,
        resource,
        kind,
        window,
    )
}

/// [`psi`] of `cgroup` relative to the directory `base`.
pub(crate) fn psi_under(
    base: &std::path::Path,
    cgroup: &str,
    resource: PsiResource,
    kind: PsiKind,
    window: PsiWindow,
) -> Reading {
    let dirs = expand_cgroup(base, cgroup);
    if dirs.is_empty() {
        return Reading::missing(format!("no cgroup matches `{cgroup}`"));
    }
    let file = format!("{}.pressure", resource.as_str());
    let mut best: Option<f64> = None;
    let mut first_error = None;
    let mut first_missing = None;
    for dir in dirs {
        match psi_file(&dir.join(&file), kind, window) {
            Reading::Value(v) => best = Some(best.map_or(v, |b| b.max(v))),
            Reading::Error(why) => {
                first_error.get_or_insert(why);
            }
            Reading::Missing(why) => {
                first_missing.get_or_insert(why);
            }
        }
    }
    match (best, first_error, first_missing) {
        (Some(v), _, _) => Reading::Value(v),
        (None, Some(why), _) => Reading::Error(why),
        (None, None, Some(why)) => Reading::Missing(why),
        (None, None, None) => Reading::missing(format!("no cgroup matches `{cgroup}`")),
    }
}

/// One PSI file. Absent, or refused because PSI is off, reads missing.
fn psi_file(path: &std::path::Path, kind: PsiKind, window: PsiWindow) -> Reading {
    match std::fs::read_to_string(path) {
        Ok(text) => match parse_psi(&text, kind, window) {
            Reading::Missing(why) => Reading::missing(format!("{}: {why}", path.display())),
            Reading::Error(why) => Reading::error(format!("{}: {why}", path.display())),
            value => value,
        },
        Err(e) if psi_is_absent(&e) => Reading::missing(format!("{}: {e}", path.display())),
        Err(e) => Reading::error(format!("{}: {e}", path.display())),
    }
}

/// Whether a read error means "no PSI here": no such file, or PSI disabled
/// (`EOPNOTSUPP`).
fn psi_is_absent(e: &std::io::Error) -> bool {
    const EOPNOTSUPP: i32 = 95;
    matches!(
        e.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::Unsupported
    ) || (cfg!(target_os = "linux") && e.raw_os_error() == Some(EOPNOTSUPP))
}

/// The directories under `base` that `pattern` names: its `/`-separated parts,
/// each a name or a pattern of `*` and `?`, matched against directories only.
/// `.` and empty parts stay where they are. Sorted.
fn expand_cgroup(base: &std::path::Path, pattern: &str) -> Vec<std::path::PathBuf> {
    let mut current = vec![base.to_path_buf()];
    for part in pattern.split('/').filter(|p| !p.is_empty() && *p != ".") {
        let mut next = Vec::new();
        for dir in &current {
            if part.contains(['*', '?']) {
                let Ok(entries) = std::fs::read_dir(dir) else {
                    continue;
                };
                for entry in entries.flatten() {
                    let name = entry.file_name();
                    let is_dir = entry.file_type().is_ok_and(|t| t.is_dir());
                    if is_dir && wildcard_match(part, &name.to_string_lossy()) {
                        next.push(entry.path());
                    }
                }
            } else {
                let path = dir.join(part);
                if path.is_dir() {
                    next.push(path);
                }
            }
        }
        current = next;
    }
    current.retain(|path| path.is_dir());
    current.sort();
    current
}

/// Whether `name` matches `pattern`, where `*` is any run of characters and
/// `?` any one.
fn wildcard_match(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    let (mut pi, mut ni) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ni < n.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == n[ni]) {
            pi += 1;
            ni += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some((pi, ni));
            pi += 1;
        } else if let Some((sp, sn)) = star {
            pi = sp + 1;
            ni = sn + 1;
            star = Some((sp, sn + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

// ── logind ─────────────────────────────────────────────────────────────

/// How long one `loginctl` call may run.
pub const LOGINCTL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// What logind says about this user's sessions, from one round of
/// `loginctl` calls.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Logind {
    /// Seconds the Display session has been idle (0 while active).
    pub idle_secs: Reading,
    /// Whether the Display session is locked, or why that is unknown.
    pub locked: std::result::Result<bool, Reading>,
    /// Active remote sessions.
    pub remote_sessions: Reading,
    /// Seconds since the input of the active remote session that saw input
    /// last ([`remote_idle_secs`]); missing when no active remote session
    /// shows its activity.
    pub remote_idle_secs: Reading,
}

impl Logind {
    fn all(reading: Reading) -> Self {
        Self {
            idle_secs: reading.clone(),
            locked: Err(reading.clone()),
            remote_sessions: reading.clone(),
            remote_idle_secs: reading,
        }
    }
}

/// The `KEY=value` lines of `loginctl show-*` output.
pub(crate) fn parse_properties(text: &str) -> std::collections::BTreeMap<String, String> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
        .collect()
}

/// Ask logind about this user: `loginctl show-user <uid> -p Display -p
/// Sessions`, then `show-session <id>` for each session. `now_ms` is the
/// wall clock the idle time is measured against.
pub(crate) fn logind(seams: Option<&Seams>, now_ms: u64) -> Logind {
    if !cfg!(target_os = "linux") {
        return Logind::all(Reading::missing("logind is Linux only"));
    }
    let program = seams
        .and_then(|s| s.loginctl.clone())
        .unwrap_or_else(|| "loginctl".into());
    let uid = match own_uid() {
        Ok(uid) => uid,
        Err(reading) => return Logind::all(reading),
    };
    let run = |args: &[&str]| {
        let mut cmd = std::process::Command::new(&program);
        cmd.args(args);
        super::rules::run_for_stdout(&mut cmd, LOGINCTL_TIMEOUT)
    };
    let user = match run(&["show-user", &uid, "-p", "Display", "-p", "Sessions"]) {
        Ok(out) => parse_properties(&out),
        // logind knows no session of this user at all.
        Err(Reading::Error(why)) if why.contains("not logged in") => {
            return Logind {
                idle_secs: Reading::missing("no Display session: the user is not logged in"),
                locked: Err(Reading::missing(
                    "no Display session: the user is not logged in",
                )),
                remote_sessions: Reading::Value(0.0),
                remote_idle_secs: Reading::missing("no active remote session"),
            };
        }
        Err(reading) => return Logind::all(reading),
    };
    let display = user.get("Display").cloned().unwrap_or_default();
    let sessions: Vec<String> = user
        .get("Sessions")
        .map(|s| s.split_whitespace().map(String::from).collect())
        .unwrap_or_default();
    let show = |id: &str| {
        run(&[
            "show-session",
            id,
            "-p",
            "Remote",
            "-p",
            "State",
            "-p",
            "Active",
            "-p",
            "IdleHint",
            "-p",
            "IdleSinceHint",
            "-p",
            "LockedHint",
            "-p",
            "TTY",
        ])
        .map(|out| parse_properties(&out))
    };
    let mut ids: Vec<&String> = sessions.iter().collect();
    if !display.is_empty() && !sessions.contains(&display) {
        ids.push(&display);
    }
    let mut shown = std::collections::BTreeMap::new();
    for id in ids {
        shown.insert(id.as_str(), show(id.as_str()));
    }
    let mut remote = 0u32;
    let mut remote_idle: Option<f64> = None;
    let mut remote_error = None;
    for id in &sessions {
        match &shown[id.as_str()] {
            Ok(props) => {
                if is_remote_and_active(props) {
                    remote += 1;
                    if let Some(idle) = remote_idle_secs(props, now_ms) {
                        remote_idle = Some(remote_idle.map_or(idle, |least| least.min(idle)));
                    }
                }
            }
            // A session that ended between the two calls is not counted.
            Err(Reading::Error(why)) if why.contains("No session") => {}
            Err(reading) => {
                remote_error.get_or_insert(reading.clone());
            }
        }
    }
    let remote_idle_secs = match (&remote_error, remote_idle) {
        (Some(reading), _) => reading.clone(),
        (None, Some(idle)) => Reading::Value(idle),
        (None, None) if remote == 0 => Reading::missing("no active remote session"),
        (None, None) => Reading::missing(format!(
            "no activity shown by {remote} remote session(s): no IdleSinceHint and no \
             readable TTY"
        )),
    };
    let remote_sessions = remote_error.unwrap_or(Reading::Value(f64::from(remote)));
    let (idle_secs, locked) = match shown.get(display.as_str()) {
        None => {
            let none = Reading::missing("no Display session");
            (none.clone(), Err(none))
        }
        Some(Ok(props)) => display_state(props, now_ms),
        Some(Err(reading)) => (reading.clone(), Err(reading.clone())),
    };
    Logind {
        idle_secs,
        locked,
        remote_sessions,
        remote_idle_secs,
    }
}

/// Seconds since a session's last input, from its properties, or `None`
/// when nothing shows it:
///
/// - `IdleHint=yes` with an `IdleSinceHint`: now minus `IdleSinceHint`;
/// - a `TTY` (`pts/3`): now minus the device's access time, which the
///   kernel moves when the session reads input (logind's own idle rule for
///   a TTY session), else minus `IdleSinceHint`, which logind takes from
///   that access time; an absolute `TTY` is read as it is (the test seam);
/// - no TTY, `IdleHint=no` with an `IdleSinceHint`: 0, logind tracks the
///   session's idleness and says it is active;
/// - otherwise `None`. logind reports `IdleHint=no` and `IdleSinceHint=0`
///   for a session it knows nothing about (an SSH session from Tailscale
///   has no TTY in logind), which shows no activity.
pub(crate) fn remote_idle_secs(
    props: &std::collections::BTreeMap<String, String>,
    now_ms: u64,
) -> Option<f64> {
    let now_us = now_ms.saturating_mul(1000);
    let ago = |since_us: u64| now_us.saturating_sub(since_us) as f64 / 1e6;
    let since_us = props
        .get("IdleSinceHint")
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|us| *us > 0);
    let hint = props.get("IdleHint").map(String::as_str);
    if hint == Some("yes")
        && let Some(since) = since_us
    {
        return Some(ago(since));
    }
    if let Some(tty) = props.get("TTY").filter(|t| !t.is_empty()) {
        let path = std::path::Path::new("/dev").join(tty);
        let atime_us = std::fs::metadata(path)
            .and_then(|m| m.accessed())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| u64::try_from(d.as_micros()).unwrap_or(u64::MAX));
        return atime_us.or(since_us).map(ago);
    }
    (hint == Some("no") && since_us.is_some()).then_some(0.0)
}

/// Whether a session's properties say it is remote and active.
pub(crate) fn is_remote_and_active(props: &std::collections::BTreeMap<String, String>) -> bool {
    let remote = props.get("Remote").is_some_and(|v| v == "yes");
    let active = match props.get("State") {
        Some(state) => state == "active",
        None => props.get("Active").is_some_and(|v| v == "yes"),
    };
    remote && active
}

/// Idle seconds and the lock state of the Display session's properties.
pub(crate) fn display_state(
    props: &std::collections::BTreeMap<String, String>,
    now_ms: u64,
) -> (Reading, std::result::Result<bool, Reading>) {
    let idle = match props.get("IdleHint").map(String::as_str) {
        Some("no") => Reading::Value(0.0),
        Some("yes") => match props
            .get("IdleSinceHint")
            .and_then(|v| v.parse::<u64>().ok())
        {
            Some(since_us) if since_us > 0 => {
                let now_us = now_ms.saturating_mul(1000);
                Reading::Value(now_us.saturating_sub(since_us) as f64 / 1e6)
            }
            _ => Reading::error("IdleHint=yes without an IdleSinceHint"),
        },
        Some(other) => Reading::error(format!("IdleHint={other}")),
        None => Reading::missing("logind reports no IdleHint"),
    };
    let locked = match props.get("LockedHint").map(String::as_str) {
        Some("yes") => Ok(true),
        Some("no") => Ok(false),
        Some(other) => Err(Reading::error(format!("LockedHint={other}"))),
        None => Err(Reading::missing("logind reports no LockedHint")),
    };
    (idle, locked)
}

/// This process's user id, as the owner of `/proc/self`.
fn own_uid() -> std::result::Result<String, Reading> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        std::fs::metadata("/proc/self")
            .map(|m| m.uid().to_string())
            .map_err(|e| Reading::error(format!("/proc/self: {e}")))
    }
    #[cfg(not(unix))]
    {
        Err(Reading::missing("logind is Linux only"))
    }
}

#[cfg(test)]
mod reading_tests {
    use super::*;

    #[test]
    fn a_remote_session_idles_from_its_hint_else_its_tty() {
        let props = |pairs: &[(&str, &str)]| {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        const NOW_MS: u64 = 1_800_000_000_000;
        let since = (NOW_MS - 120_000) * 1000;
        let since = since.to_string();
        // IdleHint=yes with a time.
        assert_eq!(
            remote_idle_secs(
                &props(&[("IdleHint", "yes"), ("IdleSinceHint", &since)]),
                NOW_MS
            ),
            Some(120.0)
        );
        // logind knows nothing (Tailscale SSH): no activity.
        let nothing = props(&[("IdleHint", "no"), ("IdleSinceHint", "0"), ("TTY", "")]);
        assert_eq!(remote_idle_secs(&nothing, NOW_MS), None);
        assert_eq!(remote_idle_secs(&props(&[]), NOW_MS), None);
        // Tracked and active, no TTY (a remote desktop).
        assert_eq!(
            remote_idle_secs(
                &props(&[("IdleHint", "no"), ("IdleSinceHint", &since)]),
                NOW_MS
            ),
            Some(0.0)
        );
        // A TTY: its access time, else logind's IdleSinceHint.
        let dir = tempfile::tempdir().unwrap();
        let tty = dir.path().join("pts-7");
        let file = std::fs::File::create(&tty).unwrap();
        let at = std::time::UNIX_EPOCH + std::time::Duration::from_millis(NOW_MS - 300_000);
        file.set_times(std::fs::FileTimes::new().set_accessed(at))
            .unwrap();
        let tty = tty.display().to_string();
        assert_eq!(
            remote_idle_secs(
                &props(&[("IdleHint", "no"), ("IdleSinceHint", "0"), ("TTY", &tty)]),
                NOW_MS
            ),
            Some(300.0)
        );
        let gone = dir.path().join("gone").display().to_string();
        assert_eq!(
            remote_idle_secs(
                &props(&[
                    ("IdleHint", "no"),
                    ("IdleSinceHint", &since),
                    ("TTY", &gone)
                ]),
                NOW_MS
            ),
            Some(120.0)
        );
        assert_eq!(
            remote_idle_secs(&props(&[("IdleHint", "no"), ("TTY", &gone)]), NOW_MS),
            None
        );
    }

    #[test]
    fn load1_is_the_first_loadavg_field() {
        assert_eq!(
            parse_load1("66.60 157.53 185.87 3/7664 2964137\n"),
            Reading::Value(66.6)
        );
        assert!(matches!(parse_load1(""), Reading::Error(_)));
        assert!(matches!(parse_load1("busy 1 2"), Reading::Error(_)));
    }

    #[test]
    fn cpu_count_is_at_least_one() {
        assert!(cpu_count().value().is_some_and(|n| n >= 1.0));
    }

    #[test]
    fn a_path_that_does_not_exist_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let reading = disk_free_gib(&dir.path().join("absent"));
        assert!(matches!(reading, Reading::Missing(_)), "{reading:?}");
    }

    #[cfg(unix)]
    #[test]
    fn statvfs_reads_free_space_of_a_tempdir() {
        let dir = tempfile::tempdir().unwrap();
        let reading = disk_free_gib(dir.path());
        assert!(reading.value().is_some_and(|gib| gib > 0.0), "{reading:?}");
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn load_and_ram_are_missing_off_linux() {
        assert!(matches!(load1(), Reading::Missing(_)));
        assert!(matches!(mem_available_gib(), Reading::Missing(_)));
    }

    fn fixture(rel: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/readings")
            .join(rel)
    }

    fn text(rel: &str) -> String {
        std::fs::read_to_string(fixture(rel)).unwrap()
    }

    #[test]
    fn psi_reads_every_kind_and_window_of_the_system_files() {
        let cpu = text("proc-pressure/cpu");
        for (kind, window, value) in [
            (PsiKind::Some, PsiWindow::Avg10, 1.5),
            (PsiKind::Some, PsiWindow::Avg60, 2.25),
            (PsiKind::Some, PsiWindow::Avg300, 3.0),
            (PsiKind::Full, PsiWindow::Avg10, 0.5),
            (PsiKind::Full, PsiWindow::Avg60, 0.75),
            (PsiKind::Full, PsiWindow::Avg300, 1.0),
        ] {
            assert_eq!(
                parse_psi(&cpu, kind, window),
                Reading::Value(value),
                "{kind:?} {window:?}"
            );
        }
        assert_eq!(
            parse_psi(&text("proc-pressure/io"), PsiKind::Full, PsiWindow::Avg60),
            Reading::Value(7.0)
        );
        // irq has a full line only; a 5.10 kernel's cpu file a some line only.
        let irq = text("proc-pressure/irq");
        assert_eq!(
            parse_psi(&irq, PsiKind::Full, PsiWindow::Avg10),
            Reading::Value(0.2)
        );
        assert!(matches!(
            parse_psi(&irq, PsiKind::Some, PsiWindow::Avg10),
            Reading::Missing(_)
        ));
        let old = text("proc-pressure-5.10/cpu");
        assert_eq!(
            parse_psi(&old, PsiKind::Some, PsiWindow::Avg300),
            Reading::Value(2.0)
        );
        assert!(matches!(
            parse_psi(&old, PsiKind::Full, PsiWindow::Avg10),
            Reading::Missing(_)
        ));
        assert!(matches!(
            parse_psi(
                "some avg10=x avg60=1 avg300=1 total=1\n",
                PsiKind::Some,
                PsiWindow::Avg10
            ),
            Reading::Error(_)
        ));
        assert!(matches!(
            parse_psi("some total=1\n", PsiKind::Some, PsiWindow::Avg60),
            Reading::Error(_)
        ));
    }

    #[test]
    fn the_user_manager_cgroup_comes_from_proc_self_cgroup() {
        assert_eq!(
            user_manager_cgroup(&text("proc-self-cgroup-user.txt")).as_deref(),
            Some("/user.slice/user-1000.slice/user@1000.service")
        );
        assert_eq!(
            user_manager_cgroup(&text("proc-self-cgroup-system.txt")),
            None
        );
        assert_eq!(
            user_manager_cgroup("0::/user.slice/user@x.service/a\n"),
            None
        );
        assert_eq!(user_manager_cgroup(""), None);
    }

    #[test]
    fn psi_of_a_cgroup_reads_its_file_and_a_glob_takes_the_maximum() {
        let manager = fixture("cgroup/user.slice/user-1000.slice/user@1000.service");
        let read = |cgroup: &str, resource, kind, window| {
            psi_under(&manager, cgroup, resource, kind, window)
        };
        assert_eq!(
            read(".", PsiResource::Cpu, PsiKind::Some, PsiWindow::Avg60),
            Reading::Value(6.0)
        );
        assert_eq!(
            read(
                "app.slice",
                PsiResource::Cpu,
                PsiKind::Full,
                PsiWindow::Avg300
            ),
            Reading::Value(2.0)
        );
        assert_eq!(
            read(
                "app.slice/*.scope",
                PsiResource::Cpu,
                PsiKind::Some,
                PsiWindow::Avg10
            ),
            Reading::Value(35.5),
            "the larger of app-a and app-b"
        );
        assert_eq!(
            read(
                "app.slice/app-?.scope",
                PsiResource::Cpu,
                PsiKind::Some,
                PsiWindow::Avg60
            ),
            Reading::Value(10.0)
        );
        assert_eq!(
            read("*.slice", PsiResource::Cpu, PsiKind::Some, PsiWindow::Avg10),
            Reading::Value(40.0)
        );
        // Only app-a has irq.pressure, and it has a full line only.
        assert_eq!(
            read(
                "app.slice/*.scope",
                PsiResource::Irq,
                PsiKind::Full,
                PsiWindow::Avg10
            ),
            Reading::Value(0.3)
        );
        assert!(matches!(
            read(
                "app.slice/*.scope",
                PsiResource::Irq,
                PsiKind::Some,
                PsiWindow::Avg10
            ),
            Reading::Missing(_)
        ));
        match read(
            "nothing.slice/*",
            PsiResource::Cpu,
            PsiKind::Some,
            PsiWindow::Avg10,
        ) {
            Reading::Missing(why) => assert!(why.contains("no cgroup matches"), "{why}"),
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            read(
                "app.slice",
                PsiResource::Memory,
                PsiKind::Some,
                PsiWindow::Avg10
            ),
            Reading::Missing(_)
        ));
    }

    #[test]
    fn wildcards_match_runs_and_single_characters() {
        assert!(wildcard_match("*.scope", "app-a.scope"));
        assert!(wildcard_match("app-?.scope", "app-b.scope"));
        assert!(!wildcard_match("app-?.scope", "app-bb.scope"));
        assert!(wildcard_match("a*b*c", "aXXbYYc"));
        assert!(!wildcard_match("a*b*c", "aXXbYY"));
        assert!(wildcard_match("*", ""));
        assert!(!wildcard_match("?", ""));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn psi_of_the_host_reads_the_seamed_proc_pressure() {
        let seams = Seams {
            proc_pressure: Some(fixture("proc-pressure")),
            ..Seams::default()
        };
        assert_eq!(
            psi(
                "/",
                PsiResource::Io,
                PsiKind::Some,
                PsiWindow::Avg300,
                Some(&seams)
            ),
            Reading::Value(4.25)
        );
        let empty = tempfile::tempdir().unwrap();
        let seams = Seams {
            proc_pressure: Some(empty.path().to_path_buf()),
            ..Seams::default()
        };
        assert!(matches!(
            psi(
                "/",
                PsiResource::Cpu,
                PsiKind::Some,
                PsiWindow::Avg10,
                Some(&seams)
            ),
            Reading::Missing(_)
        ));
    }

    #[test]
    fn logind_properties_give_idle_lock_and_remote() {
        let props = parse_properties(
            "Remote=no\nState=active\nActive=yes\nIdleHint=yes\nIdleSinceHint=1000000000\nLockedHint=yes\n",
        );
        let (idle, locked) = display_state(&props, 1_600_000);
        assert_eq!(idle, Reading::Value(600.0));
        assert_eq!(locked, Ok(true));
        assert!(!is_remote_and_active(&props));

        let active = parse_properties("IdleHint=no\nIdleSinceHint=0\nLockedHint=no\n");
        assert_eq!(display_state(&active, 1), (Reading::Value(0.0), Ok(false)));
        let unknown = parse_properties("IdleHint=yes\nIdleSinceHint=0\n");
        let (idle, locked) = display_state(&unknown, 1);
        assert!(matches!(idle, Reading::Error(_)));
        assert!(matches!(locked, Err(Reading::Missing(_))));

        let ssh = parse_properties("Remote=yes\nState=active\n");
        assert!(is_remote_and_active(&ssh));
        let closing = parse_properties("Remote=yes\nState=closing\nActive=yes\n");
        assert!(!is_remote_and_active(&closing));
        let old = parse_properties("Remote=yes\nActive=yes\n");
        assert!(is_remote_and_active(&old), "without State, Active decides");
    }

    #[test]
    fn seams_are_none_without_a_variable() {
        // The presence tests set seam variables while they hold this lock.
        let _env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if [CGROUP_ROOT_ENV, PROC_PRESSURE_ENV, LOGINCTL_ENV]
            .iter()
            .all(|name| std::env::var_os(name).is_none())
        {
            let _scope = allow_seams();
            assert_eq!(seams(), None);
        }
    }
}

#[cfg(test)]
mod meminfo_source_tests {
    use super::meminfo_text_from;

    /// M6: an unreadable `BLUT_MEMINFO` falls back to `/proc/meminfo`, so RAM
    /// capacity is never left unbounded by it.
    #[test]
    fn an_unreadable_named_meminfo_falls_back_to_proc() {
        let read = |path: &std::path::Path| {
            (path == std::path::Path::new("/proc/meminfo")).then(|| "proc".to_string())
        };
        assert_eq!(
            meminfo_text_from(Some("/nonexistent/meminfo".into()), read).as_deref(),
            Some("proc")
        );
        assert_eq!(meminfo_text_from(None, read).as_deref(), Some("proc"));
        assert_eq!(
            meminfo_text_from(Some("".into()), read).as_deref(),
            Some("proc")
        );
        let fixture = |path: &std::path::Path| Some(path.display().to_string());
        assert_eq!(
            meminfo_text_from(Some("/fixture".into()), fixture).as_deref(),
            Some("/fixture")
        );
    }
}
