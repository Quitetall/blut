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

#[cfg(test)]
mod reading_tests {
    use super::*;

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
}
