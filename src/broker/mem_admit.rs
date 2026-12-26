// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Memory admission (docs/PARTICIPATION.md P14, owner decision 2026-12-26):
//! what the host ledger bills a node, what it counts as committed, and what
//! it learns from a node's run.
//!
//! - **Footprint.** A node is billed [`billed_ram`]: its declared `ram=`,
//!   raised to its step's measured peak; else that peak; else
//!   `[queue.admission] default_ram`. An estimate is billed at most the RAM
//!   capacity, so only a declaration can make a node never fit. A step is
//!   the node's project and workload ([`step_key`]).
//! - **Capacity.** What BLUT may commit is `[queue.capacity] ram` when set,
//!   else the probed `MemTotal` less `[queue.admission] reserve`
//!   ([`ram_capacity`]).
//! - **Committed.** Each lease at the larger of its footprint and what its
//!   systemd units use now ([`unit_ram`], file pages not counted), plus what
//!   is in use outside them: `MemTotal - MemAvailable` ([`MemInfo::used`])
//!   less the units' use. `queue_policy::Policy::held` and
//!   `queue_policy::LeaseView::outside_ram` carry these into the decision;
//!   nothing here decides.
//! - **Learning.** When a lease is released, the node's last `usage.json`
//!   ([`last_usage`]) is recorded for its step ([`record_step`]): a clean
//!   peak as measured, an OOM kill as a bound the next run is billed above.

use std::path::{Path, PathBuf};

use super::footprint::{FootprintSource, FootprintStore};

/// What BLUT may commit of the host's RAM: `over` (`[queue.capacity] ram`)
/// as it is, else `probed_total` less `reserve`. A probe that read nothing
/// (`probed_total` 0: no `/proc/meminfo`) bounds nothing, so no node is
/// refused or held for RAM there.
pub(crate) fn ram_capacity(over: Option<u64>, probed_total: u64, reserve: u64) -> u64 {
    match (over, probed_total) {
        (Some(over), _) => over,
        (None, 0) => u64::MAX,
        (None, total) => total.saturating_sub(reserve),
    }
}

/// The RAM a node is billed: `declared` (0: none) raised to `measured`, its
/// step's measured footprint; with nothing declared, `measured`; with
/// neither, `default`. An estimate (measured or default) is billed at most
/// `capacity`, what BLUT may commit: such a node runs alone rather than
/// never, since only a declared `ram=` above the capacity can never fit.
pub(crate) fn billed_ram(declared: u64, measured: Option<u64>, default: u64, capacity: u64) -> u64 {
    let estimate = match (declared, measured.filter(|m| *m > 0)) {
        (_, Some(m)) => m,
        (0, None) => default,
        (_, None) => 0,
    };
    declared.max(estimate.min(capacity))
}

/// The footprint-store key of a step: `step|<project>|<workload>`, where the
/// workload is the node's label, else its stage name (the key `blut queue
/// estimate` reads history by). `|` in either part reads as `/`.
pub(crate) fn step_key(project: Option<&str>, label: Option<&str>, stage: &str) -> String {
    let clean = |s: &str| -> String {
        s.chars()
            .map(|c| if c == '|' || c.is_control() { '/' } else { c })
            .collect()
    };
    let workload = label.filter(|l| !l.trim().is_empty()).unwrap_or(stage);
    format!(
        "step|{}|{}",
        clean(project.unwrap_or_default()),
        clean(workload)
    )
}

/// The measured footprint of step `key` in `store`, when there is one: a
/// clean peak as it is, an OOM bound grown by a quarter (the next run must
/// get more than the last one died at).
pub(crate) fn measured(store: &FootprintStore, key: &str) -> Option<u64> {
    let entry = store.entry(key)?;
    match entry.source {
        FootprintSource::Measured if entry.ram_bytes > 0 => Some(entry.ram_bytes),
        FootprintSource::OomCorrected if entry.ram_bytes > 0 => {
            Some(entry.ram_bytes.saturating_add(entry.ram_bytes / 4))
        }
        _ => None,
    }
}

/// What one run of a node used, from its `usage.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Usage {
    /// The contained tree's peak memory, when measured.
    pub(crate) peak: Option<u64>,
    /// OOM kills in the contained tree, when known.
    pub(crate) oom_kills: Option<u64>,
    /// The command's exit code, when it wrote one: 0 is a successful run.
    pub(crate) exit_code: Option<i64>,
}

/// The `usage.json` of the last attempt of node `node_idx` (`stage`) under
/// `job_dir` (`logs/<idx>-<stage>/attempt-<n>/`, the command stages' log
/// layout); `None` when the node wrote none (a library stage) or it does
/// not parse.
pub(crate) fn last_usage(job_dir: &Path, node_idx: u32, stage: &str) -> Option<Usage> {
    let logs = job_dir.join("logs").join(format!("{node_idx}-{stage}"));
    let last = std::fs::read_dir(&logs)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name();
            let n: u32 = name.to_str()?.strip_prefix("attempt-")?.parse().ok()?;
            Some((n, e.path()))
        })
        .max_by_key(|(n, _)| *n)?
        .1;
    let body = std::fs::read(last.join("usage.json")).ok()?;
    let usage: serde_json::Value = serde_json::from_slice(&body).ok()?;
    Some(Usage {
        peak: usage.get("peak_ram_bytes").and_then(|v| v.as_u64()),
        oom_kills: usage.get("oom_kills").and_then(|v| v.as_u64()),
        exit_code: usage.get("exit_code").and_then(|v| v.as_i64()),
    })
}

/// What [`record_step`] wrote, for the caller's log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Learned {
    /// Nothing: no peak was measured, or a run that proves nothing peaked
    /// no higher than it was billed.
    Nothing,
    /// A successful run's peak, with room below its cap: the step's
    /// footprint.
    Peak(u64),
    /// A run that failed, or succeeded at its cap, peaked here: the step
    /// needs at least this, and its next run is billed above it.
    Bound(u64),
    /// An OOM kill: the bound the next run is billed above.
    Oom(u64),
}

/// The share of its cap (its declared `ram=`, the unit's `MemoryMax=`) a
/// successful run may peak at and still count as measured: one that rode
/// its cap was squeezed (the cookbooks' training footprints use the same
/// 90%).
const RODE_CAP: (u64, u64) = (9, 10);

/// Record what a node of step `key`, billed `billed` bytes and declaring
/// `declared` (0: none), used. Only a successful run (exit 0, no OOM kill)
/// that peaked below 90% of its declared cap is a measurement: the store
/// keeps the largest one, and one replaces an OOM bound. Anything else only
/// raises what the step is billed: an OOM kill as a bound at the larger of
/// its peak and its footprint; a run that failed, or succeeded at its cap,
/// as a bound at its peak when that is above what it was billed. So a run
/// that crashed early, or was killed for another reason, never lowers a
/// step below the default or an earlier bound. The store at `path` is read
/// again first, so a record from another process since is kept.
pub(crate) fn record_step(
    path: PathBuf,
    key: &str,
    billed: u64,
    declared: u64,
    usage: Usage,
) -> std::io::Result<Learned> {
    let peak = usage.peak.unwrap_or(0);
    let oom = usage.oom_kills.unwrap_or(0) > 0;
    let rode_cap =
        declared > 0 && peak.saturating_mul(RODE_CAP.1) >= declared.saturating_mul(RODE_CAP.0);
    let measured = usage.exit_code == Some(0) && !oom && !rode_cap;
    let (learned, ram, source) = if oom {
        let bound = peak.max(billed);
        (Learned::Oom(bound), bound, FootprintSource::OomCorrected)
    } else if measured && peak > 0 {
        (Learned::Peak(peak), peak, FootprintSource::Measured)
    } else if !measured && (peak > billed || (rode_cap && peak > 0)) {
        // A bound only ever raises: the store max-merges bounds, and ranks
        // a bound above a measurement.
        (Learned::Bound(peak), peak, FootprintSource::OomCorrected)
    } else {
        return Ok(Learned::Nothing);
    };
    if ram == 0 {
        return Ok(Learned::Nothing);
    }
    let mut store = FootprintStore::load_from(path);
    store.record_flat(key, ram, 0, source)?;
    Ok(learned)
}

/// One `/proc/meminfo` reading, bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemInfo {
    /// `MemTotal`.
    pub(crate) total: u64,
    /// `MemAvailable`: free memory plus what the kernel can reclaim without
    /// swapping (most of the page cache).
    pub(crate) available: u64,
}

impl MemInfo {
    /// What is in use and cannot be dropped: `MemTotal - MemAvailable`.
    pub(crate) fn used(&self) -> u64 {
        self.total.saturating_sub(self.available)
    }
}

/// Parse `/proc/meminfo` text.
pub(crate) fn parse_meminfo(text: &str) -> Option<MemInfo> {
    let kib = |key: &str| -> Option<u64> {
        text.lines().find_map(|line| {
            line.strip_prefix(key)?
                .trim()
                .strip_suffix("kB")?
                .trim()
                .parse::<u64>()
                .ok()
        })
    };
    Some(MemInfo {
        total: kib("MemTotal:")?.saturating_mul(1024),
        available: kib("MemAvailable:")?.saturating_mul(1024),
    })
}

/// The readings tests set, one per admission dir: tests of different
/// ledgers run at once.
#[cfg(test)]
static TEST_MEMINFO: std::sync::Mutex<Vec<(PathBuf, MemInfo)>> = std::sync::Mutex::new(Vec::new());

/// The file read instead of `/proc/meminfo` when set: a fixture in the same
/// format, so a test of the `blut` binary does not depend on what the host
/// has free.
pub(crate) const MEMINFO_ENV: &str = "BLUT_MEMINFO";

/// Read this host's memory, for the ledger in admission state directory
/// `dir`: `/proc/meminfo`, or the file `$BLUT_MEMINFO` names. Under
/// `cfg(test)` there is no live reading unless a test set one for `dir`
/// ([`set_meminfo_for_test`]): a unit test must not depend on what the host
/// has free, nor see another test's reading.
pub(crate) fn read_meminfo(dir: &Path) -> Option<MemInfo> {
    #[cfg(test)]
    {
        TEST_MEMINFO
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .rev()
            .find(|(at, _)| at == dir)
            .map(|(_, info)| *info)
    }
    #[cfg(not(test))]
    {
        let _ = dir;
        let path = std::env::var_os(MEMINFO_ENV)
            .filter(|p| !p.is_empty())
            .map_or_else(|| PathBuf::from("/proc/meminfo"), PathBuf::from);
        parse_meminfo(&std::fs::read_to_string(path).ok()?)
    }
}

/// Make [`read_meminfo`] return `info` to the ledger in `dir` until the
/// guard drops.
#[cfg(test)]
pub(crate) fn set_meminfo_for_test(dir: &Path, info: MemInfo) -> impl Drop + use<> {
    struct Reset(PathBuf, MemInfo);
    impl Drop for Reset {
        fn drop(&mut self) {
            let mut readings = TEST_MEMINFO.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(at) = readings
                .iter()
                .rposition(|(dir, info)| *dir == self.0 && *info == self.1)
            {
                readings.remove(at);
            }
        }
    }
    TEST_MEMINFO
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push((dir.to_path_buf(), info));
    Reset(dir.to_path_buf(), info)
}

/// The cgroup path of `slice` under the user manager: `blut-ci.slice` is
/// `blut.slice/blut-ci.slice`, as systemd nests a slice under the one its
/// name's dash-prefix names. A unit started with no slice is in `app.slice`.
pub(crate) fn slice_path(slice: Option<&str>) -> String {
    let slice = slice.unwrap_or("app.slice");
    let stem = slice.strip_suffix(".slice").unwrap_or(slice);
    let parts: Vec<&str> = stem.split('-').collect();
    (1..=parts.len())
        .map(|n| format!("{}.slice", parts[..n].join("-")))
        .collect::<Vec<_>>()
        .join("/")
}

/// What the processes of a cgroup use now, bytes: `memory.current` less its
/// file pages (`active_file` and `inactive_file` of `memory.stat`), which
/// the kernel can drop and `MemAvailable` already counts as available.
/// `None` when the cgroup is gone or unreadable.
pub(crate) fn cgroup_ram(dir: &Path) -> Option<u64> {
    let current: u64 = std::fs::read_to_string(dir.join("memory.current"))
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let stat = std::fs::read_to_string(dir.join("memory.stat")).ok()?;
    let field = |key: &str| -> u64 {
        stat.lines()
            .find_map(|line| {
                let (name, value) = line.split_once(' ')?;
                (name == key).then(|| value.trim().parse().ok())?
            })
            .unwrap_or(0)
    };
    Some(current.saturating_sub(field("active_file").saturating_add(field("inactive_file"))))
}

/// Where [`unit_ram`] reads: the cgroup mount and the user manager's cgroup
/// under it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UnitRoots {
    pub(crate) cgroup: PathBuf,
    pub(crate) manager: String,
}

impl UnitRoots {
    /// This host's: `/sys/fs/cgroup` and the manager of this process's
    /// login session; `None` without a systemd user manager. `None` under
    /// `cfg(test)`, where no unit's use is read unless a test says where.
    pub(crate) fn host() -> Option<Self> {
        #[cfg(test)]
        {
            None
        }
        #[cfg(not(test))]
        {
            let manager = super::presence_caps::manager_cgroup(Path::new("/proc")).ok()?;
            Some(Self {
                cgroup: PathBuf::from("/sys/fs/cgroup"),
                manager,
            })
        }
    }
}

/// What the systemd user units `units` (names without `.service`) in
/// `slice` use now, summed; `None` when none of them could be read (none
/// recorded, all gone, or another backend ran the node).
pub(crate) fn unit_ram(roots: &UnitRoots, slice: Option<&str>, units: &[String]) -> Option<u64> {
    let base = roots
        .cgroup
        .join(roots.manager.trim_start_matches('/'))
        .join(slice_path(slice));
    units
        .iter()
        .filter_map(|unit| cgroup_ram(&base.join(format!("{unit}.service"))))
        .reduce(u64::saturating_add)
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    #[test]
    fn the_capacity_is_the_override_else_the_probe_less_the_reserve() {
        assert_eq!(ram_capacity(None, 62 * G, 2 * G), 60 * G);
        assert_eq!(ram_capacity(Some(8 * G), 62 * G, 2 * G), 8 * G);
        assert_eq!(ram_capacity(None, G, 2 * G), 0);
        assert_eq!(ram_capacity(None, 0, 2 * G), u64::MAX, "no probe, no bound");
    }

    #[test]
    fn a_node_is_billed_its_declaration_raised_to_its_measured_peak_else_the_default() {
        const CAP: u64 = 60 * G;
        // Nothing known: the default.
        assert_eq!(billed_ram(0, None, 2 * G, CAP), 2 * G);
        assert_eq!(billed_ram(0, Some(0), 2 * G, CAP), 2 * G);
        // Measured only: the measurement, below the default too.
        assert_eq!(billed_ram(0, Some(G / 2), 2 * G, CAP), G / 2);
        // Declared: never lowered by a measurement, raised by an overrun.
        assert_eq!(billed_ram(4 * G, Some(G), 2 * G, CAP), 4 * G);
        assert_eq!(billed_ram(4 * G, Some(6 * G), 2 * G, CAP), 6 * G);
        assert_eq!(billed_ram(4 * G, None, 2 * G, CAP), 4 * G);
        // An estimate is billed at most the capacity (the node runs alone);
        // a declaration is not (it can never fit, and is refused).
        assert_eq!(billed_ram(0, None, 2 * G, G), G);
        assert_eq!(billed_ram(0, Some(70 * G), 2 * G, CAP), CAP);
        assert_eq!(billed_ram(4 * G, Some(70 * G), 2 * G, CAP), CAP);
        assert_eq!(billed_ram(70 * G, Some(G), 2 * G, CAP), 70 * G);
    }

    #[test]
    fn a_step_is_its_project_and_label_else_stage() {
        assert_eq!(
            step_key(Some("github.com/o/r"), Some("build"), "command"),
            "step|github.com/o/r|build"
        );
        assert_eq!(step_key(None, None, "command"), "step||command");
        assert_eq!(step_key(None, Some("  "), "command"), "step||command");
        assert_eq!(step_key(Some("a|b"), Some("x|y"), "s"), "step|a/b|x/y");
    }

    #[test]
    fn an_overrun_raises_the_footprint_the_next_run_is_billed() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("footprints.json");
        let key = step_key(None, Some("build"), "command");
        let load = || FootprintStore::load_from(path.clone());
        assert_eq!(measured(&load(), &key), None);
        // First run, billed the 2G default, peaked at 5G: billed 5G next.
        assert_eq!(
            record_step(
                path.clone(),
                &key,
                2 * G,
                0,
                Usage {
                    peak: Some(5 * G),
                    oom_kills: Some(0),
                    exit_code: Some(0),
                }
            )
            .unwrap(),
            Learned::Peak(5 * G)
        );
        assert_eq!(billed_ram(0, measured(&load(), &key), 2 * G, 60 * G), 5 * G);
        // A smaller clean run keeps the largest clean peak.
        record_step(
            path.clone(),
            &key,
            5 * G,
            0,
            Usage {
                peak: Some(G),
                oom_kills: Some(0),
                exit_code: Some(0),
            },
        )
        .unwrap();
        assert_eq!(measured(&load(), &key), Some(5 * G));
        // An OOM kill at 6G: the next run gets more than it died at.
        assert_eq!(
            record_step(
                path.clone(),
                &key,
                5 * G,
                0,
                Usage {
                    peak: Some(6 * G),
                    oom_kills: Some(1),
                    exit_code: Some(137),
                }
            )
            .unwrap(),
            Learned::Oom(6 * G)
        );
        let next = measured(&load(), &key).unwrap();
        assert!(next > 6 * G, "{next}");
        // A declared need below it is raised too.
        assert_eq!(billed_ram(4 * G, Some(next), 2 * G, 60 * G), next);
        // Nothing measured: nothing recorded.
        assert_eq!(
            record_step(
                path.clone(),
                &key,
                G,
                0,
                Usage {
                    peak: None,
                    oom_kills: None,
                    exit_code: None,
                }
            )
            .unwrap(),
            Learned::Nothing
        );
    }

    #[test]
    fn last_usage_reads_the_last_attempt() {
        let td = tempfile::tempdir().unwrap();
        let logs = td.path().join("logs/3-command");
        for (n, peak) in [(1, 100), (2, 200), (10, 1000)] {
            let dir = logs.join(format!("attempt-{n}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join("usage.json"),
                format!(r#"{{"peak_ram_bytes":{peak},"oom_kills":0,"exit_code":0,"wall_ms":1}}"#),
            )
            .unwrap();
        }
        assert_eq!(
            last_usage(td.path(), 3, "command"),
            Some(Usage {
                peak: Some(1000),
                oom_kills: Some(0),
                exit_code: Some(0),
            })
        );
        assert_eq!(last_usage(td.path(), 4, "command"), None);
    }

    #[test]
    fn a_run_that_failed_or_rode_its_cap_only_raises_its_steps_footprint() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("footprints.json");
        let key = step_key(None, Some("build"), "command");
        let load = || FootprintStore::load_from(path.clone());
        let run = |billed: u64, declared: u64, peak: u64, exit: Option<i64>| {
            record_step(
                path.clone(),
                &key,
                billed,
                declared,
                Usage {
                    peak: Some(peak),
                    oom_kills: Some(0),
                    exit_code: exit,
                },
            )
            .unwrap()
        };
        // Failed early, or with no exit code, below the 2G default: nothing
        // is recorded, so the next run is still billed the default.
        assert_eq!(run(2 * G, 0, G / 4, Some(1)), Learned::Nothing);
        assert_eq!(run(2 * G, 0, G / 4, None), Learned::Nothing);
        assert_eq!(measured(&load(), &key), None);
        assert_eq!(billed_ram(0, measured(&load(), &key), 2 * G, 60 * G), 2 * G);
        // Failed above what it was billed: a bound the next run is billed
        // above.
        assert_eq!(run(2 * G, 0, 3 * G, Some(1)), Learned::Bound(3 * G));
        let bound = measured(&load(), &key).unwrap();
        assert!(bound > 3 * G, "{bound}");
        // A later failure lower down does not lower it.
        assert_eq!(run(bound, 0, G, Some(2)), Learned::Nothing);
        assert_eq!(measured(&load(), &key), Some(bound));
        // A successful run at its cap (declared 4G, peak 3.8G) was squeezed:
        // a bound, never a measurement that replaces the one above.
        let squeezed = 4 * G - G / 5;
        assert_eq!(
            run(bound, 4 * G, squeezed, Some(0)),
            Learned::Bound(squeezed)
        );
        assert!(measured(&load(), &key).unwrap() >= bound);
        // A successful run with room below its cap is the measurement, and
        // it may bring the step down from a bound.
        assert_eq!(run(bound, 4 * G, G, Some(0)), Learned::Peak(G));
        assert_eq!(measured(&load(), &key), Some(G));
    }

    #[test]
    fn meminfo_used_leaves_out_what_the_kernel_can_reclaim() {
        let info = parse_meminfo(
            "MemTotal:       65536000 kB\nMemFree:          100000 kB\n\
             MemAvailable:   16384000 kB\nCached:        40000000 kB\n",
        )
        .unwrap();
        assert_eq!(info.total, 65_536_000 * 1024);
        assert_eq!(info.used(), (65_536_000 - 16_384_000) * 1024);
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn slices_nest_by_their_dash_prefix() {
        assert_eq!(slice_path(None), "app.slice");
        assert_eq!(slice_path(Some("ci.slice")), "ci.slice");
        assert_eq!(
            slice_path(Some("blut-ci.slice")),
            "blut.slice/blut-ci.slice"
        );
    }

    #[test]
    fn a_units_use_leaves_out_its_file_pages() {
        let td = tempfile::tempdir().unwrap();
        let roots = UnitRoots {
            cgroup: td.path().to_path_buf(),
            manager: "/user.slice/user-1000.slice/user@1000.service".into(),
        };
        let unit = td
            .path()
            .join("user.slice/user-1000.slice/user@1000.service/ci.slice/blut-1-2.service");
        std::fs::create_dir_all(&unit).unwrap();
        std::fs::write(unit.join("memory.current"), format!("{}\n", 5 * G)).unwrap();
        std::fs::write(
            unit.join("memory.stat"),
            format!(
                "anon {}\nfile {}\nactive_file {}\ninactive_file {}\n",
                3 * G,
                2 * G,
                G,
                G
            ),
        )
        .unwrap();
        let units = vec!["blut-1-2".to_string(), "gone".to_string()];
        assert_eq!(unit_ram(&roots, Some("ci.slice"), &units), Some(3 * G));
        assert_eq!(unit_ram(&roots, None, &units), None, "not in app.slice");
        assert_eq!(unit_ram(&roots, Some("ci.slice"), &[]), None);
    }
}
