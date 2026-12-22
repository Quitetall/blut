// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Participation caps (PT-CAP, docs/PARTICIPATION.md P2, P4, P5): the
//! `cpu`, `ram` and `io` of the presence profile in force, applied as
//! operating-system limits on the slice that holds BLUT's work, live. The
//! kernel enforces them; they are never admission resources (only `gpu`
//! stays an admission cap, in `presence::envelope_holds`).
//!
//! **BLUT's drop-ins.** Each capped property is one drop-in file of BLUT's
//! own, `<slice>.d/40-blut-participation-<Property>.conf` in the user
//! manager's runtime control directory (`$XDG_RUNTIME_DIR/systemd/
//! user.control`, where `systemctl --user set-property --runtime` writes
//! too), put in force by `systemctl --user daemon-reload`. The files are the
//! record of what BLUT applied: any BLUT process sees them, whatever its
//! state directory, and like a runtime property they go at reboot. Lifting a
//! cap removes its file, so the slice falls back to the owner's own
//! configuration (its unit file and drop-ins). BLUT never writes `infinity`
//! or an empty reset, never runs `set-property`, and never touches a file it
//! did not name.
//!
//! **Precedence.** systemd reads drop-ins in file-name order, the last
//! assignment winning. `40-` sorts before `50-<Property>.conf`, the name
//! `set-property` gives, so the owner's own `set-property --runtime` on a
//! capped property beats BLUT's cap and stays in force across BLUT's reloads.
//! Such a drop-in is reported (`foreign`), and so is any cap the slice does
//! not show after the reload. BLUT's cap beats the slice's unit file.
//!
//! **Each tick** ([`tick_caps`]) reconciles the live slice, not a state
//! file. It reads BLUT's drop-ins on the target slice and `systemctl --user
//! show` (the properties, `MemoryCurrent`, `DropInPaths`, `NeedDaemonReload`),
//! writes and removes drop-ins until they are what the profile in force
//! wants, reloads once when a file changed or the manager has not loaded
//! them as they are, and checks that the slice then shows BLUT's values.
//! Caps left by another state directory, or by a process whose state is
//! gone, are lifted the same way. `participation.json` (in the admission
//! state directory) reports the last tick and names the slice, so that a
//! changed target has BLUT's drop-ins lifted from the old slice first.
//!
//! - `cpu`: `CPUQuota=` (the ceiling), and `CPUWeight=` for the floor of a
//!   range ([`CpuShare::floor_weight`], best effort).
//! - `io`: `IOWeight=`.
//! - `ram`: `MemoryHigh=` (seven eighths of the cap) and `MemoryMax=`.
//!   Raising or removing a cap changes both at one reload. Lowering one
//!   never kills: `MemoryHigh=` at once, so the kernel reclaims and
//!   throttles; `MemoryMax=` only once the slice's `MemoryCurrent` is at or
//!   below the cap. Until then the cap is pending, and the tick freezes
//!   batch work (S2c) to get there.
//!
//! A profile without caps lifts every cap BLUT set on the slice, and so does
//! turning `[presence]` off. With no caps configured and nothing applied
//! before, nothing is called and nothing is written: the default does not
//! limit (P1).
//!
//! The slice is `[presence] slice` when set, else the common slice of the
//! capped classes' `[queue.slices]` targets (`blut-ci.slice` and
//! `blut-batch.slice` give `blut.slice`). Work of a class with no slice runs
//! in `app.slice` beside the desktop, so capping it is refused, and so is a
//! slice that would hold interactive work.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use blut_types::admission::QueueClass;
use blut_types::sched::PresenceState;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::config::broker::BrokerConfig;
use crate::config::broker::presence::{PresenceConfig, SliceCaps};

/// What the last tick did, in the admission state directory.
pub(crate) const CAPS_FILE: &str = "participation.json";
/// `schema` of [`CAPS_FILE`].
pub(crate) const CAPS_SCHEMA: &str = "blut.participation/v1";
/// The `events.jsonl` kind written when BLUT's drop-ins change.
pub(crate) const EVENT_PRESENCE_CAPS: &str = "presence_caps";
/// The file-name prefix of BLUT's drop-ins: `<prefix><Property>.conf`.
pub(crate) const DROP_IN_PREFIX: &str = "40-blut-participation-";
/// The bound of one `systemctl show`.
const CALL: Duration = Duration::from_secs(5);
/// The bound of one `systemctl --user daemon-reload`.
const RELOAD: Duration = Duration::from_secs(30);

const CPU_QUOTA: &str = "CPUQuota";
const CPU_WEIGHT: &str = "CPUWeight";
const IO_WEIGHT: &str = "IOWeight";
const MEMORY_HIGH: &str = "MemoryHigh";
const MEMORY_MAX: &str = "MemoryMax";

/// Every property this module caps.
pub(crate) const PROPERTIES: [&str; 5] =
    [CPU_QUOTA, CPU_WEIGHT, IO_WEIGHT, MEMORY_HIGH, MEMORY_MAX];

/// What `systemctl show` calls `property`: `CPUQuota=` reads back as
/// `CPUQuotaPerSecUSec`.
fn shown_as(property: &str) -> &str {
    match property {
        CPU_QUOTA => "CPUQuotaPerSecUSec",
        other => other,
    }
}

/// `MemoryHigh=` for a `ram` cap: seven eighths of it, so the kernel
/// reclaims and throttles before `MemoryMax=` is reached.
pub(crate) fn memory_high(ram: u64) -> u64 {
    ram - ram / 8
}

/// The CPUs `cpu = "40%"` is a share of.
pub(crate) fn machine_cpus() -> u32 {
    std::thread::available_parallelism()
        .map(|n| u32::try_from(n.get()).unwrap_or(u32::MAX))
        .unwrap_or(1)
}

/// The properties `caps` sets on a machine of `cpus` CPUs; a property not
/// in the map is left to the owner's configuration.
pub(crate) fn wanted(caps: &SliceCaps, cpus: u32) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if let Some(cpu) = &caps.cpu {
        out.insert(CPU_QUOTA.to_string(), format!("{}%", cpu.quota_pct(cpus)));
        if let Some(weight) = cpu.floor_weight() {
            out.insert(CPU_WEIGHT.to_string(), weight.to_string());
        }
    }
    if let Some(io) = caps.io_weight {
        out.insert(IO_WEIGHT.to_string(), io.to_string());
    }
    if let Some(ram) = caps.ram_bytes {
        out.insert(MEMORY_HIGH.to_string(), memory_high(ram).to_string());
        out.insert(MEMORY_MAX.to_string(), ram.to_string());
    }
    out
}

/// Whether any profile of `cfg` sets a participation cap.
pub(crate) fn configured(cfg: &PresenceConfig) -> bool {
    cfg.is_enabled() && cfg.profiles().any(|(_, p)| !p.slice_caps.is_empty())
}

/// The stem of a slice name and its ancestors, outermost first:
/// `blut-ci.slice` gives `["blut", "blut-ci"]`.
fn ancestors(slice: &str) -> Vec<String> {
    let stem = slice.strip_suffix(".slice").unwrap_or(slice);
    let parts: Vec<&str> = stem.split('-').collect();
    (1..=parts.len()).map(|n| parts[..n].join("-")).collect()
}

/// The slice the participation caps of `cfg` go on: `None` when no profile
/// sets one; an error that says what to configure when the slice cannot be
/// derived or would hold interactive work.
pub(crate) fn target_slice(cfg: &BrokerConfig) -> Result<Option<String>, String> {
    let pcfg = &cfg.presence;
    if !configured(pcfg) {
        return Ok(None);
    }
    let slice = match &pcfg.slice {
        Some(slice) => slice.clone(),
        None => {
            let mut classes = BTreeSet::new();
            for (_, profile) in pcfg.profiles() {
                if !profile.slice_caps.is_empty() {
                    classes.extend(profile.classes.iter().copied());
                }
            }
            let mut slices = Vec::new();
            for class in &classes {
                match crate::config::broker::pools::slice_for(cfg, *class) {
                    Some(slice) => slices.push(slice),
                    None => {
                        return Err(format!(
                            "class {class} has no [queue.slices] entry, so its work runs in \
                             app.slice beside the desktop: map it (for example \
                             {class} = \"blut-{class}.slice\") or set [presence] slice"
                        ));
                    }
                }
            }
            let mut common: Option<Vec<String>> = None;
            for slice in &slices {
                let chain = ancestors(slice);
                common = Some(match common {
                    None => chain,
                    Some(prev) => prev
                        .into_iter()
                        .zip(chain)
                        .take_while(|(a, b)| a == b)
                        .map(|(a, _)| a)
                        .collect(),
                });
            }
            match common.and_then(|c| c.last().cloned()) {
                Some(stem) => format!("{stem}.slice"),
                None => {
                    return Err(format!(
                        "the capped classes run in {} with no common parent slice: map them \
                         under one (blut-ci.slice and blut-batch.slice sit under blut.slice) \
                         or set [presence] slice",
                        slices.join(" and ")
                    ));
                }
            }
        }
    };
    if let Some(interactive) = crate::config::broker::pools::slice_for(cfg, QueueClass::Interactive)
    {
        let stem = slice.strip_suffix(".slice").unwrap_or(&slice).to_string();
        if ancestors(&interactive).contains(&stem) {
            return Err(format!(
                "{slice} holds interactive work ({interactive}), which is never capped: map \
                 interactive elsewhere or set [presence] slice"
            ));
        }
    }
    Ok(Some(slice))
}

// ── BLUT's drop-ins ─────────────────────────────────────────────────────

/// The user manager's runtime control directory,
/// `$XDG_RUNTIME_DIR/systemd/user.control`: first in its unit search path,
/// and where `systemctl --user set-property --runtime` writes.
pub(crate) fn control_dir() -> Result<PathBuf, String> {
    std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(|dir| PathBuf::from(dir).join("systemd").join("user.control"))
        .ok_or_else(|| {
            "XDG_RUNTIME_DIR is not set, so the user manager's runtime control directory \
             is unknown"
                .to_string()
        })
}

/// `<control>/<slice>.d`, for a slice name that cannot leave `control`.
fn slice_dir(control: &Path, slice: &str) -> Result<PathBuf, String> {
    let stem = slice.strip_suffix(".slice").unwrap_or_default();
    if stem.is_empty() || stem.starts_with('.') || slice.contains(['/', '\\']) {
        return Err(format!("{slice:?} is not a slice name"));
    }
    Ok(control.join(format!("{slice}.d")))
}

/// The file name of BLUT's drop-in for `property`.
fn drop_in_name(property: &str) -> String {
    format!("{DROP_IN_PREFIX}{property}.conf")
}

/// The property of a BLUT drop-in's file name; `None` for any other file.
fn blut_property(name: &str) -> Option<&str> {
    name.strip_prefix(DROP_IN_PREFIX)?
        .strip_suffix(".conf")
        .filter(|p| !p.is_empty())
}

/// What a drop-in's text assigns `property` (the last assignment wins).
fn assigned<'a>(text: &'a str, property: &str) -> Option<&'a str> {
    text.lines()
        .filter_map(|l| l.trim().strip_prefix(property)?.strip_prefix('='))
        .next_back()
        .map(str::trim)
}

/// BLUT's drop-ins on `slice` under `control`: each property and the value
/// its file assigns. None there is an empty map.
pub(crate) fn read_drop_ins(
    control: &Path,
    slice: &str,
) -> Result<BTreeMap<String, String>, String> {
    let dir = slice_dir(control, slice)?;
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(e) => return Err(format!("read {}: {e}", dir.display())),
    };
    let mut out = BTreeMap::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("read {}: {e}", dir.display()))?;
        let name = entry.file_name();
        let Some(property) = name.to_str().and_then(blut_property) else {
            continue;
        };
        let path = entry.path();
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        out.insert(
            property.to_string(),
            assigned(&text, property).unwrap_or_default().to_string(),
        );
    }
    Ok(out)
}

/// Write BLUT's drop-in assigning `property=value` on `slice`: a temp file
/// beside it (not `*.conf`, so the manager never reads it), then a rename.
pub(crate) fn write_drop_in(
    control: &Path,
    slice: &str,
    property: &str,
    value: &str,
) -> Result<(), String> {
    let dir = slice_dir(control, slice)?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let name = drop_in_name(property);
    let path = dir.join(&name);
    let tmp = dir.join(format!(".{name}.{}.tmp", std::process::id()));
    let body = format!(
        "# Written by BLUT's presence tick (PT-CAP, docs/HOST_SCHEDULING.md): the\n\
         # participation cap of the profile in force. BLUT removes this file when\n\
         # the profile no longer caps {property}. Do not edit.\n\
         [Slice]\n{property}={value}\n"
    );
    std::fs::write(&tmp, body)
        .and_then(|()| std::fs::rename(&tmp, &path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("write {}: {e}", path.display())
        })
}

/// Remove BLUT's drop-in of `property` on `slice`; one already gone is no
/// error.
pub(crate) fn remove_drop_in(control: &Path, slice: &str, property: &str) -> Result<(), String> {
    let path = slice_dir(control, slice)?.join(drop_in_name(property));
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("remove {}: {e}", path.display())),
    }
}

/// The `set-property --runtime` drop-ins of the capped properties on
/// `slice` (`50-<Property>.conf`), each as `<file>: <Property>=<value>`.
/// They are the owner's, or were left by a BLUT that set caps with
/// `set-property`; BLUT never removes them, and each beats BLUT's cap.
pub(crate) fn foreign_drop_ins(control: &Path, slice: &str) -> Vec<String> {
    let Ok(dir) = slice_dir(control, slice) else {
        return Vec::new();
    };
    PROPERTIES
        .iter()
        .filter_map(|property| {
            let path = dir.join(format!("50-{property}.conf"));
            let text = std::fs::read_to_string(&path).ok()?;
            Some(format!(
                "{}: {property}={}",
                path.display(),
                assigned(&text, property).unwrap_or_default()
            ))
        })
        .collect()
}

// ── The live slice ──────────────────────────────────────────────────────

/// What [`Live`] asks `systemctl show` for.
const SHOWN: [&str; 8] = [
    "CPUQuotaPerSecUSec",
    CPU_WEIGHT,
    IO_WEIGHT,
    MEMORY_HIGH,
    MEMORY_MAX,
    "MemoryCurrent",
    "DropInPaths",
    "NeedDaemonReload",
];

/// What `systemctl --user show` printed for a slice.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Live {
    /// Each property printed, by `systemctl show`'s name.
    pub(crate) values: BTreeMap<String, String>,
}

impl Live {
    pub(crate) fn parse(text: &str) -> Self {
        Self {
            values: super::probe::parse_properties(text),
        }
    }

    /// What the slice shows for `property` (BLUT's name for it).
    fn get(&self, property: &str) -> Option<&str> {
        self.values.get(shown_as(property)).map(String::as_str)
    }

    fn memory_current(&self) -> Result<u64, String> {
        parse_memory_current(self.values.get("MemoryCurrent").map(String::as_str))
    }

    /// The capped properties as the slice shows them, by `systemctl show`'s
    /// names.
    fn caps(&self) -> BTreeMap<String, String> {
        PROPERTIES
            .iter()
            .filter_map(|p| Some((shown_as(p).to_string(), self.get(p)?.to_string())))
            .collect()
    }

    /// The properties of the BLUT drop-ins the manager has loaded
    /// (`DropInPaths`).
    fn loaded(&self) -> BTreeSet<String> {
        self.values
            .get("DropInPaths")
            .map(|paths| {
                paths
                    .split_whitespace()
                    .filter_map(|p| Path::new(p).file_name()?.to_str())
                    .filter_map(blut_property)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Whether a reload would put BLUT's drop-ins in force as they are on
    /// disk: the manager says the slice's drop-ins changed since it loaded
    /// them (`NeedDaemonReload=yes`), and one it loaded is gone, one on disk
    /// is not loaded, or the slice does not show one. Without
    /// `NeedDaemonReload` a reload would change nothing (a manager that does
    /// not read this control directory), so it is not asked for again.
    fn stale(&self, on_disk: &BTreeMap<String, String>) -> bool {
        let need_reload = self.values.get("NeedDaemonReload").map(String::as_str) == Some("yes");
        need_reload
            && (self.loaded() != on_disk.keys().cloned().collect::<BTreeSet<_>>()
                || on_disk.iter().any(|(p, v)| !in_force(p, v, self.get(p))))
    }
}

/// A timespan as `systemctl show` prints one (`400ms`, `12.800000s`,
/// `1min 16.800000s`), in microseconds; `None` for `infinity` and for text
/// that is not one.
pub(crate) fn parse_timespan_usec(text: &str) -> Option<u64> {
    let text = text.trim();
    if text.is_empty() || text == "infinity" {
        return None;
    }
    let mut total: u64 = 0;
    for word in text.split_whitespace() {
        let at = word.find(|c: char| !(c.is_ascii_digit() || c == '.'))?;
        let (number, unit) = word.split_at(at);
        let scale: u64 = match unit {
            "us" | "usec" | "µs" => 1,
            "ms" | "msec" => 1_000,
            "s" | "sec" => 1_000_000,
            "min" | "m" => 60_000_000,
            "h" | "hr" => 3_600_000_000,
            "d" => 86_400_000_000,
            "w" => 604_800_000_000,
            _ => return None,
        };
        let (whole, frac) = number.split_once('.').unwrap_or((number, ""));
        if whole.is_empty() && frac.is_empty() {
            return None;
        }
        let whole: u64 = if whole.is_empty() {
            0
        } else {
            whole.parse().ok()?
        };
        let mut part = whole.checked_mul(scale)?;
        let mut place = scale;
        for digit in frac.chars() {
            place /= 10;
            part = part.checked_add(u64::from(digit.to_digit(10)?) * place)?;
        }
        total = total.checked_add(part)?;
    }
    Some(total)
}

/// Whether `shown` (what `systemctl show` printed) is `value` of `property`
/// as BLUT wrote it: `CPUQuota=1280%` shows as `12.800000s`, the rest as
/// written.
pub(crate) fn in_force(property: &str, value: &str, shown: Option<&str>) -> bool {
    let Some(shown) = shown.map(str::trim) else {
        return false;
    };
    if property == CPU_QUOTA {
        let pct = value
            .trim()
            .strip_suffix('%')
            .and_then(|p| p.trim().parse::<u64>().ok());
        return match (pct, parse_timespan_usec(shown)) {
            (Some(pct), Some(usec)) => pct.checked_mul(10_000) == Some(usec),
            _ => false,
        };
    }
    value.trim() == shown
}

/// `MemoryCurrent` as `systemctl show` prints it: bytes, or `[not set]`
/// for a slice that holds nothing (0).
pub(crate) fn parse_memory_current(raw: Option<&str>) -> Result<u64, String> {
    match raw.map(str::trim) {
        Some("[not set]") | Some("") => Ok(0),
        Some(v) => v
            .parse::<u64>()
            .map_err(|_| format!("MemoryCurrent reads {v:?}")),
        None => Err("no MemoryCurrent".into()),
    }
}

// ── What is applied ─────────────────────────────────────────────────────

/// `participation.json`: what the last tick found and did.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Applied {
    pub(crate) schema: String,
    /// The profile whose caps were applied (`present`, `away`), or `off`.
    pub(crate) profile: String,
    /// The slice BLUT caps; a later target has BLUT's drop-ins lifted here
    /// first.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) slice: Option<String>,
    /// BLUT's drop-ins on the slice after the tick: each property and its
    /// value. A property not here is the owner's.
    pub(crate) properties: BTreeMap<String, String>,
    /// A lowered `MemoryMax=` (bytes) not yet set: the slice used more.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) pending_memory_max: Option<u64>,
    /// The slice's `MemoryCurrent` when a lowered cap last read it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) memory_current: Option<u64>,
    /// The capped properties as the slice showed them after the tick, by
    /// `systemctl show`'s names.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) live: BTreeMap<String, String>,
    /// [`foreign_drop_ins`] of the slice.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) foreign: Vec<String>,
    /// A daemon-reload failed: BLUT's drop-ins are not all in force, and the
    /// next tick reloads.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) reload_pending: bool,
    /// What failed in the last tick.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) errors: Vec<String>,
    pub(crate) at_unix_ms: u64,
}

/// `participation.json` of `dir`, when there is a readable one.
pub(crate) fn load(dir: &Path) -> Option<Applied> {
    let bytes = std::fs::read(dir.join(CAPS_FILE)).ok()?;
    serde_json::from_slice::<Applied>(&bytes)
        .ok()
        .filter(|a| a.schema == CAPS_SCHEMA)
}

fn store(dir: &Path, applied: &Applied) -> anyhow::Result<()> {
    let mut applied = applied.clone();
    applied.schema = CAPS_SCHEMA.to_string();
    let body = serde_json::to_vec_pretty(&applied)?;
    let tmp = dir.join(format!(".{CAPS_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, dir.join(CAPS_FILE)).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(())
}

// ── Setting them ────────────────────────────────────────────────────────

/// How the caps reach the user manager: [`UserManager`] on a host, a fake
/// in tests. BLUT's drop-ins are files in its control directory; the
/// manager is asked to reload and to show a slice.
pub(crate) trait SliceControl {
    /// BLUT's drop-ins on `slice` ([`read_drop_ins`]).
    fn drop_ins(&mut self, slice: &str) -> Result<BTreeMap<String, String>, String>;
    /// The `set-property` drop-ins of the capped properties on `slice`
    /// ([`foreign_drop_ins`]).
    fn foreign(&mut self, slice: &str) -> Vec<String>;
    /// Write BLUT's drop-in assigning `property=value` on `slice`.
    fn write(&mut self, slice: &str, property: &str, value: &str) -> Result<(), String>;
    /// Remove BLUT's drop-in of `property` on `slice`.
    fn remove(&mut self, slice: &str, property: &str) -> Result<(), String>;
    /// `systemctl --user daemon-reload`.
    fn reload(&mut self) -> Result<(), String>;
    /// `systemctl --user show` of `slice` ([`SHOWN`]).
    fn show(&mut self, slice: &str) -> Result<Live, String>;
}

/// The user manager of this session: drop-ins in [`control_dir`], and
/// `$BLUT_SYSTEMCTL` (a test shim) or `systemctl`, each call bounded.
pub(crate) struct UserManager {
    control: Result<PathBuf, String>,
}

impl UserManager {
    pub(crate) fn from_env() -> Self {
        Self {
            control: control_dir(),
        }
    }

    fn control(&self) -> Result<&Path, String> {
        self.control.as_deref().map_err(Clone::clone)
    }
}

impl SliceControl for UserManager {
    fn drop_ins(&mut self, slice: &str) -> Result<BTreeMap<String, String>, String> {
        read_drop_ins(self.control()?, slice)
    }

    fn foreign(&mut self, slice: &str) -> Vec<String> {
        self.control()
            .map(|control| foreign_drop_ins(control, slice))
            .unwrap_or_default()
    }

    fn write(&mut self, slice: &str, property: &str, value: &str) -> Result<(), String> {
        write_drop_in(self.control()?, slice, property, value)
    }

    fn remove(&mut self, slice: &str, property: &str) -> Result<(), String> {
        remove_drop_in(self.control()?, slice, property)
    }

    fn reload(&mut self) -> Result<(), String> {
        let mut cmd = crate::jobs::systemctl_command();
        cmd.args(["--user", "daemon-reload"]);
        super::rules::run_for_stdout(&mut cmd, RELOAD)
            .map(|_| ())
            .map_err(|r| reading_text(&r))
    }

    fn show(&mut self, slice: &str) -> Result<Live, String> {
        let mut cmd = crate::jobs::systemctl_command();
        cmd.args(["--user", "show"]);
        for property in SHOWN {
            cmd.args(["-p", property]);
        }
        cmd.args(["--", slice]);
        let out = super::rules::run_for_stdout(&mut cmd, CALL).map_err(|r| reading_text(&r))?;
        Ok(Live::parse(&out))
    }
}

fn reading_text(r: &super::rules::Reading) -> String {
    match r {
        super::rules::Reading::Missing(why) | super::rules::Reading::Error(why) => why.clone(),
        super::rules::Reading::Value(v) => v.to_string(),
    }
}

/// What one application did.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(crate) struct CapsReport {
    /// The profile in force, or `off`.
    pub(crate) profile: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) slice: Option<String>,
    /// What the profile wants.
    pub(crate) wanted: BTreeMap<String, String>,
    /// BLUT's drop-ins after this tick.
    pub(crate) applied: BTreeMap<String, String>,
    /// The changes made, in order (or that would be made, on a dry run):
    /// `<slice> <Property>=<value>` a drop-in written, `<slice> <Property>
    /// lifted` one removed, and `daemon-reload`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) changes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) pending_memory_max: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) memory_current: Option<u64>,
    /// The capped properties as the slice shows them.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) live: BTreeMap<String, String>,
    /// [`foreign_drop_ins`] of the slice.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) foreign: Vec<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) reload_pending: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) errors: Vec<String>,
}

impl CapsReport {
    /// The slice uses more memory than the lowered cap allows: `MemoryMax=`
    /// waits, and the tick may freeze batch work.
    pub(crate) fn memory_over(&self) -> bool {
        self.pending_memory_max.is_some()
    }
}

/// What one [`converge`] did.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Converged {
    /// The record after it.
    pub(crate) next: Applied,
    /// [`CapsReport::changes`].
    pub(crate) changes: Vec<String>,
    /// BLUT's drop-ins on the target before it.
    pub(crate) before: BTreeMap<String, String>,
    /// A drop-in was written or removed (on a dry run: would be).
    pub(crate) changed: bool,
}

impl Converged {
    /// Lift every BLUT drop-in on `old`, a slice no longer the target; what
    /// is left there.
    fn lift_all(
        &mut self,
        ctl: &mut dyn SliceControl,
        old: &str,
        recorded: &BTreeMap<String, String>,
        dry_run: bool,
    ) -> BTreeMap<String, String> {
        let on_disk = match ctl.drop_ins(old) {
            Ok(on_disk) => on_disk,
            Err(e) => {
                self.next
                    .errors
                    .push(format!("read BLUT's drop-ins on {old}: {e}"));
                return recorded.clone();
            }
        };
        let mut left = on_disk.clone();
        for property in on_disk.keys() {
            self.lift(ctl, old, property, &mut left, dry_run);
        }
        left
    }

    /// Write BLUT's drop-in of `property` on `slice`, recording it in
    /// `applied`.
    fn write(
        &mut self,
        ctl: &mut dyn SliceControl,
        slice: &str,
        property: &str,
        value: &str,
        applied: &mut BTreeMap<String, String>,
        dry_run: bool,
    ) {
        self.changes.push(format!("{slice} {property}={value}"));
        let done = if dry_run {
            Ok(())
        } else {
            ctl.write(slice, property, value)
        };
        match done {
            Ok(()) => {
                applied.insert(property.to_string(), value.to_string());
                self.changed = true;
            }
            Err(e) => self
                .next
                .errors
                .push(format!("write {property}={value} on {slice}: {e}")),
        }
    }

    /// Remove BLUT's drop-in of `property` on `slice`, dropping it from
    /// `applied`.
    fn lift(
        &mut self,
        ctl: &mut dyn SliceControl,
        slice: &str,
        property: &str,
        applied: &mut BTreeMap<String, String>,
        dry_run: bool,
    ) {
        self.changes.push(format!("{slice} {property} lifted"));
        let done = if dry_run {
            Ok(())
        } else {
            ctl.remove(slice, property)
        };
        match done {
            Ok(()) => {
                applied.remove(property);
                self.changed = true;
            }
            Err(e) => self
                .next
                .errors
                .push(format!("lift {property} on {slice}: {e}")),
        }
    }

    /// Reload when a drop-in changed, a reload failed before, or the
    /// manager has not loaded BLUT's drop-ins as they are (`stale`). True
    /// when it reloaded.
    fn reload(
        &mut self,
        prev: &Applied,
        ctl: &mut dyn SliceControl,
        stale: bool,
        dry_run: bool,
    ) -> bool {
        if !(self.changed || prev.reload_pending || stale) {
            return false;
        }
        self.changes.push("daemon-reload".into());
        if dry_run {
            return false;
        }
        match ctl.reload() {
            Ok(()) => true,
            Err(e) => {
                self.next.reload_pending = true;
                self.next.errors.push(format!(
                    "daemon-reload: {e}; BLUT's drop-ins take effect at the next reload"
                ));
                false
            }
        }
    }
}

/// The drop-ins `wanted` comes to on a slice with `on_disk` and `live`:
/// every property as wanted, except a lowered `MemoryMax`, which waits
/// (the one on disk, if any, stays) until the slice's `MemoryCurrent` fits.
fn desired(
    wanted: &BTreeMap<String, String>,
    on_disk: &BTreeMap<String, String>,
    live: Option<&Live>,
    next: &mut Applied,
) -> BTreeMap<String, String> {
    let mut out = wanted.clone();
    let parse = |v: Option<&String>| v.and_then(|v| v.parse::<u64>().ok());
    let Some(cap) = parse(wanted.get(MEMORY_MAX)) else {
        return out;
    };
    if parse(on_disk.get(MEMORY_MAX)).is_some_and(|have| cap >= have) {
        // Raised: never below what the slice could already use.
        return out;
    }
    let fits = match live.map(Live::memory_current) {
        Some(Ok(current)) => {
            next.memory_current = Some(current);
            current <= cap
        }
        Some(Err(e)) => {
            next.errors.push(format!("read MemoryCurrent: {e}"));
            false
        }
        // The show failed, and said so.
        None => false,
    };
    if !fits {
        next.pending_memory_max = Some(cap);
        match on_disk.get(MEMORY_MAX) {
            Some(old) => out.insert(MEMORY_MAX.to_string(), old.clone()),
            None => out.remove(MEMORY_MAX),
        };
    }
    out
}

/// Bring BLUT's drop-ins to `wanted` on `target` with `ctl`, whatever
/// `prev` says: the order of the module docs. `prev` only names a slice
/// whose drop-ins to lift when the target moved, and a reload owed. A dry
/// run reads the drop-ins and the slice, and writes, removes and reloads
/// nothing; its changes are what it would do.
pub(crate) fn converge(
    prev: &Applied,
    profile: &str,
    target: Option<&str>,
    wanted: &BTreeMap<String, String>,
    ctl: &mut dyn SliceControl,
    dry_run: bool,
    now_ms: u64,
) -> Converged {
    let mut c = Converged {
        next: Applied {
            schema: CAPS_SCHEMA.to_string(),
            profile: profile.to_string(),
            at_unix_ms: now_ms,
            ..Applied::default()
        },
        ..Converged::default()
    };
    // A slice no longer the target: lift BLUT's drop-ins there first.
    if let Some(old) = prev.slice.as_deref().filter(|old| Some(*old) != target) {
        let left = c.lift_all(ctl, old, &prev.properties, dry_run);
        if !left.is_empty() {
            // Kept, to be lifted at the next tick.
            c.next.slice = Some(old.to_string());
            c.next.properties = left;
            c.reload(prev, ctl, false, dry_run);
            return c;
        }
    }
    let Some(slice) = target else {
        c.reload(prev, ctl, false, dry_run);
        return c;
    };
    c.next.slice = Some(slice.to_string());
    let live = match ctl.show(slice) {
        Ok(live) => Some(live),
        Err(e) => {
            c.next.errors.push(format!("read {slice}: {e}"));
            None
        }
    };
    c.next.foreign = ctl.foreign(slice);
    let on_disk = match ctl.drop_ins(slice) {
        Ok(on_disk) => on_disk,
        Err(e) => {
            c.next
                .errors
                .push(format!("read BLUT's drop-ins on {slice}: {e}"));
            c.reload(prev, ctl, false, dry_run);
            return c;
        }
    };
    c.before = on_disk.clone();
    let desired = desired(wanted, &on_disk, live.as_ref(), &mut c.next);
    let mut applied = on_disk.clone();
    for (property, value) in &desired {
        if on_disk.get(property) != Some(value) {
            c.write(ctl, slice, property, value, &mut applied, dry_run);
        }
    }
    for property in on_disk.keys().filter(|p| !desired.contains_key(*p)) {
        c.lift(ctl, slice, property, &mut applied, dry_run);
    }
    c.next.properties = applied;
    let stale = live.as_ref().is_some_and(|l| l.stale(&on_disk));
    let reloaded = c.reload(prev, ctl, stale, dry_run);
    let after = if reloaded {
        match ctl.show(slice) {
            Ok(live) => Some(live),
            Err(e) => {
                c.next.errors.push(format!("read {slice}: {e}"));
                None
            }
        }
    } else {
        live
    };
    let Some(after) = after else {
        return c;
    };
    c.next.live = after.caps();
    if dry_run || c.next.reload_pending {
        return c;
    }
    // Each cap BLUT applied must be in force.
    let loaded = after.loaded();
    for (property, value) in &c.next.properties {
        let shown = after.get(property);
        if in_force(property, value, shown) {
            continue;
        }
        let why = if loaded.contains(property) {
            "a drop-in that sorts after BLUT's overrides it"
        } else {
            "the user manager has not loaded BLUT's drop-in (is $XDG_RUNTIME_DIR its \
             runtime directory?)"
        };
        c.next.errors.push(format!(
            "{slice} shows {}={}, not BLUT's {property}={value}: {why} (DropInPaths: {})",
            shown_as(property),
            shown.unwrap_or("nothing"),
            after
                .values
                .get("DropInPaths")
                .map_or("unknown", String::as_str)
        ));
    }
    c
}

/// The participation caps of one tick: the profile of `state`, or the one
/// an active `trigger` selects (PT-GAME), (`None` while `[presence]` is off)
/// converged on the target slice ([`converge`]), written to [`CAPS_FILE`],
/// with a [`EVENT_PRESENCE_CAPS`] event when a drop-in changed. `None` when
/// there is nothing to do: no caps configured and none applied. A dry run
/// reads the drop-ins and the slice but changes nothing; its `changes` are
/// what it would do.
pub(crate) fn tick_caps(
    dir: &Path,
    cfg: &BrokerConfig,
    state: Option<PresenceState>,
    trigger: Option<&str>,
    dry_run: bool,
    ctl: &mut dyn SliceControl,
    now_ms: u64,
) -> Option<CapsReport> {
    let prev = load(dir);
    let pcfg = &cfg.presence;
    let enabled = state.is_some() && configured(pcfg);
    if !enabled
        && prev
            .as_ref()
            .is_none_or(|p| p.properties.is_empty() && !p.reload_pending)
    {
        if prev.is_some() && !dry_run {
            let _ = std::fs::remove_file(dir.join(CAPS_FILE));
        }
        return None;
    }
    let prev = prev.unwrap_or_default();
    let (name, want, target, slice_error) = match state {
        Some(state) if enabled => {
            let (name, profile) = pcfg.profile_for(state, trigger);
            match target_slice(cfg) {
                Ok(target) => (
                    name,
                    wanted(&profile.slice_caps, machine_cpus()),
                    target,
                    None,
                ),
                // The caps cannot go anywhere: lift what is applied.
                Err(e) => (name, BTreeMap::new(), None, Some(e)),
            }
        }
        _ => ("off", BTreeMap::new(), None, None),
    };

    let c = converge(&prev, name, target.as_deref(), &want, ctl, dry_run, now_ms);
    let mut next = c.next;
    if let Some(e) = slice_error {
        next.errors.insert(0, format!("participation slice: {e}"));
    }
    let report = CapsReport {
        profile: name.to_string(),
        slice: next.slice.clone().or(target),
        wanted: want,
        applied: next.properties.clone(),
        changes: c.changes.clone(),
        pending_memory_max: next.pending_memory_max,
        memory_current: next.memory_current,
        live: next.live.clone(),
        foreign: next.foreign.clone(),
        reload_pending: next.reload_pending,
        errors: next.errors.clone(),
    };
    if dry_run {
        return Some(report);
    }
    if c.changed {
        super::ledger::append_event(
            dir,
            json!({
                "at_ms": now_ms,
                "event": EVENT_PRESENCE_CAPS,
                "profile": name,
                "slice": next.slice.clone().or_else(|| prev.slice.clone()),
                "from": c.before,
                "to": next.properties,
                "changes": c.changes,
                "pending_memory_max": next.pending_memory_max,
            }),
        );
    }
    if name == "off" && next.properties.is_empty() && next.errors.is_empty() && !next.reload_pending
    {
        let _ = std::fs::remove_file(dir.join(CAPS_FILE));
    } else if let Err(e) = store(dir, &next) {
        let mut report = report;
        report.errors.push(format!("write {CAPS_FILE}: {e:#}"));
        return Some(report);
    }
    Some(report)
}

// ── What `blut host show` prints ────────────────────────────────────────

/// The participation part of `blut host show`: the profile in force, the
/// slice, what it wants and what is applied. `None` while `[presence]` is
/// off and nothing is applied. Reads files only.
pub(crate) fn host_view(
    dir: Option<&Path>,
    cfg: &BrokerConfig,
    now_ms: u64,
) -> Option<serde_json::Value> {
    let applied = dir.and_then(load);
    let pcfg = &cfg.presence;
    if !pcfg.is_enabled() && applied.is_none() {
        return None;
    }
    let eff = match dir {
        Some(dir) if pcfg.is_enabled() => Some(super::presence::effective(dir, pcfg, now_ms)),
        _ => None,
    };
    let state = eff.as_ref().map(|e| e.state);
    let source = eff.as_ref().map(|e| e.source.clone()).unwrap_or_default();
    let frozen = eff.as_ref().map_or(0, |e| e.frozen);
    let (profile, wanted_now) = match &eff {
        Some(eff) => {
            let (name, profile) = eff.profile(pcfg);
            (name, wanted(&profile.slice_caps, machine_cpus()))
        }
        None => ("off", BTreeMap::new()),
    };
    let target = target_slice(cfg);
    let mut view = json!({
        "profile": profile,
        "state": state.map(PresenceState::as_str),
        "source": source,
        "slice": target.as_ref().ok().cloned().flatten(),
        "wanted": wanted_now,
        "applied": applied.as_ref().map(|a| &a.properties),
        "applied_profile": applied.as_ref().map(|a| &a.profile),
        "applied_slice": applied.as_ref().and_then(|a| a.slice.as_ref()),
        "pending_memory_max": applied.as_ref().and_then(|a| a.pending_memory_max),
        "memory_current": applied.as_ref().and_then(|a| a.memory_current),
        "live": applied.as_ref().map(|a| &a.live),
        "foreign": applied.as_ref().map(|a| a.foreign.clone()).unwrap_or_default(),
        "reload_pending": applied.as_ref().is_some_and(|a| a.reload_pending),
        "errors": applied.as_ref().map(|a| a.errors.clone()).unwrap_or_default(),
        "applied_at_unix_ms": applied.as_ref().map(|a| a.at_unix_ms),
        "frozen": frozen,
    });
    if let Some(t) = eff.as_ref().and_then(|e| e.trigger.as_ref()) {
        view["trigger"] = json!({
            "trigger": t.trigger,
            "since_unix_ms": t.since_unix_ms,
            "why": t.why,
        });
    }
    if let Err(e) = target {
        view["slice_error"] = json!(e);
    }
    Some(view)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::broker::presence::{CpuCeiling, CpuShare};

    /// What one load of a slice read: the values in force, and each drop-in
    /// file with its text.
    type Loaded = (BTreeMap<String, String>, Vec<(String, String)>);

    /// The user manager as far as PT-CAP sees it, over a temp control
    /// directory: a slice's properties are its unit file (`base`), then the
    /// drop-ins in the control directory in file-name order, as read at the
    /// last load (the first call about the slice, then each reload).
    struct Fake {
        control: tempfile::TempDir,
        base: BTreeMap<String, String>,
        /// What the last load read, per slice.
        loaded: BTreeMap<String, Loaded>,
        memory: u64,
        calls: Vec<String>,
        fail_reload: bool,
        /// A manager whose search path lacks the control directory.
        blind: bool,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                control: tempfile::tempdir().unwrap(),
                base: BTreeMap::new(),
                loaded: BTreeMap::new(),
                memory: 0,
                calls: Vec::new(),
                fail_reload: false,
                blind: false,
            }
        }

        fn control(&self) -> &Path {
            self.control.path()
        }

        /// The drop-ins of `slice`, in the order the manager reads them.
        fn files(&self, slice: &str) -> Vec<(String, String)> {
            if self.blind {
                return Vec::new();
            }
            let dir = self.control().join(format!("{slice}.d"));
            let mut out: Vec<(String, String)> = std::fs::read_dir(&dir)
                .map(|entries| {
                    entries
                        .filter_map(Result::ok)
                        .map(|e| e.path())
                        .filter(|p| p.extension().is_some_and(|x| x == "conf"))
                        .map(|p| {
                            let text = std::fs::read_to_string(&p).unwrap();
                            (p.display().to_string(), text)
                        })
                        .collect()
                })
                .unwrap_or_default();
            out.sort();
            out
        }

        fn load(&mut self, slice: &str) {
            let files = self.files(slice);
            let mut values = self.base.clone();
            for (_, text) in &files {
                for line in text.lines() {
                    let Some((k, v)) = line.split_once('=') else {
                        continue;
                    };
                    if k.chars().all(|c| c.is_ascii_alphabetic()) {
                        if v.is_empty() {
                            values.remove(k);
                        } else {
                            values.insert(k.to_string(), v.to_string());
                        }
                    }
                }
            }
            self.loaded.insert(slice.to_string(), (values, files));
        }

        /// What the slice has in force.
        fn in_force(&mut self, slice: &str) -> BTreeMap<String, String> {
            if !self.loaded.contains_key(slice) {
                self.load(slice);
            }
            self.loaded[slice].0.clone()
        }

        /// A file the owner put in the control directory.
        fn owner_drop_in(&self, slice: &str, name: &str, text: &str) {
            let dir = self.control().join(format!("{slice}.d"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join(name), text).unwrap();
        }
    }

    /// `usec` as `systemctl show` prints a timespan.
    fn timespan(usec: u64) -> String {
        let (min, rest) = (usec / 60_000_000, usec % 60_000_000);
        let mut out = String::new();
        if min > 0 {
            out.push_str(&format!("{min}min"));
            if rest == 0 {
                return out;
            }
            out.push(' ');
        }
        if rest >= 1_000_000 {
            let (s, f) = (rest / 1_000_000, rest % 1_000_000);
            if f == 0 {
                out.push_str(&format!("{s}s"));
            } else {
                out.push_str(&format!("{s}.{f:06}s"));
            }
        } else if rest >= 1_000 {
            out.push_str(&format!("{}ms", rest / 1_000));
        } else {
            out.push_str(&format!("{rest}us"));
        }
        out
    }

    impl SliceControl for Fake {
        fn drop_ins(&mut self, slice: &str) -> Result<BTreeMap<String, String>, String> {
            read_drop_ins(self.control(), slice)
        }

        fn foreign(&mut self, slice: &str) -> Vec<String> {
            foreign_drop_ins(self.control(), slice)
        }

        fn write(&mut self, slice: &str, property: &str, value: &str) -> Result<(), String> {
            self.calls.push(format!("write {slice} {property}={value}"));
            write_drop_in(self.control(), slice, property, value)
        }

        fn remove(&mut self, slice: &str, property: &str) -> Result<(), String> {
            self.calls.push(format!("remove {slice} {property}"));
            remove_drop_in(self.control(), slice, property)
        }

        fn reload(&mut self) -> Result<(), String> {
            self.calls.push("daemon-reload".into());
            if self.fail_reload {
                return Err("refused".into());
            }
            let slices: Vec<String> = self.loaded.keys().cloned().collect();
            for slice in slices {
                self.load(&slice);
            }
            Ok(())
        }

        fn show(&mut self, slice: &str) -> Result<Live, String> {
            self.calls.push(format!("show {slice}"));
            let values = self.in_force(slice);
            let need_reload = self.files(slice) != self.loaded[slice].1;
            let mut text = String::new();
            let quota = values
                .get(CPU_QUOTA)
                .and_then(|v| v.strip_suffix('%')?.parse::<u64>().ok())
                .map_or_else(|| "infinity".to_string(), |pct| timespan(pct * 10_000));
            text.push_str(&format!("CPUQuotaPerSecUSec={quota}\n"));
            for (p, default) in [
                (CPU_WEIGHT, "[not set]"),
                (IO_WEIGHT, "[not set]"),
                (MEMORY_HIGH, "infinity"),
                (MEMORY_MAX, "infinity"),
            ] {
                let v = values.get(p).map_or(default, String::as_str);
                text.push_str(&format!("{p}={v}\n"));
            }
            text.push_str(&format!("MemoryCurrent={}\n", self.memory));
            let paths: Vec<&str> = self.loaded[slice]
                .1
                .iter()
                .map(|(p, _)| p.as_str())
                .collect();
            text.push_str(&format!("DropInPaths={}\n", paths.join(" ")));
            text.push_str(&format!(
                "NeedDaemonReload={}\n",
                if need_reload { "yes" } else { "no" }
            ));
            Ok(Live::parse(&text))
        }
    }

    const G: u64 = 1 << 30;

    fn present() -> SliceCaps {
        SliceCaps::new()
            .with_cpu(Some(
                CpuShare::new(CpuCeiling::Percent(40.0)).with_floor_pct(Some(10.0)),
            ))
            .with_ram_bytes(Some(6 * G))
            .with_io_weight(Some(50))
    }

    fn tick(fake: &mut Fake, prev: &Applied, want: &BTreeMap<String, String>) -> Converged {
        converge(prev, "p", Some("b.slice"), want, fake, false, 1)
    }

    /// Every value BLUT wrote to a drop-in, by file name.
    fn written(fake: &Fake, slice: &str) -> BTreeMap<String, String> {
        read_drop_ins(fake.control(), slice).unwrap()
    }

    #[test]
    fn wanted_maps_each_cap_to_its_property() {
        let w = wanted(&present(), 32);
        assert_eq!(w["CPUQuota"], "1280%");
        // 10 / 90 * 230 = 25.6, rounded up.
        assert_eq!(w["CPUWeight"], "26");
        assert_eq!(w["IOWeight"], "50");
        assert_eq!(w["MemoryMax"], (6 * G).to_string());
        assert_eq!(w["MemoryHigh"], (6 * G - 6 * G / 8).to_string());
        assert!(wanted(&SliceCaps::new(), 32).is_empty());
        let cores = SliceCaps::new().with_cpu(Some(CpuShare::new(CpuCeiling::Cores(2.5))));
        let w = wanted(&cores, 32);
        assert_eq!(w["CPUQuota"], "250%");
        assert!(!w.contains_key("CPUWeight"), "no floor, no weight");
    }

    #[test]
    fn blut_names_its_own_drop_ins_and_sorts_before_set_property() {
        assert_eq!(
            blut_property("40-blut-participation-CPUQuota.conf"),
            Some("CPUQuota")
        );
        for other in [
            "50-CPUQuota.conf",
            "override.conf",
            "40-blut-participation-.conf",
            ".40-blut-participation-CPUQuota.conf.7.tmp",
        ] {
            assert_eq!(blut_property(other), None, "{other}");
        }
        // systemd reads drop-ins in strcmp order: the owner's set-property
        // drop-in comes after BLUT's, so it wins.
        for p in PROPERTIES {
            assert!(drop_in_name(p).as_str() < format!("50-{p}.conf").as_str());
        }
        let control = tempfile::tempdir().unwrap();
        for bad in ["../x.slice", "a/b.slice", ".slice", "x.service"] {
            assert!(write_drop_in(control.path(), bad, "CPUQuota", "1%").is_err());
        }
    }

    #[test]
    fn timespans_read_as_systemctl_prints_them() {
        for (text, usec) in [
            ("400ms", Some(400_000)),
            ("1s", Some(1_000_000)),
            ("12.800000s", Some(12_800_000)),
            ("1min 16.800000s", Some(76_800_000)),
            ("2min", Some(120_000_000)),
            ("1.500000ms", Some(1_500)),
            ("infinity", None),
            ("", None),
            ("12 parsecs", None),
        ] {
            assert_eq!(parse_timespan_usec(text), usec, "{text}");
        }
        assert!(in_force("CPUQuota", "1280%", Some("12.800000s")));
        assert!(!in_force("CPUQuota", "1280%", Some("infinity")));
        assert!(in_force("MemoryHigh", "5637144576", Some("5637144576")));
        assert!(!in_force("MemoryHigh", "5637144576", Some("infinity")));
        assert!(!in_force("IOWeight", "50", None));
    }

    #[test]
    fn caps_are_blut_drop_ins_put_in_force_by_one_reload() {
        let want = wanted(&present(), 4);
        let mut fake = Fake::new();
        let c = tick(&mut fake, &Applied::default(), &want);
        assert_eq!(c.next.properties, want);
        assert_eq!(written(&fake, "b.slice"), want);
        assert_eq!(
            fake.calls.iter().filter(|c| *c == "daemon-reload").count(),
            1
        );
        assert!(c.next.errors.is_empty(), "{:?}", c.next.errors);
        let text = std::fs::read_to_string(
            fake.control()
                .join("b.slice.d/40-blut-participation-CPUQuota.conf"),
        )
        .unwrap();
        assert!(text.contains("[Slice]\nCPUQuota=160%\n"), "{text}");
        assert_eq!(c.next.live["CPUQuotaPerSecUSec"], "1.600000s");
        assert_eq!(c.next.live["MemoryMax"], (6 * G).to_string());

        // Steady: one show, nothing written, no reload.
        fake.calls.clear();
        let d = tick(&mut fake, &c.next, &want);
        assert_eq!(fake.calls, ["show b.slice"]);
        assert!(!d.changed && d.changes.is_empty());
        assert_eq!(d.next.properties, want);
    }

    #[test]
    fn lowering_memory_sets_high_then_waits_for_usage_before_max() {
        let want = wanted(&present(), 4);
        let mut fake = Fake::new();
        fake.memory = 7 * G;
        let a = tick(&mut fake, &Applied::default(), &want);
        assert!(
            a.changes
                .contains(&format!("b.slice MemoryHigh={}", memory_high(6 * G)))
        );
        assert_eq!(a.next.pending_memory_max, Some(6 * G));
        assert_eq!(a.next.memory_current, Some(7 * G));
        assert!(
            !a.next.properties.contains_key("MemoryMax"),
            "never below usage"
        );
        assert!(!written(&fake, "b.slice").contains_key("MemoryMax"));
        assert_eq!(fake.in_force("b.slice").get("MemoryMax"), None);

        // Usage fell: MemoryMax now, and one more reload.
        fake.memory = 5 * G;
        fake.calls.clear();
        let b = tick(&mut fake, &a.next, &want);
        assert_eq!(
            b.changes,
            [
                format!("b.slice MemoryMax={}", 6 * G),
                "daemon-reload".into()
            ]
        );
        assert_eq!(b.next.pending_memory_max, None);
        assert_eq!(b.next.properties, want);
        assert_eq!(fake.in_force("b.slice")["MemoryMax"], (6 * G).to_string());

        // Lowered again, 6G to 4G with 5G in use: the 6G MemoryMax stays.
        let lower = wanted(&SliceCaps::new().with_ram_bytes(Some(4 * G)), 4);
        let c = tick(&mut fake, &b.next, &lower);
        assert_eq!(c.next.properties["MemoryMax"], (6 * G).to_string());
        assert_eq!(c.next.pending_memory_max, Some(4 * G));
    }

    /// Bug 2 of the 2026-12-20 bake-off: a lifted cap was written as
    /// `MemoryHigh=infinity` (and `CPUWeight=`), which beat the owner's own
    /// `MemoryHigh=40G` and `CPUWeight=20` in the slice's unit file.
    #[test]
    fn lifting_a_cap_restores_the_owners_own_limits() {
        let mut fake = Fake::new();
        fake.base = BTreeMap::from([
            ("CPUWeight".to_string(), "20".to_string()),
            ("MemoryHigh".to_string(), (40 * G).to_string()),
        ]);
        let want = wanted(&present(), 4);
        let a = tick(&mut fake, &Applied::default(), &want);
        assert_eq!(
            fake.in_force("b.slice")["MemoryHigh"],
            memory_high(6 * G).to_string()
        );
        assert_eq!(fake.in_force("b.slice")["CPUWeight"], "26");

        let b = tick(&mut fake, &a.next, &BTreeMap::new());
        assert!(
            written(&fake, "b.slice").is_empty(),
            "every BLUT drop-in removed"
        );
        assert!(b.next.properties.is_empty());
        let now = fake.in_force("b.slice");
        assert_eq!(now["MemoryHigh"], (40 * G).to_string(), "the owner's limit");
        assert_eq!(now["CPUWeight"], "20", "the owner's weight");
        assert!(!now.contains_key("CPUQuota") && !now.contains_key("MemoryMax"));
        assert!(
            fake.calls
                .iter()
                .all(|c| !c.contains("infinity") && !c.ends_with('=')),
            "nothing is reset by value: {:?}",
            fake.calls
        );
        assert!(b.next.errors.is_empty(), "{:?}", b.next.errors);
    }

    /// Bug 1 of the 2026-12-20 bake-off: caps applied from another state
    /// directory (here: no record at all) were never lifted, because the
    /// tick compared only with its own `participation.json`.
    #[test]
    fn caps_left_by_another_state_dir_are_lifted() {
        let mut fake = Fake::new();
        let want = wanted(&present(), 4);
        tick(&mut fake, &Applied::default(), &want);
        assert!(!written(&fake, "b.slice").is_empty());

        // A tick with no record of them, wanting nothing.
        let c = tick(&mut fake, &Applied::default(), &BTreeMap::new());
        assert_eq!(c.before, want, "found on the slice, not in a record");
        assert!(written(&fake, "b.slice").is_empty());
        assert!(fake.in_force("b.slice").is_empty(), "nothing capped");
        assert!(c.changed);

        // And one wanting other caps replaces them.
        tick(&mut fake, &Applied::default(), &want);
        let io = BTreeMap::from([("IOWeight".to_string(), "20".to_string())]);
        let d = tick(&mut fake, &Applied::default(), &io);
        assert_eq!(written(&fake, "b.slice"), io);
        assert_eq!(fake.in_force("b.slice"), io);
        assert_eq!(d.next.properties, io);
    }

    /// The owner's own `set-property --runtime` drop-in is never written
    /// over or removed; it beats BLUT's cap, which is reported.
    #[test]
    fn the_owners_set_property_drop_in_is_kept_and_wins() {
        let mut fake = Fake::new();
        let owner = "[Slice]\nIOWeight=80\n";
        fake.owner_drop_in("b.slice", "50-IOWeight.conf", owner);
        let want = BTreeMap::from([("IOWeight".to_string(), "50".to_string())]);
        let a = tick(&mut fake, &Applied::default(), &want);
        assert_eq!(fake.in_force("b.slice")["IOWeight"], "80");
        assert_eq!(a.next.foreign.len(), 1, "{:?}", a.next.foreign);
        assert!(a.next.foreign[0].ends_with("50-IOWeight.conf: IOWeight=80"));
        assert!(
            a.next
                .errors
                .iter()
                .any(|e| e.contains("IOWeight=80") && e.contains("not BLUT's IOWeight=50")),
            "{:?}",
            a.next.errors
        );
        // Steady with the override: no reload loop.
        fake.calls.clear();
        tick(&mut fake, &a.next, &want);
        assert_eq!(fake.calls, ["show b.slice"]);
        // Lifted: the owner's file is as it was.
        tick(&mut fake, &a.next, &BTreeMap::new());
        let path = fake.control().join("b.slice.d/50-IOWeight.conf");
        assert_eq!(std::fs::read_to_string(path).unwrap(), owner);
        assert_eq!(fake.in_force("b.slice")["IOWeight"], "80");
    }

    #[test]
    fn a_failed_reload_is_retried_at_the_next_tick() {
        let want = BTreeMap::from([("IOWeight".to_string(), "20".to_string())]);
        let mut fake = Fake::new();
        fake.fail_reload = true;
        let a = tick(&mut fake, &Applied::default(), &want);
        assert!(a.next.reload_pending);
        assert!(
            a.next.errors[0].contains("daemon-reload"),
            "{:?}",
            a.next.errors
        );
        assert_eq!(fake.in_force("b.slice").get("IOWeight"), None);

        fake.fail_reload = false;
        fake.calls.clear();
        let b = tick(&mut fake, &a.next, &want);
        assert_eq!(
            b.changes,
            ["daemon-reload"],
            "nothing to write, a reload owed"
        );
        assert!(!b.next.reload_pending && b.next.errors.is_empty());
        assert_eq!(fake.in_force("b.slice")["IOWeight"], "20");
    }

    /// A process wrote BLUT's drop-ins and died before its reload: the
    /// next tick, with no record of it, sees the manager has not loaded
    /// them and reloads.
    #[test]
    fn drop_ins_the_manager_has_not_loaded_are_reloaded() {
        let want = BTreeMap::from([("IOWeight".to_string(), "20".to_string())]);
        let mut fake = Fake::new();
        fake.in_force("b.slice");
        write_drop_in(fake.control(), "b.slice", "IOWeight", "20").unwrap();
        let c = tick(&mut fake, &Applied::default(), &want);
        assert_eq!(c.changes, ["daemon-reload"]);
        assert_eq!(fake.in_force("b.slice")["IOWeight"], "20");
    }

    /// A manager that does not read the control directory (another
    /// `$XDG_RUNTIME_DIR`) never loads BLUT's drop-ins: reported each tick,
    /// and not reloaded for again.
    #[test]
    fn a_manager_that_cannot_see_the_drop_ins_is_not_reloaded_in_a_loop() {
        let want = BTreeMap::from([("IOWeight".to_string(), "20".to_string())]);
        let mut fake = Fake::new();
        fake.blind = true;
        let a = tick(&mut fake, &Applied::default(), &want);
        assert!(
            a.next.errors.iter().any(|e| e.contains("has not loaded")),
            "{:?}",
            a.next.errors
        );
        fake.calls.clear();
        let b = tick(&mut fake, &a.next, &want);
        assert_eq!(fake.calls, ["show b.slice"], "no reload loop");
        assert!(b.next.errors.iter().any(|e| e.contains("has not loaded")));
    }

    #[test]
    fn a_new_slice_lifts_the_old_one_first() {
        let mut fake = Fake::new();
        let want = BTreeMap::from([("CPUQuota".to_string(), "100%".to_string())]);
        let a = tick(&mut fake, &Applied::default(), &want);
        let want = BTreeMap::from([("CPUQuota".to_string(), "200%".to_string())]);
        let b = converge(&a.next, "p", Some("new.slice"), &want, &mut fake, false, 2);
        assert_eq!(
            b.changes,
            [
                "b.slice CPUQuota lifted",
                "new.slice CPUQuota=200%",
                "daemon-reload"
            ]
        );
        assert_eq!(b.next.slice.as_deref(), Some("new.slice"));
        assert!(written(&fake, "b.slice").is_empty());
        assert!(fake.in_force("b.slice").is_empty());
    }

    #[test]
    fn a_dry_run_changes_nothing() {
        let want = wanted(&present(), 4);
        let mut fake = Fake::new();
        let c = converge(
            &Applied::default(),
            "p",
            Some("b.slice"),
            &want,
            &mut fake,
            true,
            1,
        );
        assert!(c.changes.contains(&"b.slice IOWeight=50".to_string()));
        assert_eq!(c.changes.last().map(String::as_str), Some("daemon-reload"));
        assert_eq!(fake.calls, ["show b.slice"], "read only");
        assert!(written(&fake, "b.slice").is_empty());
    }

    fn cfg(text: &str) -> BrokerConfig {
        toml::from_str(text).unwrap()
    }

    #[test]
    fn the_slice_is_explicit_or_the_common_parent_of_the_class_slices() {
        let caps = "[presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"40%\"\n";
        let c = cfg(&format!(
            "[queue.slices]\nci = \"blut-ci.slice\"\nbatch = \"blut-batch.slice\"\n{caps}"
        ));
        assert_eq!(target_slice(&c).unwrap().as_deref(), Some("blut.slice"));
        let c = cfg(&format!(
            "[queue.slices]\nci = \"ci.slice\"\nbatch = \"ci.slice\"\n{caps}"
        ));
        assert_eq!(target_slice(&c).unwrap().as_deref(), Some("ci.slice"));
        let c = cfg(&format!(
            "[queue.slices]\nci = \"ci.slice\"\nbatch = \"batch.slice\"\n{caps}"
        ));
        assert!(target_slice(&c).unwrap_err().contains("no common parent"));
        let c = cfg(caps);
        assert!(target_slice(&c).unwrap_err().contains("app.slice"));
        let c = cfg(&format!("[presence]\nslice = \"mine.slice\"\n{caps}"));
        assert_eq!(target_slice(&c).unwrap().as_deref(), Some("mine.slice"));
        let c = cfg(&format!(
            "[presence]\nslice = \"mine.slice\"\n{caps}\n[queue.slices]\ninteractive = \"mine-x.slice\"\n"
        ));
        assert!(target_slice(&c).unwrap_err().contains("interactive"));
        // No caps, no slice.
        assert_eq!(target_slice(&BrokerConfig::default()).unwrap(), None);
    }
}
