// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Participation caps (PT-CAP, docs/PARTICIPATION.md P2, P4, P5): the
//! `cpu`, `ram` and `io` of the presence profile in force, applied as
//! operating-system limits on the slice that holds BLUT's work, live, with
//! `systemctl --user set-property --runtime`. The kernel enforces them; they
//! are never admission resources (only `gpu` stays an admission cap, in
//! `presence::envelope_holds`).
//!
//! The presence tick calls [`tick_caps`] once per tick. It compares what the
//! profile in force wants with what `participation.json` (in the admission
//! state directory) says is applied, and sets only the difference:
//!
//! - `cpu`: `CPUQuota=` (the ceiling), and `CPUWeight=` for the floor of a
//!   range ([`CpuShare::floor_weight`], best effort).
//! - `io`: `IOWeight=`.
//! - `ram`: raising (or removing) a cap sets `MemoryMax=` first, then
//!   `MemoryHigh=`. Lowering one never kills: `MemoryHigh=` (seven eighths of
//!   the cap) first, so the kernel reclaims and throttles; `MemoryMax=` only
//!   once the slice's `MemoryCurrent` is at or below the cap. Until then the
//!   cap is pending, and the tick freezes batch work (S2c) to get there.
//!
//! A profile without caps resets every property this module set to systemd's
//! default (`infinity` for memory, empty for the rest), and so does turning
//! `[presence]` off. With no caps configured and nothing applied before,
//! nothing is called and nothing is written: the default does not limit
//! (P1).
//!
//! The slice is `[presence] slice` when set, else the common slice of the
//! capped classes' `[queue.slices]` targets (`blut-ci.slice` and
//! `blut-batch.slice` give `blut.slice`). Work of a class with no slice runs
//! in `app.slice` beside the desktop, so capping it is refused, and so is a
//! slice that would hold interactive work.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Duration;

use blut_types::admission::QueueClass;
use blut_types::sched::PresenceState;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::config::broker::BrokerConfig;
use crate::config::broker::presence::{PresenceConfig, SliceCaps};

/// What is applied, in the admission state directory.
pub(crate) const CAPS_FILE: &str = "participation.json";
/// `schema` of [`CAPS_FILE`].
pub(crate) const CAPS_SCHEMA: &str = "blut.participation/v1";
/// The `events.jsonl` kind written when the applied properties change.
pub(crate) const EVENT_PRESENCE_CAPS: &str = "presence_caps";
/// The bound of one `systemctl` call.
const CALL: Duration = Duration::from_secs(5);

const CPU_QUOTA: &str = "CPUQuota";
const CPU_WEIGHT: &str = "CPUWeight";
const IO_WEIGHT: &str = "IOWeight";
const MEMORY_HIGH: &str = "MemoryHigh";
const MEMORY_MAX: &str = "MemoryMax";

/// Every property this module sets.
pub(crate) const PROPERTIES: [&str; 5] =
    [CPU_QUOTA, CPU_WEIGHT, IO_WEIGHT, MEMORY_HIGH, MEMORY_MAX];

/// The value that resets `property` to systemd's default.
fn reset_value(property: &str) -> &'static str {
    match property {
        MEMORY_HIGH | MEMORY_MAX => "infinity",
        _ => "",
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
/// in the map is reset.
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

// ── What is applied ─────────────────────────────────────────────────────

/// `participation.json`: what the last tick applied.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Applied {
    pub(crate) schema: String,
    /// The profile whose caps were applied (`present`, `away`), or `off`.
    pub(crate) profile: String,
    /// The slice the properties are set on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) slice: Option<String>,
    /// Each property set and its value; a property not here is at
    /// systemd's default.
    pub(crate) properties: BTreeMap<String, String>,
    /// A lowered `MemoryMax=` (bytes) not yet set: the slice used more.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) pending_memory_max: Option<u64>,
    /// The slice's `MemoryCurrent` when a lowered cap last read it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) memory_current: Option<u64>,
    /// Calls that failed in the last tick.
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

/// How the caps reach systemd: [`Systemctl`] on a host, a fake in tests.
pub(crate) trait SliceControl {
    /// `systemctl --user set-property --runtime <slice> <property>=<value>`.
    fn set(&mut self, slice: &str, property: &str, value: &str) -> Result<(), String>;
    /// The slice's `MemoryCurrent`, bytes (0 while the slice holds nothing).
    fn memory_current(&mut self, slice: &str) -> Result<u64, String>;
}

/// `$BLUT_SYSTEMCTL` (a test shim) or `systemctl`, each call bounded.
pub(crate) struct Systemctl;

impl SliceControl for Systemctl {
    fn set(&mut self, slice: &str, property: &str, value: &str) -> Result<(), String> {
        let mut cmd = crate::jobs::systemctl_command();
        cmd.args([
            "--user",
            "set-property",
            "--runtime",
            "--",
            slice,
            &format!("{property}={value}"),
        ]);
        super::rules::run_for_stdout(&mut cmd, CALL)
            .map(|_| ())
            .map_err(|r| reading_text(&r))
    }

    fn memory_current(&mut self, slice: &str) -> Result<u64, String> {
        let mut cmd = crate::jobs::systemctl_command();
        cmd.args(["--user", "show", "-p", "MemoryCurrent", "--", slice]);
        let out = super::rules::run_for_stdout(&mut cmd, CALL).map_err(|r| reading_text(&r))?;
        parse_memory_current(
            super::probe::parse_properties(&out)
                .get("MemoryCurrent")
                .map(String::as_str),
        )
    }
}

fn reading_text(r: &super::rules::Reading) -> String {
    match r {
        super::rules::Reading::Missing(why) | super::rules::Reading::Error(why) => why.clone(),
        super::rules::Reading::Value(v) => v.to_string(),
    }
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

/// What one application did.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(crate) struct CapsReport {
    /// The profile in force, or `off`.
    pub(crate) profile: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) slice: Option<String>,
    /// What the profile wants.
    pub(crate) wanted: BTreeMap<String, String>,
    /// What is applied after this tick.
    pub(crate) applied: BTreeMap<String, String>,
    /// The calls made, `<slice> <property>=<value>`, in order (or that
    /// would be made, on a dry run).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) set: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) pending_memory_max: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) memory_current: Option<u64>,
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

/// Set one property (`None` resets it), recording the call or the error.
fn set_one(
    ctl: &mut dyn SliceControl,
    calls: &mut Vec<String>,
    next: &mut Applied,
    slice: &str,
    property: &str,
    value: Option<&String>,
) -> bool {
    let raw = value.map_or(reset_value(property), String::as_str);
    match ctl.set(slice, property, raw) {
        Ok(()) => {
            calls.push(format!("{slice} {property}={raw}"));
            match value {
                Some(v) => next.properties.insert(property.to_string(), v.clone()),
                None => next.properties.remove(property),
            };
            true
        }
        Err(e) => {
            next.errors
                .push(format!("set {property}={raw} on {slice}: {e}"));
            false
        }
    }
}

/// Bring `prev` to `wanted` on `target` with `ctl`: the order of the module
/// docs. Pure apart from `ctl`.
pub(crate) fn converge(
    prev: &Applied,
    profile: &str,
    target: Option<&str>,
    wanted: &BTreeMap<String, String>,
    ctl: &mut dyn SliceControl,
    now_ms: u64,
) -> (Applied, Vec<String>) {
    let mut calls = Vec::new();
    let mut next = Applied {
        schema: CAPS_SCHEMA.to_string(),
        profile: profile.to_string(),
        slice: prev.slice.clone(),
        properties: prev.properties.clone(),
        pending_memory_max: None,
        memory_current: None,
        errors: Vec::new(),
        at_unix_ms: now_ms,
    };
    // A slice no longer the target: reset everything set on it first.
    if let Some(old) = prev.slice.clone()
        && target != Some(old.as_str())
    {
        for property in PROPERTIES.iter().rev() {
            if next.properties.contains_key(*property)
                && !set_one(ctl, &mut calls, &mut next, &old, property, None)
            {
                // Kept, to be reset at the next tick.
                return (next, calls);
            }
        }
        next.slice = None;
    }
    let Some(slice) = target else {
        return (next, calls);
    };
    next.slice = Some(slice.to_string());

    for property in [CPU_QUOTA, CPU_WEIGHT, IO_WEIGHT] {
        let want = wanted.get(property);
        if want != next.properties.get(property) {
            set_one(ctl, &mut calls, &mut next, slice, property, want);
        }
    }

    let parse = |v: Option<&String>| v.and_then(|v| v.parse::<u64>().ok());
    let want_max = parse(wanted.get(MEMORY_MAX));
    let have_max = parse(next.properties.get(MEMORY_MAX));
    let want_high = wanted.get(MEMORY_HIGH).cloned();
    let raising = match (want_max, have_max) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(w), Some(h)) => w >= h,
    };
    if raising {
        if want_max != have_max {
            let value = want_max.map(|v| v.to_string());
            if !set_one(
                ctl,
                &mut calls,
                &mut next,
                slice,
                MEMORY_MAX,
                value.as_ref(),
            ) {
                return (next, calls);
            }
        }
        if want_high.as_ref() != next.properties.get(MEMORY_HIGH) {
            set_one(
                ctl,
                &mut calls,
                &mut next,
                slice,
                MEMORY_HIGH,
                want_high.as_ref(),
            );
        }
    } else if let Some(cap) = want_max {
        if want_high.as_ref() != next.properties.get(MEMORY_HIGH)
            && !set_one(
                ctl,
                &mut calls,
                &mut next,
                slice,
                MEMORY_HIGH,
                want_high.as_ref(),
            )
        {
            next.pending_memory_max = Some(cap);
            return (next, calls);
        }
        match ctl.memory_current(slice) {
            Ok(current) => {
                next.memory_current = Some(current);
                if current <= cap {
                    let value = cap.to_string();
                    if !set_one(ctl, &mut calls, &mut next, slice, MEMORY_MAX, Some(&value)) {
                        next.pending_memory_max = Some(cap);
                    }
                } else {
                    next.pending_memory_max = Some(cap);
                }
            }
            Err(e) => {
                next.errors
                    .push(format!("read MemoryCurrent of {slice}: {e}"));
                next.pending_memory_max = Some(cap);
            }
        }
    }
    (next, calls)
}

/// The participation caps of one tick: the profile of `state`, or the one
/// an active `trigger` selects (PT-GAME), (`None` while `[presence]` is off)
/// applied to the target slice, written to
/// [`CAPS_FILE`], with a [`EVENT_PRESENCE_CAPS`] event when the properties
/// changed. `None` when there is nothing to do: no caps configured and none
/// applied. A dry run reads the slice's `MemoryCurrent` but sets and writes
/// nothing; its `set` is what it would call.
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
    if !enabled && prev.as_ref().is_none_or(|p| p.properties.is_empty()) {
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

    let (mut next, calls) = if dry_run {
        // Reads the real usage for the lowering decision, sets nothing.
        converge(&prev, name, target.as_deref(), &want, &mut DryRun, now_ms)
    } else {
        converge(&prev, name, target.as_deref(), &want, ctl, now_ms)
    };
    if let Some(e) = slice_error {
        next.errors.insert(0, format!("participation slice: {e}"));
    }
    let report = CapsReport {
        profile: name.to_string(),
        slice: next.slice.clone().or(target),
        wanted: want,
        applied: next.properties.clone(),
        set: calls,
        pending_memory_max: next.pending_memory_max,
        memory_current: next.memory_current,
        errors: next.errors.clone(),
    };
    if dry_run {
        return Some(report);
    }
    if next.properties != prev.properties || next.slice != prev.slice {
        super::ledger::append_event(
            dir,
            json!({
                "at_ms": now_ms,
                "event": EVENT_PRESENCE_CAPS,
                "profile": name,
                "slice": next.slice.clone().or_else(|| prev.slice.clone()),
                "from": prev.properties,
                "to": next.properties,
                "pending_memory_max": next.pending_memory_max,
            }),
        );
    }
    if name == "off" && next.properties.is_empty() && next.errors.is_empty() {
        let _ = std::fs::remove_file(dir.join(CAPS_FILE));
    } else if let Err(e) = store(dir, &next) {
        let mut report = report;
        report.errors.push(format!("write {CAPS_FILE}: {e:#}"));
        return Some(report);
    }
    Some(report)
}

/// A dry run's control: every set succeeds without a call; the usage is
/// read for real.
struct DryRun;

impl SliceControl for DryRun {
    fn set(&mut self, _slice: &str, _property: &str, _value: &str) -> Result<(), String> {
        Ok(())
    }

    fn memory_current(&mut self, slice: &str) -> Result<u64, String> {
        Systemctl.memory_current(slice)
    }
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

    /// Records every call; `MemoryCurrent` is what the test sets; a
    /// property in `fail` fails.
    #[derive(Default)]
    struct Fake {
        calls: Vec<String>,
        memory: u64,
        fail: Vec<&'static str>,
    }

    impl SliceControl for Fake {
        fn set(&mut self, slice: &str, property: &str, value: &str) -> Result<(), String> {
            if self.fail.contains(&property) {
                return Err("refused".into());
            }
            self.calls.push(format!("{slice} {property}={value}"));
            Ok(())
        }

        fn memory_current(&mut self, slice: &str) -> Result<u64, String> {
            self.calls.push(format!("{slice} read"));
            Ok(self.memory)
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
    fn lowering_memory_sets_high_then_waits_for_usage_before_max() {
        let want = wanted(&present(), 4);
        let mut ctl = Fake {
            memory: 7 * G,
            ..Fake::default()
        };
        let (a, calls) = converge(
            &Applied::default(),
            "present",
            Some("b.slice"),
            &want,
            &mut ctl,
            1,
        );
        assert_eq!(
            calls,
            [
                "b.slice CPUQuota=160%",
                "b.slice CPUWeight=26",
                "b.slice IOWeight=50",
                &format!("b.slice MemoryHigh={}", memory_high(6 * G)),
            ]
        );
        assert!(ctl.calls.contains(&"b.slice read".to_string()));
        assert_eq!(a.pending_memory_max, Some(6 * G));
        assert_eq!(a.memory_current, Some(7 * G));
        assert!(!a.properties.contains_key("MemoryMax"), "never below usage");

        // Usage fell: MemoryMax now, and nothing else again.
        let mut ctl = Fake {
            memory: 5 * G,
            ..Fake::default()
        };
        let (b, calls) = converge(&a, "present", Some("b.slice"), &want, &mut ctl, 2);
        assert_eq!(calls, [format!("b.slice MemoryMax={}", 6 * G)]);
        assert_eq!(b.pending_memory_max, None);
        assert_eq!(b.properties, want);

        // Steady: no calls at all.
        let mut ctl = Fake::default();
        let (c, calls) = converge(&b, "present", Some("b.slice"), &want, &mut ctl, 3);
        assert!(calls.is_empty() && ctl.calls.is_empty(), "{:?}", ctl.calls);
        assert_eq!(c.properties, b.properties);
    }

    #[test]
    fn raising_or_removing_sets_max_before_high_and_reads_nothing() {
        let want = wanted(&present(), 4);
        let mut ctl = Fake::default();
        let applied = Applied {
            slice: Some("b.slice".into()),
            properties: want.clone(),
            ..Applied::default()
        };
        let (a, calls) = converge(
            &applied,
            "away",
            Some("b.slice"),
            &BTreeMap::new(),
            &mut ctl,
            1,
        );
        assert_eq!(
            calls,
            [
                "b.slice CPUQuota=",
                "b.slice CPUWeight=",
                "b.slice IOWeight=",
                "b.slice MemoryMax=infinity",
                "b.slice MemoryHigh=infinity",
            ]
        );
        assert!(a.properties.is_empty());
        assert!(!ctl.calls.iter().any(|c| c.ends_with("read")));

        // Raising 6G to 8G: Max first.
        let higher = wanted(&SliceCaps::new().with_ram_bytes(Some(8 * G)), 4);
        let mut ctl = Fake::default();
        let only_ram: BTreeMap<String, String> = want
            .iter()
            .filter(|(k, _)| k.starts_with("Memory"))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let applied = Applied {
            slice: Some("b.slice".into()),
            properties: only_ram,
            ..Applied::default()
        };
        let (_, calls) = converge(&applied, "present", Some("b.slice"), &higher, &mut ctl, 1);
        assert_eq!(
            calls,
            [
                format!("b.slice MemoryMax={}", 8 * G),
                format!("b.slice MemoryHigh={}", memory_high(8 * G)),
            ]
        );
    }

    #[test]
    fn a_failed_call_is_retried_at_the_next_tick() {
        let want = wanted(&present(), 4);
        let mut ctl = Fake {
            fail: vec!["CPUQuota"],
            ..Fake::default()
        };
        let (a, _) = converge(
            &Applied::default(),
            "present",
            Some("b.slice"),
            &want,
            &mut ctl,
            1,
        );
        assert!(!a.properties.contains_key("CPUQuota"));
        assert_eq!(a.errors.len(), 1, "{:?}", a.errors);
        let mut ctl = Fake::default();
        let (b, calls) = converge(&a, "present", Some("b.slice"), &want, &mut ctl, 2);
        assert_eq!(calls, ["b.slice CPUQuota=160%"]);
        assert!(b.errors.is_empty());
    }

    #[test]
    fn a_new_slice_resets_the_old_one_first() {
        let applied = Applied {
            slice: Some("old.slice".into()),
            properties: BTreeMap::from([("CPUQuota".to_string(), "100%".to_string())]),
            ..Applied::default()
        };
        let want = BTreeMap::from([("CPUQuota".to_string(), "200%".to_string())]);
        let mut ctl = Fake::default();
        let (a, calls) = converge(&applied, "present", Some("new.slice"), &want, &mut ctl, 1);
        assert_eq!(calls, ["old.slice CPUQuota=", "new.slice CPUQuota=200%"]);
        assert_eq!(a.slice.as_deref(), Some("new.slice"));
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
