// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[presence]` of `broker.toml`: whether the owner is at the machine, what
//! the queue may run while they are and while they are away, and what may be
//! frozen (0.4 scheduling track, docs/HOST_SCHEDULING.md, S2b-presence-state).
//!
//! Absent (or an empty table) means presence is off: nothing reads it and the
//! queue behaves as in 0.3. Any key turns it on. Every table refuses keys it
//! does not know, and each refusal names the documentation section.
//!
//! Owner decision 1 of 2026-12-10 is enforced here: only session CPU
//! pressure may drive freezing (`resource = "cpu"`), only `batch` may be
//! frozen, and thawing is the only overdue action (there is no
//! `on_overdue`).

use std::collections::BTreeMap;

use blut_types::admission::QueueClass;
use blut_types::sched::PresenceState;
use serde::{Deserialize, Deserializer};

use super::pools::CapacityConfig;
use crate::broker::rules::{Cmp, Limit, Metric, PsiKind, PsiResource, PsiWindow, Rule};

/// Where the keys are documented; every refusal names it.
pub(crate) const DOCS: &str = "docs/HOST_SCHEDULING.md, S2b-presence-state";

/// The owner decision the freeze refusals cite.
pub(crate) const OWNER_DECISION_1: &str = "owner decision 1 of 2026-12-10";

/// What presence is when there is no graphical session at all.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NoSession {
    /// Unknown, which admits as present: SSH or remote use never reads as
    /// away (the default).
    #[default]
    Unknown,
    /// Away.
    Away,
}

/// One `present_if` entry: the owner counts as present while `metric` reads
/// above `above`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PresentIf {
    /// The reading (any `[[rules]]` metric, typically a site `command`).
    pub metric: Metric,
    /// The reading must be above this (default 0).
    pub above: f64,
}

/// One `[presence.pressure]` signal: session CPU pressure (PSI) above a
/// threshold.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PressureSignal {
    /// A [`Metric::Psi`] with `resource = cpu`.
    pub metric: Metric,
    /// Hot while the reading is above this, percent.
    pub above: f64,
}

/// `[presence.pressure]`: the signals the freeze reads (S2c-tick-freeze).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PressureConfig {
    /// The signals; any one above its threshold makes a tick hot.
    pub signals: Vec<PressureSignal>,
    /// Hot ticks in a row before a freeze is wanted (default 2).
    pub hot_ticks: u32,
    /// Calm ticks in a row before a thaw while present is wanted (default 6).
    pub calm_ticks: u32,
}

impl Default for PressureConfig {
    fn default() -> Self {
        Self {
            signals: Vec::new(),
            hot_ticks: 2,
            calm_ticks: 6,
        }
    }
}

/// `gpu_hold` of the present profile: GPU-needing work of the capped classes
/// waits while `metric` reads above `above` (a desktop GPU application).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GpuHold {
    /// The reading, for example `gpu_used_mib` or a site `command`.
    pub metric: Metric,
    /// Hold while the reading is above this.
    pub above: f64,
}

/// One profile, `[presence.profiles.present]` or `[presence.profiles.away]`:
/// what the capped classes may use together while it is in force.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PresenceProfile {
    /// The classes the caps apply to (`ci`, `batch`); interactive work is
    /// never capped. Empty caps nothing.
    pub classes: Vec<QueueClass>,
    /// What the leases of those classes may hold together.
    pub caps: CapacityConfig,
    /// Hold GPU work while a desktop GPU reading is high (present only).
    pub gpu_hold: Option<GpuHold>,
    /// Caps of one class alone (`[presence.profiles.present.batch]`).
    pub class_caps: BTreeMap<QueueClass, CapacityConfig>,
}

impl PresenceProfile {
    /// Whether the profile caps `class`.
    pub fn caps_class(&self, class: QueueClass) -> bool {
        class != QueueClass::Interactive && self.classes.contains(&class)
    }

    /// The most GPU devices nodes of `class` may hold under this profile:
    /// the lower of the group cap and the class's own cap, `None` when
    /// neither caps GPUs or the profile does not cap the class.
    pub fn gpu_limit(&self, class: QueueClass) -> Option<u32> {
        if !self.caps_class(class) {
            return None;
        }
        let own = self.class_caps.get(&class).and_then(|c| c.gpu);
        match (self.caps.gpu, own) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
}

/// The default of `[presence] preempt_grace_secs`.
pub const DEFAULT_PREEMPT_GRACE_SECS: u64 = 120;

/// The largest `[presence] preempt_grace_secs`.
pub const MAX_PREEMPT_GRACE_SECS: u64 = 3600;

/// `[presence.freeze]`: what the presence tick may freeze (S2c-tick-freeze).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FreezeConfig {
    /// The classes that may be frozen: empty (the default, freezing off) or
    /// `["batch"]`.
    pub classes: Vec<QueueClass>,
    /// At most this many nodes frozen at once (default 4).
    pub max_frozen: u32,
    /// Seconds between two freezes (default 20).
    pub cooldown_secs: u64,
    /// A node must have run this long before it may be frozen (default 90).
    pub min_run_secs: u64,
    /// While present, thaw after session CPU pressure stayed calm this long
    /// (default 300).
    pub continue_idle_secs: u64,
    /// A frozen node is thawed after this long, whatever else holds
    /// (default 1800).
    pub max_freeze_secs: u64,
}

impl Default for FreezeConfig {
    fn default() -> Self {
        Self {
            classes: Vec::new(),
            max_frozen: 4,
            cooldown_secs: 20,
            min_run_secs: 90,
            continue_idle_secs: 300,
            max_freeze_secs: 1800,
        }
    }
}

/// `[presence]`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PresenceConfig {
    /// Whether the table had any key.
    configured: bool,
    /// Seconds between presence ticks (default 10). `presence.json` older
    /// than three ticks reads as unknown.
    pub tick_secs: u64,
    /// Idle this long means away (default 900, HTCondor's StartIdleTime).
    pub away_idle_secs: u64,
    /// Idle below this, unlocked, is activity (default 60, HTCondor's
    /// KeyboardBusy).
    pub busy_idle_secs: u64,
    /// Locked this long means away (default 60).
    pub lock_away_secs: u64,
    /// Ticks of activity in a row before away turns present (default 2).
    pub confirm_ticks: u32,
    /// Presence without a graphical session (default unknown).
    pub no_session: NoSession,
    /// Any active remote session means present (default true).
    pub remote_is_present: bool,
    /// Readings that mean present; any one is enough.
    pub present_if: Vec<PresentIf>,
    /// `[presence.pressure]`.
    pub pressure: PressureConfig,
    /// `[presence.profiles.present]`, also used while presence is unknown.
    pub present: PresenceProfile,
    /// `[presence.profiles.away]`.
    pub away: PresenceProfile,
    /// `[presence.freeze]`.
    pub freeze: FreezeConfig,
    /// How long a preemptible GPU node has, after SIGTERM, to checkpoint and
    /// exit when a profile takes the GPU away, before it is killed (default
    /// 120; docs/HOST_SCHEDULING.md, PT-GPU).
    pub preempt_grace_secs: u64,
}

impl Default for PresenceConfig {
    fn default() -> Self {
        Self {
            configured: false,
            tick_secs: 10,
            away_idle_secs: 900,
            busy_idle_secs: 60,
            lock_away_secs: 60,
            confirm_ticks: 2,
            no_session: NoSession::Unknown,
            remote_is_present: true,
            present_if: Vec::new(),
            pressure: PressureConfig::default(),
            present: PresenceProfile::default(),
            away: PresenceProfile::default(),
            freeze: FreezeConfig::default(),
            preempt_grace_secs: DEFAULT_PREEMPT_GRACE_SECS,
        }
    }
}

impl PresenceConfig {
    /// Whether `[presence]` is configured: the table has at least one key.
    pub fn is_enabled(&self) -> bool {
        self.configured
    }

    /// The profile in force in `state` and its name: away while away, present
    /// while present or unknown.
    pub fn profile(&self, state: PresenceState) -> (&'static str, &PresenceProfile) {
        match state {
            PresenceState::Away => ("away", &self.away),
            _ => ("present", &self.present),
        }
    }

    /// Parse the body of a `[presence]` table (the keys, without the
    /// header).
    pub fn from_toml(text: &str) -> Result<Self, String> {
        let table: toml::Table = toml::from_str(text).map_err(|e| e.to_string())?;
        Self::from_table(table)
    }

    fn from_table(table: toml::Table) -> Result<Self, String> {
        if table.is_empty() {
            return Ok(Self::default());
        }
        let raw: Raw = toml::Value::Table(table)
            .try_into()
            .map_err(|e: toml::de::Error| refusal("[presence]", e.message()))?;
        raw.check()
    }
}

impl<'de> Deserialize<'de> for PresenceConfig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let table = toml::Table::deserialize(d)?;
        Self::from_table(table).map_err(serde::de::Error::custom)
    }
}

/// `<table>: <why> (see <docs>)`.
fn refusal(table: &str, why: impl std::fmt::Display) -> String {
    format!("{table}: {why} (see {DOCS})")
}

// ── The TOML form ───────────────────────────────────────────────────────

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Raw {
    tick_secs: u64,
    away_idle_secs: u64,
    busy_idle_secs: u64,
    lock_away_secs: u64,
    confirm_ticks: u32,
    no_session: NoSession,
    remote_is_present: bool,
    present_if: Vec<RawPresentIf>,
    pressure: RawPressure,
    profiles: RawProfiles,
    freeze: RawFreeze,
    preempt_grace_secs: u64,
}

impl Default for Raw {
    fn default() -> Self {
        let d = PresenceConfig::default();
        Self {
            tick_secs: d.tick_secs,
            away_idle_secs: d.away_idle_secs,
            busy_idle_secs: d.busy_idle_secs,
            lock_away_secs: d.lock_away_secs,
            confirm_ticks: d.confirm_ticks,
            no_session: d.no_session,
            remote_is_present: d.remote_is_present,
            present_if: Vec::new(),
            pressure: RawPressure::default(),
            profiles: RawProfiles::default(),
            freeze: RawFreeze::default(),
            preempt_grace_secs: d.preempt_grace_secs,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPresentIf {
    metric: Metric,
    #[serde(default)]
    above: f64,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawPressure {
    signals: Vec<RawSignal>,
    hot_ticks: u32,
    calm_ticks: u32,
}

impl Default for RawPressure {
    fn default() -> Self {
        let d = PressureConfig::default();
        Self {
            signals: Vec::new(),
            hot_ticks: d.hot_ticks,
            calm_ticks: d.calm_ticks,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSignal {
    psi: RawPsi,
    above: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPsi {
    #[serde(default = "root_cgroup")]
    cgroup: String,
    resource: PsiResource,
    #[serde(default)]
    kind: PsiKind,
    #[serde(default)]
    window: PsiWindow,
}

fn root_cgroup() -> String {
    "/".to_string()
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawProfiles {
    present: RawProfile,
    away: RawProfile,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawProfile {
    classes: Vec<QueueClass>,
    cpu: Option<toml::Value>,
    ram: Option<toml::Value>,
    gpu: Option<u32>,
    gpu_hold: Option<RawGpuHold>,
    ci: Option<CapacityConfig>,
    batch: Option<CapacityConfig>,
    /// Refused when present: interactive work is never capped.
    interactive: Option<toml::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGpuHold {
    metric: Metric,
    above: f64,
}

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawFreeze {
    classes: Vec<QueueClass>,
    max_frozen: u32,
    cooldown_secs: u64,
    min_run_secs: u64,
    continue_idle_secs: u64,
    max_freeze_secs: u64,
    /// Removed by owner decision 1: refused when present.
    on_overdue: Option<toml::Value>,
}

impl Default for RawFreeze {
    fn default() -> Self {
        let d = FreezeConfig::default();
        Self {
            classes: Vec::new(),
            max_frozen: d.max_frozen,
            cooldown_secs: d.cooldown_secs,
            min_run_secs: d.min_run_secs,
            continue_idle_secs: d.continue_idle_secs,
            max_freeze_secs: d.max_freeze_secs,
            on_overdue: None,
        }
    }
}

/// Check what the TOML types cannot about a metric and its threshold: a
/// finite number and a runnable command.
fn check_metric(table: &str, what: &str, metric: &Metric, above: f64) -> Result<(), String> {
    if !above.is_finite() {
        return Err(refusal(
            table,
            format!("{what}: above = {above} is not a number"),
        ));
    }
    Rule::new(what, metric.clone(), Cmp::Gt, Limit::Value(above))
        .validate()
        .map_err(|e| refusal(table, format!("{what}: {e}")))
}

impl Raw {
    fn check(self) -> Result<PresenceConfig, String> {
        const T: &str = "[presence]";
        if self.tick_secs == 0 {
            return Err(refusal(T, "tick_secs must be at least 1"));
        }
        if self.busy_idle_secs >= self.away_idle_secs {
            return Err(refusal(
                T,
                format!(
                    "busy_idle_secs ({}) must be below away_idle_secs ({}): idle between \
                     them keeps the state",
                    self.busy_idle_secs, self.away_idle_secs
                ),
            ));
        }
        if self.confirm_ticks == 0 {
            return Err(refusal(T, "confirm_ticks must be at least 1"));
        }
        if !(1..=MAX_PREEMPT_GRACE_SECS).contains(&self.preempt_grace_secs) {
            return Err(refusal(
                T,
                format!(
                    "preempt_grace_secs = {} must be 1 to {MAX_PREEMPT_GRACE_SECS}",
                    self.preempt_grace_secs
                ),
            ));
        }
        let mut present_if = Vec::new();
        for (i, entry) in self.present_if.into_iter().enumerate() {
            check_metric(T, &format!("present_if[{i}]"), &entry.metric, entry.above)?;
            present_if.push(PresentIf {
                metric: entry.metric,
                above: entry.above,
            });
        }
        Ok(PresenceConfig {
            configured: true,
            tick_secs: self.tick_secs,
            away_idle_secs: self.away_idle_secs,
            busy_idle_secs: self.busy_idle_secs,
            lock_away_secs: self.lock_away_secs,
            confirm_ticks: self.confirm_ticks,
            no_session: self.no_session,
            remote_is_present: self.remote_is_present,
            present_if,
            pressure: self.pressure.check()?,
            present: self.profiles.present.check("present")?,
            away: self.profiles.away.check("away")?,
            freeze: self.freeze.check()?,
            preempt_grace_secs: self.preempt_grace_secs,
        })
    }
}

impl RawPressure {
    fn check(self) -> Result<PressureConfig, String> {
        const T: &str = "[presence.pressure]";
        if self.hot_ticks == 0 || self.calm_ticks == 0 {
            return Err(refusal(T, "hot_ticks and calm_ticks must be at least 1"));
        }
        let mut signals = Vec::new();
        for (i, signal) in self.signals.into_iter().enumerate() {
            if signal.psi.resource != PsiResource::Cpu {
                return Err(refusal(
                    T,
                    format!(
                        "signals[{i}]: resource = \"{}\" is refused: only session CPU \
                         pressure may drive freezing, never memory or io ({OWNER_DECISION_1})",
                        signal.psi.resource.as_str()
                    ),
                ));
            }
            let metric = Metric::psi(
                signal.psi.cgroup,
                signal.psi.resource,
                signal.psi.kind,
                signal.psi.window,
            );
            check_metric(T, &format!("signals[{i}]"), &metric, signal.above)?;
            signals.push(PressureSignal {
                metric,
                above: signal.above,
            });
        }
        Ok(PressureConfig {
            signals,
            hot_ticks: self.hot_ticks,
            calm_ticks: self.calm_ticks,
        })
    }
}

impl RawProfile {
    fn check(self, name: &str) -> Result<PresenceProfile, String> {
        let table = format!("[presence.profiles.{name}]");
        let t = table.as_str();
        if self.interactive.is_some() || self.classes.contains(&QueueClass::Interactive) {
            return Err(refusal(t, "interactive work is never capped"));
        }
        let mut classes = self.classes;
        classes.sort();
        classes.dedup();
        let mut caps = toml::Table::new();
        if let Some(cpu) = self.cpu {
            caps.insert("cpu".into(), cpu);
        }
        if let Some(ram) = self.ram {
            caps.insert("ram".into(), ram);
        }
        if let Some(gpu) = self.gpu {
            caps.insert("gpu".into(), toml::Value::Integer(i64::from(gpu)));
        }
        let capped = !caps.is_empty();
        let caps: CapacityConfig = toml::Value::Table(caps)
            .try_into()
            .map_err(|e: toml::de::Error| refusal(t, e.message()))?;
        let mut class_caps = BTreeMap::new();
        for (class, sub) in [(QueueClass::Ci, self.ci), (QueueClass::Batch, self.batch)] {
            let Some(sub) = sub else { continue };
            if !classes.contains(&class) {
                return Err(refusal(
                    t,
                    format!("a {class} sub-cap needs {class} in classes"),
                ));
            }
            class_caps.insert(class, sub);
        }
        if let Some(hold) = &self.gpu_hold {
            if name != "present" {
                return Err(refusal(
                    t,
                    "gpu_hold applies only while present: set it in [presence.profiles.present]",
                ));
            }
            check_metric(t, "gpu_hold", &hold.metric, hold.above)?;
        }
        if classes.is_empty() && (capped || self.gpu_hold.is_some()) {
            return Err(refusal(
                t,
                "caps without classes cap nothing: name the classes (ci, batch)",
            ));
        }
        Ok(PresenceProfile {
            classes,
            caps,
            gpu_hold: self.gpu_hold.map(|h| GpuHold {
                metric: h.metric,
                above: h.above,
            }),
            class_caps,
        })
    }
}

impl RawFreeze {
    fn check(self) -> Result<FreezeConfig, String> {
        const T: &str = "[presence.freeze]";
        if self.on_overdue.is_some() {
            return Err(refusal(
                T,
                format!(
                    "on_overdue is refused: thawing is the only overdue action, a frozen \
                     node is never stopped or re-filed ({OWNER_DECISION_1})"
                ),
            ));
        }
        if let Some(other) = self.classes.iter().find(|c| **c != QueueClass::Batch) {
            return Err(refusal(
                T,
                format!(
                    "classes = [\"{other}\"] is refused: only batch work may be frozen, never \
                     ci or interactive ({OWNER_DECISION_1})"
                ),
            ));
        }
        if self.max_freeze_secs == 0 || self.max_frozen == 0 {
            return Err(refusal(
                T,
                "max_freeze_secs and max_frozen must be at least 1",
            ));
        }
        let mut classes = self.classes;
        classes.dedup();
        Ok(FreezeConfig {
            classes,
            max_frozen: self.max_frozen,
            cooldown_secs: self.cooldown_secs,
            min_run_secs: self.min_run_secs,
            continue_idle_secs: self.continue_idle_secs,
            max_freeze_secs: self.max_freeze_secs,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Deserialize)]
    struct Doc {
        #[serde(default)]
        presence: PresenceConfig,
    }

    fn parse(text: &str) -> Result<PresenceConfig, String> {
        toml::from_str::<Doc>(text)
            .map(|d| d.presence)
            .map_err(|e| e.to_string())
    }

    #[test]
    fn absent_or_empty_is_disabled_and_any_key_enables_it() {
        assert!(!parse("").unwrap().is_enabled());
        assert!(!parse("[presence]\n").unwrap().is_enabled());
        let cfg = parse("[presence]\ntick_secs = 5\n").unwrap();
        assert!(cfg.is_enabled());
        assert_eq!(cfg.tick_secs, 5);
        assert_eq!(cfg.away_idle_secs, 900);
        assert_eq!(cfg.no_session, NoSession::Unknown);
        assert!(cfg.remote_is_present && cfg.freeze.classes.is_empty());
        let body = PresenceConfig::from_toml("lock_away_secs = 30\n").unwrap();
        assert!(body.is_enabled() && body.lock_away_secs == 30);
    }

    #[test]
    fn preempt_grace_defaults_and_is_bounded() {
        let cfg = parse("[presence]\ntick_secs = 5\n").unwrap();
        assert_eq!(cfg.preempt_grace_secs, DEFAULT_PREEMPT_GRACE_SECS);
        let cfg = parse("[presence]\npreempt_grace_secs = 30\n").unwrap();
        assert_eq!(cfg.preempt_grace_secs, 30);
        for bad in ["0", "3601"] {
            let err = parse(&format!("[presence]\npreempt_grace_secs = {bad}\n")).unwrap_err();
            assert!(err.contains("preempt_grace_secs"), "{err}");
        }
    }

    #[test]
    fn the_gpu_limit_is_the_lower_of_the_group_and_class_caps() {
        let cfg = parse(
            "[presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ngpu = 2\n\
             batch = { gpu = 1 }\n",
        )
        .unwrap();
        assert_eq!(cfg.present.gpu_limit(QueueClass::Batch), Some(1));
        assert_eq!(cfg.present.gpu_limit(QueueClass::Ci), Some(2));
        assert_eq!(cfg.present.gpu_limit(QueueClass::Interactive), None);
        assert_eq!(cfg.away.gpu_limit(QueueClass::Batch), None);
    }

    #[test]
    fn a_full_table_parses() {
        let cfg = parse(
            r#"
[presence]
tick_secs = 10
no_session = "away"
present_if = [{ metric = { command = { argv = ["sunshine-clients"] } } }]

[presence.pressure]
signals = [{ psi = { cgroup = "session.slice/*", resource = "cpu" }, above = 10 }]
hot_ticks = 3

[presence.profiles.present]
classes = ["ci", "batch"]
cpu = 16
ram = "24G"
gpu = 1
gpu_hold = { metric = "gpu_used_mib", above = 2048 }

[presence.profiles.present.batch]
cpu = 4

[presence.profiles.away]
classes = ["batch"]

[presence.freeze]
classes = ["batch"]
max_freeze_secs = 600
"#,
        )
        .unwrap();
        assert_eq!(cfg.no_session, NoSession::Away);
        assert_eq!(cfg.present_if.len(), 1);
        assert_eq!(cfg.present_if[0].above, 0.0);
        assert_eq!(cfg.pressure.hot_ticks, 3);
        assert_eq!(cfg.pressure.calm_ticks, 6);
        assert_eq!(
            cfg.pressure.signals[0].metric.key(),
            "psi:session.slice/*:cpu:some:avg10"
        );
        assert_eq!(cfg.present.caps.cpu_millis, Some(16_000));
        assert_eq!(cfg.present.caps.ram_bytes, Some(24 << 30));
        assert_eq!(cfg.present.caps.gpu, Some(1));
        assert_eq!(
            cfg.present.class_caps[&QueueClass::Batch].cpu_millis,
            Some(4_000)
        );
        assert!(cfg.present.caps_class(QueueClass::Ci));
        assert!(!cfg.present.caps_class(QueueClass::Interactive));
        assert_eq!(cfg.away.caps, CapacityConfig::default());
        assert_eq!(cfg.freeze.classes, [QueueClass::Batch]);
        assert_eq!(cfg.freeze.max_freeze_secs, 600);
        assert_eq!(cfg.profile(PresenceState::Unknown).0, "present");
        assert_eq!(cfg.profile(PresenceState::Away).0, "away");
    }

    #[test]
    fn refusals_name_what_is_wrong_and_the_docs() {
        for (text, want) in [
            (
                "[presence]\nprofile = \"desk\"\n",
                "unknown field `profile`",
            ),
            ("[presence]\nbusy_idle_secs = 900\n", "must be below"),
            ("[presence]\nconfirm_ticks = 0\n", "at least 1"),
            (
                "[presence.freeze]\nclasses = [\"ci\"]\n",
                "only batch work may be frozen",
            ),
            (
                "[presence.freeze]\non_overdue = \"requeue\"\n",
                "thawing is the only overdue action",
            ),
            (
                "[presence.pressure]\nsignals = [{ psi = { resource = \"memory\" }, above = 5 }]\n",
                "never memory or io",
            ),
            (
                "[presence.pressure]\nsignals = [{ psi = { resource = \"io\" }, above = 5 }]\n",
                "never memory or io",
            ),
            (
                "[presence.profiles.present]\nclasses = [\"interactive\"]\n",
                "never capped",
            ),
            ("[presence.profiles.present]\ncpu = 4\n", "cap nothing"),
            (
                "[presence.profiles.present]\nclasses = [\"ci\"]\n\
                 [presence.profiles.present.batch]\ncpu = 1\n",
                "batch sub-cap needs batch",
            ),
            (
                "[presence.profiles.away]\nclasses = [\"ci\"]\n\
                 gpu_hold = { metric = \"gpu_used_mib\", above = 1 }\n",
                "only while present",
            ),
            ("[presence.profiles.desk]\n", "unknown field `desk`"),
            (
                "[presence]\npresent_if = [{ metric = { command = { argv = [] } } }]\n",
                "non-empty argv",
            ),
        ] {
            let err = parse(text).expect_err(text);
            assert!(err.contains(want), "{text}: {err}");
            assert!(err.contains(DOCS), "{text}: {err}");
        }
        for text in [
            "[presence.freeze]\nclasses = [\"ci\"]\n",
            "[presence.freeze]\non_overdue = \"thaw\"\n",
            "[presence.pressure]\nsignals = [{ psi = { resource = \"memory\" }, above = 5 }]\n",
        ] {
            let err = parse(text).unwrap_err();
            assert!(err.contains(OWNER_DECISION_1), "{text}: {err}");
        }
    }
}
