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
use blut_types::sched::{PresenceState, ReleaseMode};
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

/// The sum of the `CPUWeight=` of the user manager's default top-level
/// slices a participation slice competes with (`session.slice` 100,
/// `app.slice` 100, `background.slice` 30): the base of the floor weight
/// ([`CpuShare::floor_weight`]).
pub const SIBLING_CPU_WEIGHT: u64 = 230;

/// The ceiling of a profile's `cpu`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CpuCeiling {
    /// A share of the whole machine, percent (`cpu = "40%"`), in (0, 100].
    Percent(f64),
    /// A number of CPUs (`cpu = 4`).
    Cores(f64),
}

/// A profile's `cpu` (PT-CAP, docs/PARTICIPATION.md P5): a hard ceiling,
/// `CPUQuota=` on BLUT's slice, and an optional best-effort floor, a
/// `CPUWeight=` on it (cgroup v2 has no CPU floor).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuShare {
    /// The floor of `"10-40%"`, percent of the machine.
    pub floor_pct: Option<f64>,
    /// The ceiling.
    pub ceiling: CpuCeiling,
}

impl CpuShare {
    /// A ceiling without a floor.
    pub fn new(ceiling: CpuCeiling) -> Self {
        Self {
            floor_pct: None,
            ceiling,
        }
    }

    /// With a floor, percent of the machine.
    pub fn with_floor_pct(mut self, floor: Option<f64>) -> Self {
        self.floor_pct = floor;
        self
    }

    /// `CPUQuota=` in systemd's percent (100 is one CPU) on a machine of
    /// `cpus` CPUs, at least 1.
    pub fn quota_pct(&self, cpus: u32) -> u64 {
        let pct = match self.ceiling {
            CpuCeiling::Percent(p) => p * f64::from(cpus.max(1)),
            CpuCeiling::Cores(c) => c * 100.0,
        };
        (pct.round() as u64).max(1)
    }

    /// The `CPUWeight=` of the floor: the weight `w` with
    /// `w / (w + SIBLING_CPU_WEIGHT) = floor`, so against the user
    /// manager's default slices all busy the slice gets about the floor.
    /// Best effort: a foreground application of higher weight still wins.
    /// `None` without a floor (or a floor of 0).
    pub fn floor_weight(&self) -> Option<u64> {
        let floor = self.floor_pct.filter(|f| *f > 0.0)?;
        if floor >= 100.0 {
            return Some(10_000);
        }
        let w = (floor * SIBLING_CPU_WEIGHT as f64 / (100.0 - floor)).ceil() as u64;
        Some(w.clamp(1, 10_000))
    }
}

/// The highest CPU number a `cpuset` list may name (Linux's `NR_CPUS` is at
/// most 8192).
pub const MAX_CPU: u32 = 8191;

/// A profile's `cpuset` (PT-PIN, owner decision of 2026-12-24): the CPUs
/// BLUT's slice may run on while the profile is in force, `AllowedCPUs=` on
/// the slice, so background work stays off the cores the desktop uses.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuSet {
    /// `"auto"`: the host's efficiency cores, read at each tick
    /// (`/sys/devices/cpu_atom/cpus` on a hybrid Intel CPU). A host without
    /// them gets no pin, and the reports say so.
    Auto,
    /// A CPU list (`"16-31"`, `"16-23,28"`), kept in its canonical form
    /// ([`format_cpu_list`]).
    List(String),
}

impl CpuSet {
    /// The value as `broker.toml` writes it.
    pub fn as_str(&self) -> &str {
        match self {
            CpuSet::Auto => "auto",
            CpuSet::List(list) => list,
        }
    }
}

/// A CPU list as the kernel (`/sys/devices/cpu_atom/cpus`, `cpuset.cpus`)
/// and systemd (`AllowedCPUs=`) write one: numbers and `N-M` ranges,
/// separated by commas or white space. Empty text is no CPU. Refused: a
/// range that runs backwards and a CPU above [`MAX_CPU`].
pub fn parse_cpu_list(text: &str) -> Result<std::collections::BTreeSet<u32>, String> {
    let mut out = std::collections::BTreeSet::new();
    let number = |s: &str| -> Result<u32, String> {
        let n: u32 = s
            .trim()
            .parse()
            .map_err(|_| format!("{s:?} is not a CPU number"))?;
        if n > MAX_CPU {
            return Err(format!("CPU {n} is above {MAX_CPU}"));
        }
        Ok(n)
    };
    for item in text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
    {
        match item.split_once('-') {
            Some((lo, hi)) => {
                let (lo, hi) = (number(lo)?, number(hi)?);
                if lo > hi {
                    return Err(format!("the range {item:?} runs backwards"));
                }
                out.extend(lo..=hi);
            }
            None => {
                out.insert(number(item)?);
            }
        }
    }
    Ok(out)
}

/// `cpus` as a canonical CPU list: ascending ranges joined by commas
/// (`16-23,28`), empty for no CPU.
pub fn format_cpu_list(cpus: &std::collections::BTreeSet<u32>) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut run: Option<(u32, u32)> = None;
    let push = |out: &mut Vec<String>, (lo, hi): (u32, u32)| {
        out.push(if lo == hi {
            lo.to_string()
        } else {
            format!("{lo}-{hi}")
        });
    };
    for &cpu in cpus {
        run = match run {
            Some((lo, hi)) if hi + 1 == cpu => Some((lo, cpu)),
            Some(done) => {
                push(&mut out, done);
                Some((cpu, cpu))
            }
            None => Some((cpu, cpu)),
        };
    }
    if let Some(done) = run {
        push(&mut out, done);
    }
    out.join(",")
}

/// A profile's participation caps: operating-system limits on the slice
/// that holds BLUT's work, applied live as BLUT's own runtime drop-ins by
/// the presence tick (PT-CAP, `broker::presence_caps`). Never admission
/// resources.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SliceCaps {
    /// `cpu`: `CPUQuota=` and the floor's `CPUWeight=`.
    pub cpu: Option<CpuShare>,
    /// `ram`: `MemoryHigh=` (seven eighths of it) and `MemoryMax=`.
    pub ram_bytes: Option<u64>,
    /// `io`: `IOWeight=`, 1 to 10000.
    pub io_weight: Option<u16>,
    /// `cpuset`: `AllowedCPUs=` (PT-PIN). `"auto"` unless the profile says
    /// otherwise in every profile but `away` that sets `cpu`, `ram` or
    /// `io`; `None` pins nothing (`cpuset = "off"`).
    pub cpuset: Option<CpuSet>,
}

impl SliceCaps {
    /// No caps.
    pub fn new() -> Self {
        Self::default()
    }

    /// With a CPU share.
    pub fn with_cpu(mut self, cpu: Option<CpuShare>) -> Self {
        self.cpu = cpu;
        self
    }

    /// With a RAM cap, bytes.
    pub fn with_ram_bytes(mut self, ram: Option<u64>) -> Self {
        self.ram_bytes = ram;
        self
    }

    /// With an IO weight.
    pub fn with_io_weight(mut self, io: Option<u16>) -> Self {
        self.io_weight = io;
        self
    }

    /// With a CPU set.
    pub fn with_cpuset(mut self, cpuset: Option<CpuSet>) -> Self {
        self.cpuset = cpuset;
        self
    }

    /// Whether nothing is capped.
    pub fn is_empty(&self) -> bool {
        self.cpu.is_none()
            && self.ram_bytes.is_none()
            && self.io_weight.is_none()
            && self.cpuset.is_none()
    }
}

/// One profile, `[presence.profiles.present]` or `[presence.profiles.away]`:
/// what the capped classes may use together while it is in force.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PresenceProfile {
    /// The classes the caps apply to (`ci`, `batch`); interactive work is
    /// never capped. Empty caps nothing.
    pub classes: Vec<QueueClass>,
    /// The admission caps of the leases of those classes together: only
    /// `gpu` (`gpu = false` is 0). CPU and RAM are [`Self::slice_caps`].
    pub caps: CapacityConfig,
    /// The participation caps on BLUT's slice (PT-CAP).
    pub slice_caps: SliceCaps,
    /// Hold GPU work while a desktop GPU reading is high (present only).
    pub gpu_hold: Option<GpuHold>,
    /// GPU caps of one class alone (`[presence.profiles.present.batch]`).
    pub class_caps: BTreeMap<QueueClass, CapacityConfig>,
    /// The free-memory budget of the capped classes while the profile is in
    /// force (owner decision of 2027-01-01, docs/PARTICIPATION.md P15):
    /// `ram = "free"`, the default of every profile but `away` that names
    /// classes and sets no fixed `ram`. A node of a capped class starts only
    /// when what is in use (BLUT's jobs at the larger of footprint and use,
    /// and everything outside BLUT) plus its footprint leaves this many
    /// bytes of the host's memory free (`ram_reserve`, at least
    /// `[queue.admission] reserve`). Read live at every admission; nothing
    /// is put on the slice. `None`: no such budget (`away`, a fixed `ram`,
    /// or no classes).
    pub free_ram_reserve: Option<u64>,
    /// `freeze_batch = true` (a trigger's profile only, PT-GAME): while the
    /// profile is in force the presence tick freezes the `--freezable` batch
    /// nodes, one per tick under the `[presence.freeze]` rules, and thaws
    /// them once it is not.
    pub freeze_batch: bool,
    /// How the profile takes the GPU back from a running node (P12); `None`
    /// leaves it to `[presence] release`. Only a profile that caps the GPU
    /// takes one.
    pub release: Option<ReleaseMode>,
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

    /// Whether the profile caps the GPU at all: a group `gpu` or a class's
    /// own `gpu` sub-cap.
    pub fn caps_gpu(&self) -> bool {
        self.caps.gpu.is_some() || self.class_caps.values().any(|c| c.gpu.is_some())
    }
}

/// What a trigger watches (PT-GAME, docs/PARTICIPATION.md P6).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum TriggerSource {
    /// A game runs under Feral GameMode: its D-Bus `ClientCount` is above 0.
    Gamemode,
    /// The active X11 window (X11 or XWayland) is fullscreen.
    Fullscreen,
    /// A process of one of these names runs.
    Process {
        /// Process names (`comm`, or the last part of `argv[0]`).
        names: Vec<String>,
    },
    /// A process BLUT did not launch uses more than `above_mib` of GPU
    /// memory (compute or graphics).
    GpuForeign {
        /// The threshold, MiB.
        above_mib: f64,
        /// Process names never counted (a compositor, a browser).
        ignore: Vec<String>,
    },
}

impl TriggerSource {
    /// The `source` keyword.
    pub fn as_str(&self) -> &'static str {
        match self {
            TriggerSource::Gamemode => "gamemode",
            TriggerSource::Fullscreen => "fullscreen",
            TriggerSource::Process { .. } => "process",
            TriggerSource::GpuForeign { .. } => "gpu_foreign",
        }
    }

    /// The reading the trigger watches.
    pub fn metric(&self) -> Metric {
        match self {
            TriggerSource::Gamemode => Metric::GamemodeClients,
            TriggerSource::Fullscreen => Metric::FullscreenWindow,
            TriggerSource::Process { names } => Metric::ProcessCount {
                names: names.clone(),
            },
            TriggerSource::GpuForeign { ignore, .. } => Metric::GpuForeignMib {
                ignore: ignore.clone(),
            },
        }
    }

    /// The trigger is active while the reading is above this.
    pub fn above(&self) -> f64 {
        match self {
            TriggerSource::GpuForeign { above_mib, .. } => *above_mib,
            _ => 0.0,
        }
    }
}

/// `[presence] mode` (docs/PARTICIPATION.md P16, owner decision of
/// 2027-01-01): how much BLUT may take while the owner is there. Set in
/// `broker.toml`, or live with `blut host presence mode`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ParticipationMode {
    /// Presence detection decides: present runs the present profile, idle
    /// (or locked) for `away_idle_secs` runs `away`, a trigger its profile
    /// (the default: the behaviour before modes).
    #[default]
    Auto,
    /// The desktop first, whatever the readings: the responsive profile
    /// (`responsive_profile`), limited or paused (`responsive`).
    Responsive,
    /// Finish jobs in the background: the background profile
    /// (`background_profile`) while present, `away` once away.
    Background,
}

impl ParticipationMode {
    /// The name `broker.toml` and the CLI use.
    pub fn as_str(self) -> &'static str {
        match self {
            ParticipationMode::Auto => "auto",
            ParticipationMode::Responsive => "responsive",
            ParticipationMode::Background => "background",
        }
    }
}

impl std::str::FromStr for ParticipationMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(ParticipationMode::Auto),
            "responsive" => Ok(ParticipationMode::Responsive),
            "background" => Ok(ParticipationMode::Background),
            other => Err(format!(
                "mode = {other:?}: write auto (presence decides), responsive (the desktop \
                 first) or background (finish jobs while present)"
            )),
        }
    }
}

/// What `responsive` does (P16): run the responsive profile (`limited`, the
/// default), or run it and start nothing new of its classes (`paused`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Responsive {
    /// The responsive profile's caps; work starts within them.
    #[default]
    Limited,
    /// The responsive profile's caps, and no new node of its classes
    /// starts; `--freezable` batch work is frozen where `[presence.freeze]`
    /// allows it.
    Paused,
}

impl Responsive {
    /// The name `broker.toml` and the CLI use.
    pub fn as_str(self) -> &'static str {
        match self {
            Responsive::Limited => "limited",
            Responsive::Paused => "paused",
        }
    }
}

impl std::str::FromStr for Responsive {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "limited" => Ok(Responsive::Limited),
            "paused" => Ok(Responsive::Paused),
            other => Err(format!(
                "responsive = {other:?}: write limited (the responsive profile's caps) or \
                 paused (and no new start)"
            )),
        }
    }
}

/// The day names a window takes, Monday first.
const DAYS: [&str; 7] = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"];

/// One `[[presence.windows]]` entry (P16): local times when the desktop
/// comes first, whatever the mode.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Window {
    /// `name`, else `window <n>`: how reports name it.
    pub name: String,
    /// The days it starts on, Monday first.
    pub days: [bool; 7],
    /// Its start, minutes after local midnight.
    pub start_min: u32,
    /// Its end, minutes after local midnight (1440 is midnight at the end
    /// of the day). Before `start_min`, it ends the next day.
    pub end_min: u32,
    /// Limited or paused; `None` is `[presence] responsive`.
    pub responsive: Option<Responsive>,
}

impl Window {
    /// Whether the window covers `minute` (after local midnight) of the day
    /// `weekday` (0 is Monday). A window that ends past midnight covers the
    /// start of the next day too.
    pub fn covers(&self, weekday: usize, minute: u32) -> bool {
        let day = weekday % 7;
        if self.start_min < self.end_min {
            return self.days[day] && (self.start_min..self.end_min).contains(&minute);
        }
        let yesterday = (day + 6) % 7;
        (self.days[day] && minute >= self.start_min)
            || (self.days[yesterday] && minute < self.end_min)
    }

    /// `mon,tue 09:00-17:00` as the reports print it.
    pub fn describe(&self) -> String {
        let days: Vec<&str> = (0..7).filter(|d| self.days[*d]).map(|d| DAYS[d]).collect();
        let days = if days.len() == 7 {
            "every day".to_string()
        } else {
            days.join(",")
        };
        let hm = |m: u32| format!("{:02}:{:02}", m / 60, m % 60);
        format!("{days} {}-{}", hm(self.start_min), hm(self.end_min))
    }
}

/// The name of the profile `background` runs unless `background_profile`
/// says otherwise; BLUT defines it when the configuration does not.
pub const BACKGROUND_PROFILE: &str = "background";

/// The default `above_mib` of a `gpu_foreign` trigger: above what a desktop
/// compositor and a browser hold.
pub const DEFAULT_GPU_FOREIGN_MIB: f64 = 1024.0;

/// The longest `linger_secs` of a trigger.
pub const MAX_LINGER_SECS: u64 = 3600;

/// One `[[presence.triggers]]` entry (PT-GAME, docs/PARTICIPATION.md P6):
/// while `source` is active, `profile` is in force; it reverts
/// `linger_secs` after the source was last seen active.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Trigger {
    /// `name`, else the source keyword: how reports name it.
    pub name: String,
    /// What it watches.
    pub source: TriggerSource,
    /// The profile it selects: `present`, `away` or a named profile.
    pub profile: String,
    /// How long the profile stays after the source was last active.
    pub linger_secs: u64,
    /// How the trigger takes the GPU back (P12); `None` leaves it to the
    /// profile, then to `[presence] release`.
    pub release: Option<ReleaseMode>,
}

/// The default of `[presence] preempt_grace_secs`.
pub const DEFAULT_PREEMPT_GRACE_SECS: u64 = 120;

/// The largest `[presence] preempt_grace_secs`.
pub const MAX_PREEMPT_GRACE_SECS: u64 = 3600;

/// The default of `[presence] drain_max_secs`.
pub const DEFAULT_DRAIN_MAX_SECS: u64 = 1800;

/// The smallest `[presence] drain_max_secs`.
pub const MIN_DRAIN_MAX_SECS: u64 = 60;

/// The largest `[presence] drain_max_secs`.
pub const MAX_DRAIN_MAX_SECS: u64 = 86_400;

/// Where a release mode came from (P12), first match wins: the owner's
/// request (`blut host presence set --release`), the trigger in force, the
/// profile in force, else `[presence] release`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReleaseSource {
    /// `blut host presence set --release`.
    Request,
    /// `[[presence.triggers]] release` of the trigger in force.
    Trigger,
    /// `release` of the profile in force.
    Profile,
    /// `[presence] release`.
    Default,
}

impl ReleaseSource {
    /// The name the reports print.
    pub fn as_str(self) -> &'static str {
        match self {
            ReleaseSource::Request => "request",
            ReleaseSource::Trigger => "trigger",
            ReleaseSource::Profile => "profile",
            ReleaseSource::Default => "default",
        }
    }
}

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
    /// An active remote session that saw input within `remote_idle_secs`
    /// means present (default true).
    pub remote_is_present: bool,
    /// A remote session idle this long no longer means present (default
    /// `away_idle_secs`). Its idle time is logind's `IdleSinceHint`, else
    /// its TTY's access time; a session with neither shows no activity.
    pub remote_idle_secs: u64,
    /// Readings that mean present; any one is enough.
    pub present_if: Vec<PresentIf>,
    /// `[presence.pressure]`.
    pub pressure: PressureConfig,
    /// `[presence.profiles.present]`, also used while presence is unknown.
    pub present: PresenceProfile,
    /// `[presence.profiles.away]`.
    pub away: PresenceProfile,
    /// The named profiles a trigger or the mode selects
    /// (`[presence.profiles.<name>]`, PT-GAME, P16), by name, with BLUT's
    /// own [`BACKGROUND_PROFILE`] when the configuration defines none.
    pub named: BTreeMap<String, PresenceProfile>,
    /// `[[presence.triggers]]` in priority order: the first active one picks
    /// the profile (PT-GAME).
    pub triggers: Vec<Trigger>,
    /// `[presence.freeze]`.
    pub freeze: FreezeConfig,
    /// `slice`: the slice the participation caps go on (PT-CAP). `None`
    /// derives it from `[queue.slices]` (`broker::presence_caps`).
    pub slice: Option<String>,
    /// How long a preemptible GPU node has, after SIGTERM, to checkpoint and
    /// exit when a profile takes the GPU away, before it is killed (default
    /// 120; docs/HOST_SCHEDULING.md, PT-GPU).
    pub preempt_grace_secs: u64,
    /// How a profile takes the GPU back when nothing more specific says
    /// (default `graceful`; docs/PARTICIPATION.md P12, PT-REL).
    pub release: ReleaseMode,
    /// A drain (`next-checkpoint`) still pending after this long becomes
    /// `graceful` (default 1800, 60 to 86400).
    pub drain_max_secs: u64,
    /// `mode` (P16): `auto` (the default), `responsive` or `background`.
    /// `blut host presence mode` sets it live, over this one.
    pub mode: ParticipationMode,
    /// `responsive`: limited (the default) or paused.
    pub responsive: Responsive,
    /// `responsive_profile`: the profile `responsive` runs (default
    /// `present`).
    pub responsive_profile: String,
    /// `background_profile`: the profile `background` runs while present
    /// (default `background`, which BLUT defines when the configuration
    /// does not: the present profile's classes at what memory is free less
    /// its reserve, with its GPU caps, and no CPU, I/O or memory cap or pin
    /// on the slice).
    pub background_profile: String,
    /// `idle_takes_over` (default true): idleness or the lock (away) moves
    /// BLUT to the away profile. `false` keeps the present profile's
    /// limits while away; only an override (`blut host presence set away`)
    /// gives BLUT the away profile then.
    pub idle_takes_over: bool,
    /// `[[presence.windows]]`: local times when the desktop comes first.
    pub windows: Vec<Window>,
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
            remote_idle_secs: 900,
            present_if: Vec::new(),
            pressure: PressureConfig::default(),
            present: PresenceProfile::default(),
            away: PresenceProfile::default(),
            named: BTreeMap::new(),
            triggers: Vec::new(),
            freeze: FreezeConfig::default(),
            slice: None,
            preempt_grace_secs: DEFAULT_PREEMPT_GRACE_SECS,
            release: ReleaseMode::Graceful,
            drain_max_secs: DEFAULT_DRAIN_MAX_SECS,
            mode: ParticipationMode::Auto,
            responsive: Responsive::Limited,
            responsive_profile: "present".to_string(),
            background_profile: BACKGROUND_PROFILE.to_string(),
            idle_takes_over: true,
            windows: Vec::new(),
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

    /// The profile in force and its name: the profile an active trigger
    /// selected (`trigger`, PT-GAME), else the one of `state`. A trigger
    /// profile the configuration no longer has falls back to `state`.
    pub fn profile_for<'a>(
        &'a self,
        state: PresenceState,
        trigger: Option<&'a str>,
    ) -> (&'a str, &'a PresenceProfile) {
        match trigger {
            Some("present") => ("present", &self.present),
            Some("away") => ("away", &self.away),
            Some(name) => match self.named.get_key_value(name) {
                Some((name, profile)) => (name.as_str(), profile),
                None => self.profile(state),
            },
            None => self.profile(state),
        }
    }

    /// Every profile with its name: `present`, `away`, then the named ones.
    pub fn profiles(&self) -> impl Iterator<Item = (&str, &PresenceProfile)> {
        [("present", &self.present), ("away", &self.away)]
            .into_iter()
            .chain(self.named.iter().map(|(n, p)| (n.as_str(), p)))
    }

    /// The profile called `name`: `present`, `away` or a named one.
    pub fn profile_named(&self, name: &str) -> Option<&PresenceProfile> {
        self.profiles().find(|(n, _)| *n == name).map(|(_, p)| p)
    }

    /// The release mode in force and where it came from (P12), first match
    /// wins: `request` (the override's `--release`), the trigger in force
    /// (`trigger`: its name and the profile it selects), `profile` (the
    /// profile in force), else `[presence] release`.
    pub fn release_mode(
        &self,
        request: Option<ReleaseMode>,
        trigger: Option<(&str, &str)>,
        profile: &PresenceProfile,
    ) -> (ReleaseMode, ReleaseSource) {
        if let Some(mode) = request {
            return (mode, ReleaseSource::Request);
        }
        let from_trigger = trigger.and_then(|(name, selects)| {
            self.triggers
                .iter()
                .find(|t| t.name == name && t.profile == selects)
                .and_then(|t| t.release)
        });
        if let Some(mode) = from_trigger {
            return (mode, ReleaseSource::Trigger);
        }
        match profile.release {
            Some(mode) => (mode, ReleaseSource::Profile),
            None => (self.release, ReleaseSource::Default),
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
    /// `None`: `away_idle_secs`.
    remote_idle_secs: Option<u64>,
    present_if: Vec<RawPresentIf>,
    pressure: RawPressure,
    profiles: BTreeMap<String, RawProfile>,
    triggers: Vec<RawTrigger>,
    freeze: RawFreeze,
    slice: Option<String>,
    preempt_grace_secs: u64,
    release: Option<String>,
    drain_max_secs: u64,
    mode: Option<String>,
    responsive: Option<String>,
    responsive_profile: Option<String>,
    background_profile: Option<String>,
    idle_takes_over: bool,
    windows: Vec<RawWindow>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawWindow {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    days: Option<Vec<String>>,
    #[serde(default)]
    hours: Option<String>,
    #[serde(default)]
    responsive: Option<String>,
}

impl RawWindow {
    fn check(self, i: usize) -> Result<Window, String> {
        let t = format!("[[presence.windows]] {i}");
        let mut days = [false; 7];
        match &self.days {
            None => days = [true; 7],
            Some(list) if list.is_empty() => {
                return Err(refusal(
                    &t,
                    "days = []: name at least one day, or leave days out",
                ));
            }
            Some(list) => {
                for day in list {
                    let key = day.trim().to_ascii_lowercase();
                    let at = DAYS
                        .iter()
                        .position(|d| key == *d || (key.len() > 3 && key.starts_with(d)));
                    match at {
                        Some(at) => days[at] = true,
                        None => {
                            return Err(refusal(
                                &t,
                                format!("days: {day:?} is not a day: write mon, tue, ... sun"),
                            ));
                        }
                    }
                }
            }
        }
        let (start_min, end_min) = match self.hours.as_deref() {
            None => (0, 24 * 60),
            Some(text) => parse_hours(text).ok_or_else(|| {
                refusal(
                    &t,
                    format!(
                        "hours = {text:?}: write local times HH:MM-HH:MM, such as \"09:00-17:30\" \
                         (\"22:00-06:00\" ends the next day; \"00:00-24:00\" is all day)"
                    ),
                )
            })?,
        };
        let responsive = self
            .responsive
            .as_deref()
            .map(|r| r.parse::<Responsive>().map_err(|e| refusal(&t, e)))
            .transpose()?;
        let name = match self.name {
            Some(name) if name.trim().is_empty() || name.chars().any(char::is_control) => {
                return Err(refusal(
                    &t,
                    "name: write some text without control characters",
                ));
            }
            Some(name) => name,
            None => format!("window {i}"),
        };
        Ok(Window {
            name,
            days,
            start_min,
            end_min,
            responsive,
        })
    }
}

/// `HH:MM-HH:MM`: the minutes after midnight of both ends. `24:00` only
/// ends a window; a window of no length is refused.
fn parse_hours(text: &str) -> Option<(u32, u32)> {
    let minute = |part: &str, end: bool| -> Option<u32> {
        let (h, m) = part.trim().split_once(':')?;
        let (h, m): (u32, u32) = (h.parse().ok()?, m.parse().ok()?);
        if m > 59 || h > 24 || (h == 24 && (m != 0 || !end)) {
            return None;
        }
        Some(h * 60 + m)
    };
    let (a, b) = text.split_once('-')?;
    let (start, end) = (minute(a, false)?, minute(b, true)?);
    (start != end).then_some((start, end))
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
            remote_idle_secs: None,
            present_if: Vec::new(),
            pressure: RawPressure::default(),
            profiles: BTreeMap::new(),
            triggers: Vec::new(),
            freeze: RawFreeze::default(),
            slice: None,
            preempt_grace_secs: d.preempt_grace_secs,
            release: None,
            drain_max_secs: d.drain_max_secs,
            mode: None,
            responsive: None,
            responsive_profile: None,
            background_profile: None,
            idle_takes_over: d.idle_takes_over,
            windows: Vec::new(),
        }
    }
}

/// A `release` value: `next-checkpoint`, `graceful` or `now`.
fn parse_release(table: &str, value: &str) -> Result<ReleaseMode, String> {
    value.parse().map_err(|_| {
        refusal(
            table,
            format!(
                "release = {value:?} is not a release mode: write next-checkpoint (stop at the \
                 next checkpoint), graceful (checkpoint and exit now) or now (kill at once)"
            ),
        )
    })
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
struct RawProfile {
    classes: Vec<QueueClass>,
    cpu: Option<toml::Value>,
    ram: Option<toml::Value>,
    ram_reserve: Option<toml::Value>,
    io: Option<toml::Value>,
    cpuset: Option<toml::Value>,
    gpu: Option<toml::Value>,
    gpu_hold: Option<RawGpuHold>,
    freeze_batch: bool,
    release: Option<String>,
    ci: Option<CapacityConfig>,
    batch: Option<CapacityConfig>,
    /// Refused when present: interactive work is never capped.
    interactive: Option<toml::Value>,
}

/// One `[[presence.triggers]]` entry as written; which keys a source takes
/// is checked in [`RawTrigger::check`].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTrigger {
    source: String,
    profile: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    linger_secs: u64,
    #[serde(default)]
    names: Option<Vec<String>>,
    #[serde(default)]
    above_mib: Option<f64>,
    #[serde(default)]
    ignore: Option<Vec<String>>,
    #[serde(default)]
    release: Option<String>,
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
        if self.remote_idle_secs == Some(0) {
            return Err(refusal(
                T,
                "remote_idle_secs must be at least 1; remote_is_present = false ignores \
                 remote sessions",
            ));
        }
        if let Some(slice) = &self.slice
            && !crate::containment::valid_slice_name(slice)
        {
            return Err(refusal(
                T,
                format!(
                    "slice = {slice:?} is not a slice unit name ([A-Za-z0-9_.:-], ending in .slice)"
                ),
            ));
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
        if !(MIN_DRAIN_MAX_SECS..=MAX_DRAIN_MAX_SECS).contains(&self.drain_max_secs) {
            return Err(refusal(
                T,
                format!(
                    "drain_max_secs = {} must be {MIN_DRAIN_MAX_SECS} to {MAX_DRAIN_MAX_SECS}: \
                     how long a job may take to reach its next checkpoint before it is asked \
                     to stop at once",
                    self.drain_max_secs
                ),
            ));
        }
        let release = self
            .release
            .as_deref()
            .map(|r| parse_release(T, r))
            .transpose()?
            .unwrap_or_default();
        let mut profiles = self.profiles;
        let present = profiles
            .remove("present")
            .unwrap_or_default()
            .check("present")?;
        let away = profiles.remove("away").unwrap_or_default().check("away")?;
        let mut triggers = Vec::new();
        for (i, raw) in self.triggers.into_iter().enumerate() {
            triggers.push(raw.check(i)?);
        }
        for (i, trigger) in triggers.iter().enumerate() {
            let known = matches!(trigger.profile.as_str(), "present" | "away")
                || profiles.contains_key(&trigger.profile);
            if !known {
                return Err(refusal(
                    &format!("[[presence.triggers]] {i}"),
                    format!(
                        "profile = {:?} names no profile: define [presence.profiles.{}], or \
                         use present or away",
                        trigger.profile, trigger.profile
                    ),
                ));
            }
        }
        let mut named = BTreeMap::new();
        for (name, raw) in profiles {
            let t = format!("[presence.profiles.{name}]");
            if !valid_profile_name(&name) {
                return Err(refusal(
                    &t,
                    "a profile name is lowercase letters, digits, `-` and `_`",
                ));
            }
            if name == blut_types::history::UNKNOWN_PROFILE {
                return Err(refusal(
                    &t,
                    "the name `unknown` is reserved: the run history files runs recorded \
                     under no known profile under it",
                ));
            }
            let by_mode = self.responsive_profile.as_deref() == Some(name.as_str())
                || self
                    .background_profile
                    .as_deref()
                    .unwrap_or(BACKGROUND_PROFILE)
                    == name;
            if !by_mode && !triggers.iter().any(|tr: &Trigger| tr.profile == name) {
                return Err(refusal(
                    &t,
                    format!(
                        "no trigger selects the profile `{name}`: only present, away, the \
                         profiles of [[presence.triggers]], responsive_profile and \
                         background_profile are profiles"
                    ),
                ));
            }
            named.insert(name.clone(), raw.check(&name)?);
        }
        for (i, trigger) in triggers.iter().enumerate() {
            let takes_gpu = match trigger.profile.as_str() {
                "present" => present.caps_gpu(),
                "away" => away.caps_gpu(),
                name => named.get(name).is_some_and(PresenceProfile::caps_gpu),
            };
            if trigger.release.is_some() && !takes_gpu {
                return Err(refusal(
                    &format!("[[presence.triggers]] {i}"),
                    format!(
                        "release says how the trigger takes the GPU back, and its profile `{}` \
                         takes none: set gpu in [presence.profiles.{}], or leave release out",
                        trigger.profile, trigger.profile
                    ),
                ));
            }
        }
        let mode = self
            .mode
            .as_deref()
            .map(|m| m.parse::<ParticipationMode>().map_err(|e| refusal(T, e)))
            .transpose()?
            .unwrap_or_default();
        let responsive = self
            .responsive
            .as_deref()
            .map(|r| r.parse::<Responsive>().map_err(|e| refusal(T, e)))
            .transpose()?
            .unwrap_or_default();
        // The profile `background` runs: the owner's, else BLUT's own, the
        // present profile's classes at what memory is free less its
        // reserve, with its GPU caps (so a switch to it takes no GPU away
        // and gives none the present profile withholds) and no cap on the
        // slice: no CPU, I/O or memory cap, no pin.
        if !named.contains_key(BACKGROUND_PROFILE) {
            let classes = present.classes.clone();
            let free_ram_reserve = (!classes.is_empty())
                .then(|| present.free_ram_reserve.unwrap_or(DEFAULT_DESKTOP_RESERVE));
            named.insert(
                BACKGROUND_PROFILE.to_string(),
                PresenceProfile {
                    classes,
                    free_ram_reserve,
                    caps: present.caps.clone(),
                    class_caps: present.class_caps.clone(),
                    gpu_hold: present.gpu_hold.clone(),
                    release: present.release,
                    ..PresenceProfile::default()
                },
            );
        }
        let known = |name: &str| matches!(name, "present" | "away") || named.contains_key(name);
        let responsive_profile = self
            .responsive_profile
            .unwrap_or_else(|| "present".to_string());
        if responsive_profile == "away" || !known(&responsive_profile) {
            return Err(refusal(
                T,
                format!(
                    "responsive_profile = {responsive_profile:?}: name present or a profile of \
                     [presence.profiles] other than away, whose caps keep the desktop first"
                ),
            ));
        }
        let background_profile = self
            .background_profile
            .unwrap_or_else(|| BACKGROUND_PROFILE.to_string());
        if !known(&background_profile) {
            return Err(refusal(
                T,
                format!(
                    "background_profile = {background_profile:?} names no profile: define \
                     [presence.profiles.{background_profile}], or leave it out for BLUT's own"
                ),
            ));
        }
        let mut windows = Vec::new();
        for (i, raw) in self.windows.into_iter().enumerate() {
            windows.push(raw.check(i + 1)?);
        }
        let freezes = named.values().any(|p: &PresenceProfile| p.freeze_batch);
        let mut present_if = Vec::new();
        for (i, entry) in self.present_if.into_iter().enumerate() {
            check_metric(T, &format!("present_if[{i}]"), &entry.metric, entry.above)?;
            present_if.push(PresentIf {
                metric: entry.metric,
                above: entry.above,
            });
        }
        let freeze = self.freeze.check()?;
        if freezes && freeze.classes.is_empty() {
            return Err(refusal(
                "[presence.profiles]",
                "freeze_batch needs freezing on: set [presence.freeze] classes = [\"batch\"]",
            ));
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
            remote_idle_secs: self.remote_idle_secs.unwrap_or(self.away_idle_secs),
            present_if,
            pressure: self.pressure.check()?,
            present,
            away,
            named,
            triggers,
            freeze,
            slice: self.slice,
            preempt_grace_secs: self.preempt_grace_secs,
            release,
            drain_max_secs: self.drain_max_secs,
            mode,
            responsive,
            responsive_profile,
            background_profile,
            idle_takes_over: self.idle_takes_over,
            windows,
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
        let ram = self.ram.as_ref().map(|v| parse_ram(t, v)).transpose()?;
        let reserve = self
            .ram_reserve
            .as_ref()
            .map(|v| parse_ram_reserve(t, v))
            .transpose()?;
        let free_ram_reserve = match ram {
            Some(Ram::Fixed(_)) if reserve.is_some() => {
                return Err(refusal(
                    t,
                    "ram_reserve goes with ram = \"free\": a fixed ram cap is what BLUT may use, \
                     and reserves nothing beside it",
                ));
            }
            Some(Ram::Free) | None if name == "away" && (ram.is_some() || reserve.is_some()) => {
                return Err(refusal(
                    t,
                    "away reserves nothing for a desktop that is not there: ram = \"free\" and \
                     ram_reserve belong to present and the named profiles",
                ));
            }
            Some(Ram::Fixed(_)) => None,
            Some(Ram::Free) => Some(reserve.unwrap_or(DEFAULT_DESKTOP_RESERVE)),
            None if name != "away" && !classes.is_empty() => {
                Some(reserve.unwrap_or(DEFAULT_DESKTOP_RESERVE))
            }
            None if reserve.is_some() => {
                return Err(refusal(
                    t,
                    "ram_reserve without classes reserves nothing: name the classes (ci, batch)",
                ));
            }
            None => None,
        };
        let mut slice_caps = SliceCaps {
            cpu: self.cpu.as_ref().map(|v| parse_cpu(t, v)).transpose()?,
            ram_bytes: match ram {
                Some(Ram::Fixed(bytes)) => Some(bytes),
                _ => None,
            },
            io_weight: self.io.as_ref().map(|v| parse_io(t, v)).transpose()?,
            cpuset: None,
        };
        // PT-PIN (owner decision of 2026-12-24): a profile that caps BLUT's
        // slice while the owner is there also keeps it off the desktop's
        // cores; `away` uses every CPU.
        slice_caps.cpuset = match &self.cpuset {
            Some(v) => parse_cpuset(t, v)?,
            None if name != "away" && !slice_caps.is_empty() => Some(CpuSet::Auto),
            None => None,
        };
        let caps = CapacityConfig {
            gpu: self
                .gpu
                .as_ref()
                .map(|v| parse_gpu(t, v))
                .transpose()?
                .flatten(),
            ..CapacityConfig::default()
        };
        let capped = !slice_caps.is_empty() || self.gpu.is_some() || ram == Some(Ram::Free);
        let mut class_caps = BTreeMap::new();
        for (class, sub) in [(QueueClass::Ci, self.ci), (QueueClass::Batch, self.batch)] {
            let Some(sub) = sub else { continue };
            if sub.cpu_millis.is_some() || sub.ram_bytes.is_some() {
                return Err(refusal(
                    t,
                    format!(
                        "a {class} sub-cap takes only gpu: cpu and ram are participation caps \
                         on BLUT's slice as a whole, set on the profile (PT-CAP)"
                    ),
                ));
            }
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
        if self.freeze_batch && matches!(name, "present" | "away") {
            return Err(refusal(
                t,
                "freeze_batch applies only to a profile a trigger selects \
                 ([[presence.triggers]]); present freezes on session CPU pressure",
            ));
        }
        if self.freeze_batch && !classes.contains(&QueueClass::Batch) {
            return Err(refusal(t, "freeze_batch needs batch in classes"));
        }
        if classes.is_empty() && (capped || self.gpu_hold.is_some()) {
            return Err(refusal(
                t,
                "caps without classes cap nothing: name the classes (ci, batch)",
            ));
        }
        let release = self
            .release
            .as_deref()
            .map(|r| parse_release(t, r))
            .transpose()?;
        let caps_gpu = caps.gpu.is_some()
            || class_caps
                .values()
                .any(|c: &CapacityConfig| c.gpu.is_some());
        if release.is_some() && !caps_gpu {
            return Err(refusal(
                t,
                "release says how the profile takes the GPU back, and it takes none: set gpu \
                 (false, or a number of GPUs), or leave release out",
            ));
        }
        Ok(PresenceProfile {
            classes,
            caps,
            slice_caps,
            gpu_hold: self.gpu_hold.map(|h| GpuHold {
                metric: h.metric,
                above: h.above,
            }),
            class_caps,
            freeze_batch: self.freeze_batch,
            release,
            free_ram_reserve,
        })
    }
}

/// Lowercase ASCII letters, digits, `-` and `_`, not empty.
pub(crate) fn valid_profile_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

/// Process names: not empty, no empty or `/`-holding name.
fn check_names(t: &str, key: &str, names: &[String]) -> Result<(), String> {
    if let Some(bad) = names
        .iter()
        .find(|n| n.trim().is_empty() || n.contains('/') || n.contains('\0'))
    {
        return Err(refusal(
            t,
            format!("{key}: {bad:?} is not a process name (no `/`, not empty)"),
        ));
    }
    Ok(())
}

impl RawTrigger {
    fn check(self, i: usize) -> Result<Trigger, String> {
        let t = format!("[[presence.triggers]] {i}");
        let t = t.as_str();
        let refuse_key = |key: &str, present: bool| {
            if present {
                Err(refusal(
                    t,
                    format!("source = \"{}\" takes no `{key}`", self.source),
                ))
            } else {
                Ok(())
            }
        };
        let source = match self.source.as_str() {
            "gamemode" | "fullscreen" => {
                refuse_key("names", self.names.is_some())?;
                refuse_key("above_mib", self.above_mib.is_some())?;
                refuse_key("ignore", self.ignore.is_some())?;
                if self.source == "gamemode" {
                    TriggerSource::Gamemode
                } else {
                    TriggerSource::Fullscreen
                }
            }
            "process" => {
                refuse_key("above_mib", self.above_mib.is_some())?;
                refuse_key("ignore", self.ignore.is_some())?;
                let names = self.names.clone().unwrap_or_default();
                if names.is_empty() {
                    return Err(refusal(
                        t,
                        "source = \"process\" needs names = [\"...\"], the process names to watch",
                    ));
                }
                check_names(t, "names", &names)?;
                TriggerSource::Process { names }
            }
            "gpu_foreign" => {
                refuse_key("names", self.names.is_some())?;
                let above_mib = self.above_mib.unwrap_or(DEFAULT_GPU_FOREIGN_MIB);
                if !(above_mib.is_finite() && above_mib >= 0.0) {
                    return Err(refusal(
                        t,
                        format!("above_mib = {above_mib}: write MiB, 0 or more"),
                    ));
                }
                let ignore = self.ignore.clone().unwrap_or_default();
                check_names(t, "ignore", &ignore)?;
                TriggerSource::GpuForeign { above_mib, ignore }
            }
            other => {
                return Err(refusal(
                    t,
                    format!(
                        "source = {other:?} is not a trigger: write gamemode, fullscreen, \
                         process or gpu_foreign"
                    ),
                ));
            }
        };
        if self.linger_secs > MAX_LINGER_SECS {
            return Err(refusal(
                t,
                format!(
                    "linger_secs = {} must be at most {MAX_LINGER_SECS}",
                    self.linger_secs
                ),
            ));
        }
        let name = self.name.unwrap_or_else(|| source.as_str().to_string());
        if name.trim().is_empty() {
            return Err(refusal(t, "name must not be empty"));
        }
        let release = self
            .release
            .as_deref()
            .map(|r| parse_release(t, r))
            .transpose()?;
        Ok(Trigger {
            name,
            source,
            profile: self.profile,
            linger_secs: self.linger_secs,
            release,
        })
    }
}

/// `cpu`: cores (`4`, `2.5`), a ceiling (`"40%"`) or a floor and a ceiling
/// (`"10-40%"`, `"10%-40%"`), percent of the whole machine.
fn parse_cpu(t: &str, v: &toml::Value) -> Result<CpuShare, String> {
    let bad = |why: String| {
        refusal(
            t,
            format!(
                "cpu = {v}: {why}; write a number of CPUs (cpu = 4), a ceiling (\"40%\") \
                 or a floor and a ceiling (\"10-40%\")"
            ),
        )
    };
    let cores = |c: f64| {
        if c.is_finite() && c > 0.0 {
            Ok(CpuShare::new(CpuCeiling::Cores(c)))
        } else {
            Err(bad("a number of CPUs must be above 0".into()))
        }
    };
    match v {
        toml::Value::Integer(n) => cores(*n as f64),
        toml::Value::Float(f) => cores(*f),
        toml::Value::String(text) => {
            let text = text.trim();
            let Some(body) = text.strip_suffix('%') else {
                return Err(bad("a string must be a percent".into()));
            };
            let pct = |s: &str| -> Result<f64, String> {
                let s = s.trim();
                let s = s.strip_suffix('%').unwrap_or(s).trim();
                match s.parse::<f64>() {
                    Ok(p) if p.is_finite() => Ok(p),
                    _ => Err(bad(format!("{s:?} is not a number"))),
                }
            };
            let (floor, ceiling) = match body.split_once('-') {
                Some((lo, hi)) => (Some(pct(lo)?), pct(hi)?),
                None => (None, pct(body)?),
            };
            if !(ceiling > 0.0 && ceiling <= 100.0) {
                return Err(bad("the ceiling must be above 0% and at most 100%".into()));
            }
            if let Some(floor) = floor
                && !(0.0..=ceiling).contains(&floor)
            {
                return Err(bad("the floor must be from 0% to the ceiling".into()));
            }
            Ok(CpuShare::new(CpuCeiling::Percent(ceiling)).with_floor_pct(floor))
        }
        _ => Err(bad("not a number or a string".into())),
    }
}

/// The default `ram_reserve` of a profile with the free-memory budget: what
/// stays free for the desktop while it is in force, the 8 GB the owner's own
/// `batch_free_ram` rule keeps free for it.
pub const DEFAULT_DESKTOP_RESERVE: u64 = 8 << 30;

/// A profile's `ram` as written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ram {
    /// A size: the slice's `MemoryMax=`, and the capped classes' footprints
    /// fit it.
    Fixed(u64),
    /// `"free"`: what is free now less `ram_reserve`.
    Free,
}

/// `ram`: `"free"`, a size (`"6G"`) or bytes, above 0.
fn parse_ram(t: &str, v: &toml::Value) -> Result<Ram, String> {
    if v.as_str().is_some_and(|s| s.trim() == "free") {
        return Ok(Ram::Free);
    }
    let bytes = match v {
        toml::Value::Integer(n) => u64::try_from(*n).ok(),
        toml::Value::String(s) => crate::containment::memsize::parse_memsize(s),
        _ => None,
    };
    match bytes {
        Some(b) if b > 0 => Ok(Ram::Fixed(b)),
        _ => Err(refusal(
            t,
            format!(
                "ram = {v}: write a size above 0, such as \"6G\" or \"512M\", or \"free\" \
                 (what is free less ram_reserve)"
            ),
        )),
    }
}

/// `ram_reserve`: a size (`"8G"`) or bytes, 0 or more (0 keeps only
/// `[queue.admission] reserve` free).
fn parse_ram_reserve(t: &str, v: &toml::Value) -> Result<u64, String> {
    let bytes = match v {
        toml::Value::Integer(n) => u64::try_from(*n).ok(),
        toml::Value::String(s) if s.trim() == "0" => Some(0),
        toml::Value::String(s) => crate::containment::memsize::parse_memsize(s),
        _ => None,
    };
    bytes.ok_or_else(|| {
        refusal(
            t,
            format!(
                "ram_reserve = {v}: write a size, such as \"8G\": what stays free for the \
                 desktop while the profile is in force"
            ),
        )
    })
}

/// `io`: an `IOWeight=`, 1 to 10000.
fn parse_io(t: &str, v: &toml::Value) -> Result<u16, String> {
    match v.as_integer() {
        Some(n) if (1..=10_000).contains(&n) => Ok(n as u16),
        _ => Err(refusal(
            t,
            format!("io = {v}: write an IO weight from 1 to 10000 (systemd's IOWeight=)"),
        )),
    }
}

/// `cpuset`: `"auto"` (the efficiency cores), `"off"` (no pin, `None`) or
/// a CPU list (`"16-31"`) of at least one CPU.
fn parse_cpuset(t: &str, v: &toml::Value) -> Result<Option<CpuSet>, String> {
    let bad = |why: String| {
        refusal(
            t,
            format!(
                "cpuset = {v}: {why}; write \"auto\" (the efficiency cores), \"off\" (no pin) \
                 or a CPU list such as \"16-31\""
            ),
        )
    };
    let Some(text) = v.as_str().map(str::trim) else {
        return Err(bad("not a string".into()));
    };
    match text {
        "auto" => Ok(Some(CpuSet::Auto)),
        "off" => Ok(None),
        list => {
            let cpus = parse_cpu_list(list).map_err(bad)?;
            if cpus.is_empty() {
                return Err(bad("no CPU".into()));
            }
            Ok(Some(CpuSet::List(format_cpu_list(&cpus))))
        }
    }
}

/// `gpu`: `false` (no GPU: a cap of 0), `true` (no cap) or a device count.
fn parse_gpu(t: &str, v: &toml::Value) -> Result<Option<u32>, String> {
    match v {
        toml::Value::Boolean(false) => Ok(Some(0)),
        toml::Value::Boolean(true) => Ok(None),
        toml::Value::Integer(n) => u32::try_from(*n)
            .map(Some)
            .map_err(|_| refusal(t, format!("gpu = {n}: write true, false or a device count"))),
        _ => Err(refusal(
            t,
            format!("gpu = {v}: write true, false or a device count"),
        )),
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
    fn release_defaults_to_graceful_and_drain_max_is_bounded() {
        let cfg = parse("[presence]\ntick_secs = 5\n").unwrap();
        assert_eq!(cfg.release, ReleaseMode::Graceful);
        assert_eq!(cfg.drain_max_secs, DEFAULT_DRAIN_MAX_SECS);
        let cfg =
            parse("[presence]\nrelease = \"next-checkpoint\"\ndrain_max_secs = 60\n").unwrap();
        assert_eq!(cfg.release, ReleaseMode::NextCheckpoint);
        assert_eq!(cfg.drain_max_secs, 60);
        for bad in ["59", "86401", "0"] {
            let err = parse(&format!("[presence]\ndrain_max_secs = {bad}\n")).unwrap_err();
            assert!(
                err.contains("drain_max_secs") && err.contains("60 to 86400"),
                "{err}"
            );
            assert!(err.contains(DOCS), "{err}");
        }
    }

    /// The owner's machine (the GPU handoff contract of 2026-12-23).
    const OWNER: &str = r#"
[presence]
no_session = "away"
release = "next-checkpoint"
[presence.profiles.present]
classes = ["batch"]
gpu = false
[presence.profiles.game]
classes = ["batch"]
gpu = false
release = "now"
[[presence.triggers]]
source = "gamemode"
profile = "game"
linger_secs = 60
[presence.profiles.away]
"#;

    #[test]
    fn the_release_mode_is_the_request_then_the_trigger_then_the_profile_then_the_default() {
        let cfg = parse(OWNER).unwrap();
        assert_eq!(cfg.named["game"].release, Some(ReleaseMode::Now));
        assert_eq!(cfg.present.release, None);
        let present = &cfg.present;
        let game = &cfg.named["game"];
        assert_eq!(
            cfg.release_mode(None, None, present),
            (ReleaseMode::NextCheckpoint, ReleaseSource::Default)
        );
        assert_eq!(
            cfg.release_mode(None, Some(("gamemode", "game")), game),
            (ReleaseMode::Now, ReleaseSource::Profile)
        );
        assert_eq!(
            cfg.release_mode(
                Some(ReleaseMode::Graceful),
                Some(("gamemode", "game")),
                game
            ),
            (ReleaseMode::Graceful, ReleaseSource::Request)
        );
        let with_trigger = parse(&OWNER.replace(
            "linger_secs = 60",
            "linger_secs = 60\nrelease = \"graceful\"",
        ))
        .unwrap();
        assert_eq!(
            with_trigger.triggers[0].release,
            Some(ReleaseMode::Graceful)
        );
        assert_eq!(
            with_trigger.release_mode(None, Some(("gamemode", "game")), game),
            (ReleaseMode::Graceful, ReleaseSource::Trigger)
        );
        // Another trigger's name, or the same name selecting another
        // profile, is not this trigger.
        assert_eq!(
            with_trigger
                .release_mode(None, Some(("gamemode", "present")), present)
                .1,
            ReleaseSource::Default
        );
        assert!(cfg.profile_named("game").is_some());
        assert!(cfg.profile_named("away").is_some());
        assert!(cfg.profile_named("lunch").is_none());
    }

    #[test]
    fn bad_release_modes_are_refused() {
        for (text, want) in [
            ("[presence]\nrelease = \"soon\"\n", "is not a release mode"),
            ("[presence]\nrelease = \"Now\"\n", "is not a release mode"),
            (
                "[presence.profiles.present]\nclasses = [\"batch\"]\ngpu = 0\nrelease = \"later\"\n",
                "is not a release mode",
            ),
            (
                "[presence.profiles.present]\nclasses = [\"batch\"]\ncpu = \"40%\"\nrelease = \"now\"\n",
                "it takes none",
            ),
            (
                "[presence.profiles.away]\nrelease = \"now\"\n",
                "it takes none",
            ),
            (
                "[presence.profiles.game]\nclasses = [\"batch\"]\ngpu = false\n\
                 [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\nrelease = \"asap\"\n",
                "is not a release mode",
            ),
            (
                "[presence.profiles.game]\nclasses = [\"batch\"]\ncpu = \"10%\"\n\
                 [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\nrelease = \"now\"\n",
                "its profile `game` takes none",
            ),
        ] {
            let err = parse(text).expect_err(text);
            assert!(err.contains(want), "{text}: {err}");
            assert!(err.contains(DOCS), "{text}: {err}");
        }
        // A class's own GPU sub-cap takes the GPU too.
        let sub = parse(
            "[presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\nbatch = { gpu = 0 }\n\
             release = \"next-checkpoint\"\n",
        )
        .unwrap();
        assert_eq!(sub.present.release, Some(ReleaseMode::NextCheckpoint));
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
cpu = "10-40%"
ram = "24G"
io = 50
gpu = 1
gpu_hold = { metric = "gpu_used_mib", above = 2048 }

[presence.profiles.present.batch]
gpu = 0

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
        let caps = &cfg.present.slice_caps;
        assert_eq!(
            caps.cpu,
            Some(CpuShare::new(CpuCeiling::Percent(40.0)).with_floor_pct(Some(10.0)))
        );
        assert_eq!(caps.ram_bytes, Some(24 << 30));
        assert_eq!(caps.io_weight, Some(50));
        assert_eq!(cfg.present.caps.cpu_millis, None, "cpu is no admission cap");
        assert_eq!(cfg.present.caps.ram_bytes, None, "ram is no admission cap");
        assert_eq!(cfg.present.caps.gpu, Some(1));
        assert_eq!(cfg.present.class_caps[&QueueClass::Batch].gpu, Some(0));
        assert!(cfg.present.caps_class(QueueClass::Ci));
        assert!(!cfg.present.caps_class(QueueClass::Interactive));
        assert_eq!(cfg.away.caps, CapacityConfig::default());
        assert!(cfg.away.slice_caps.is_empty());
        assert_eq!(cfg.slice, None);
        assert_eq!(cfg.freeze.classes, [QueueClass::Batch]);
        assert_eq!(cfg.freeze.max_freeze_secs, 600);
        assert_eq!(cfg.profile(PresenceState::Unknown).0, "present");
        assert_eq!(cfg.profile(PresenceState::Away).0, "away");
    }

    #[test]
    fn remote_idle_secs_defaults_to_away_idle_secs() {
        assert_eq!(PresenceConfig::default().remote_idle_secs, 900);
        let cfg = parse("[presence]\naway_idle_secs = 600\n").unwrap();
        assert_eq!(cfg.remote_idle_secs, 600);
        let cfg = parse("[presence]\nremote_idle_secs = 120\n").unwrap();
        assert_eq!((cfg.remote_idle_secs, cfg.away_idle_secs), (120, 900));
        let err = parse("[presence]\nremote_idle_secs = 0\n").unwrap_err();
        assert!(err.contains("remote_idle_secs must be at least 1"), "{err}");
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
                 [presence.profiles.present.batch]\ngpu = 1\n",
                "batch sub-cap needs batch",
            ),
            (
                "[presence.profiles.away]\nclasses = [\"ci\"]\n\
                 gpu_hold = { metric = \"gpu_used_mib\", above = 1 }\n",
                "only while present",
            ),
            (
                "[presence.profiles.desk]\n",
                "no trigger selects the profile `desk`",
            ),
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

    fn profile(body: &str) -> Result<PresenceProfile, String> {
        parse(&format!(
            "[presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\n{body}\n"
        ))
        .map(|c| c.present)
    }

    #[test]
    fn participation_caps_parse() {
        for (cpu, want) in [
            ("4", CpuShare::new(CpuCeiling::Cores(4.0))),
            ("2.5", CpuShare::new(CpuCeiling::Cores(2.5))),
            ("\"40%\"", CpuShare::new(CpuCeiling::Percent(40.0))),
            (
                "\"10-40%\"",
                CpuShare::new(CpuCeiling::Percent(40.0)).with_floor_pct(Some(10.0)),
            ),
            (
                "\"10% - 40%\"",
                CpuShare::new(CpuCeiling::Percent(40.0)).with_floor_pct(Some(10.0)),
            ),
            ("\"100%\"", CpuShare::new(CpuCeiling::Percent(100.0))),
        ] {
            let p = profile(&format!("cpu = {cpu}")).expect(cpu);
            assert_eq!(p.slice_caps.cpu, Some(want), "{cpu}");
        }
        let p = profile("ram = \"6G\"\nio = 10\ngpu = false").unwrap();
        assert_eq!(p.slice_caps.ram_bytes, Some(6 << 30));
        assert_eq!(p.slice_caps.io_weight, Some(10));
        assert_eq!(p.caps.gpu, Some(0), "gpu = false caps GPU work at 0");
        let p = profile("gpu = true").unwrap();
        assert_eq!(p.caps.gpu, None, "gpu = true caps nothing");
        assert!(p.slice_caps.is_empty());
        let cfg = parse("[presence]\nslice = \"blut.slice\"\n").unwrap();
        assert_eq!(cfg.slice.as_deref(), Some("blut.slice"));
    }

    /// Owner decision of 2027-01-01 (docs/PARTICIPATION.md P16): a mode,
    /// time windows when the desktop comes first, and whether idleness
    /// takes over, all in `[presence]`.
    #[test]
    fn modes_windows_and_idle_takes_over_parse_and_nonsense_is_refused() {
        // The defaults keep the behaviour before modes.
        let cfg = parse("[presence]\ntick_secs = 10\n").unwrap();
        assert_eq!(cfg.mode, ParticipationMode::Auto);
        assert_eq!(cfg.responsive, Responsive::Limited);
        assert_eq!(cfg.responsive_profile, "present");
        assert_eq!(cfg.background_profile, BACKGROUND_PROFILE);
        assert!(cfg.idle_takes_over);
        assert!(cfg.windows.is_empty());
        let cfg = parse(
            r#"
[presence]
mode = "responsive"
responsive = "paused"
idle_takes_over = false

[[presence.windows]]
name = "work"
days = ["mon", "Tuesday", "wed", "thu", "fri"]
hours = "09:00-17:30"

[[presence.windows]]
days = ["fri"]
hours = "22:00-06:00"
responsive = "limited"

[presence.profiles.present]
classes = ["ci", "batch"]
cpu = "40%"
"#,
        )
        .unwrap();
        assert_eq!(cfg.mode, ParticipationMode::Responsive);
        assert_eq!(cfg.responsive, Responsive::Paused);
        assert!(!cfg.idle_takes_over);
        let [work, night] = &cfg.windows[..] else {
            panic!("{:?}", cfg.windows)
        };
        assert_eq!(work.name, "work");
        assert_eq!(work.describe(), "mon,tue,wed,thu,fri 09:00-17:30");
        assert_eq!(work.responsive, None);
        // Days count from Monday (0); minutes from local midnight.
        assert!(work.covers(0, 9 * 60));
        assert!(work.covers(4, 17 * 60 + 29));
        assert!(!work.covers(4, 17 * 60 + 30), "the end is not covered");
        assert!(!work.covers(5, 12 * 60), "saturday");
        assert_eq!(night.name, "window 2", "counted from 1");
        assert_eq!(night.responsive, Some(Responsive::Limited));
        // Past midnight it covers the start of the next day.
        assert!(night.covers(4, 23 * 60));
        assert!(night.covers(5, 5 * 60 + 59));
        assert!(!night.covers(5, 6 * 60));
        assert!(!night.covers(3, 23 * 60), "thursday");
        assert!(!night.covers(4, 3 * 60), "friday early is thursday's night");
        // Every day and all day when left out.
        let cfg = parse("[[presence.windows]]\n").unwrap();
        assert!((0..7).all(|d| cfg.windows[0].covers(d, 0) && cfg.windows[0].covers(d, 1439)));
        assert_eq!(cfg.windows[0].describe(), "every day 00:00-24:00");
        for (text, want) in [
            (
                "[presence]\nmode = \"turbo\"\n",
                "mode = \"turbo\": write auto",
            ),
            (
                "[presence]\nresponsive = \"off\"\n",
                "responsive = \"off\": write limited",
            ),
            (
                "[[presence.windows]]\nhours = \"9-17\"\n",
                "hours = \"9-17\": write local times HH:MM-HH:MM",
            ),
            (
                "[[presence.windows]]\nhours = \"25:00-01:00\"\n",
                "write local times",
            ),
            (
                "[[presence.windows]]\nhours = \"24:00-06:00\"\n",
                "write local times",
            ),
            (
                "[[presence.windows]]\nhours = \"08:00-08:00\"\n",
                "write local times",
            ),
            (
                "[[presence.windows]]\ndays = [\"funday\"]\n",
                "\"funday\" is not a day",
            ),
            ("[[presence.windows]]\ndays = []\n", "name at least one day"),
            (
                "[[presence.windows]]\nfrom = \"09:00\"\n",
                "unknown field `from`",
            ),
            (
                "[presence]\nresponsive_profile = \"away\"\n",
                "responsive_profile = \"away\": name present or a profile",
            ),
            (
                "[presence]\nresponsive_profile = \"quiet\"\n",
                "responsive_profile = \"quiet\"",
            ),
            (
                "[presence]\nbackground_profile = \"night\"\n",
                "background_profile = \"night\" names no profile",
            ),
        ] {
            let err = parse(text).expect_err(text);
            assert!(err.contains(want), "{text}: {err}");
            assert!(err.contains(DOCS), "{text}: {err}");
        }
        // A profile the mode runs needs no trigger to select it.
        let cfg = parse(
            "[presence]\nresponsive_profile = \"quiet\"\n\
             [presence.profiles.quiet]\nclasses = [\"ci\", \"batch\"]\ncpu = \"10%\"\n",
        )
        .unwrap();
        assert_eq!(cfg.responsive_profile, "quiet");
        assert!(cfg.named["quiet"].slice_caps.cpu.is_some());
    }

    /// `background` runs BLUT's own profile unless the owner writes one:
    /// the present profile's classes at what memory is free less its
    /// reserve, with its GPU caps, and nothing on the slice.
    #[test]
    fn the_background_profile_is_present_classes_at_free_memory_uncapped() {
        const G: u64 = 1 << 30;
        let cfg = parse(
            "[presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"40%\"\n\
             ram_reserve = \"12G\"\ngpu = false\n",
        )
        .unwrap();
        let (name, bg) = cfg.profile_for(PresenceState::Present, Some(BACKGROUND_PROFILE));
        assert_eq!(name, BACKGROUND_PROFILE);
        assert_eq!(bg.classes, [QueueClass::Ci, QueueClass::Batch]);
        assert_eq!(bg.free_ram_reserve, Some(12 * G));
        assert!(bg.slice_caps.is_empty(), "{:?}", bg.slice_caps);
        assert_eq!(
            bg.caps.gpu,
            Some(0),
            "present's GPU cap: a switch takes none"
        );
        assert_eq!(
            bg.gpu_limit(QueueClass::Batch),
            cfg.present.gpu_limit(QueueClass::Batch)
        );
        assert!(!bg.freeze_batch);
        // The owner's own is kept.
        let cfg = parse(
            "[presence]\nbackground_profile = \"night\"\n\
             [presence.profiles.present]\nclasses = [\"batch\"]\n\
             [presence.profiles.night]\nclasses = [\"batch\"]\nio = 50\n",
        )
        .unwrap();
        assert_eq!(cfg.background_profile, "night");
        assert_eq!(cfg.named["night"].slice_caps.io_weight, Some(50));
        // Nothing capped while present: background caps nothing either.
        let cfg = parse("[presence]\ntick_secs = 10\n").unwrap();
        let (_, bg) = cfg.profile_for(PresenceState::Present, Some(BACKGROUND_PROFILE));
        assert!(bg.classes.is_empty());
        assert_eq!(bg.free_ram_reserve, None);
    }

    /// Owner decision of 2027-01-01 (docs/PARTICIPATION.md P15): while the
    /// owner is there, BLUT uses what is free less a reserve for the
    /// desktop, not a fixed share. It is the default of every profile but
    /// `away` that names classes; a fixed `ram` stays the owner's choice.
    #[test]
    fn present_budgets_free_memory_unless_a_fixed_ram_is_set() {
        const G: u64 = 1 << 30;
        // The default: classes and no ram.
        let p = profile("cpu = \"40%\"").unwrap();
        assert_eq!(p.free_ram_reserve, Some(DEFAULT_DESKTOP_RESERVE));
        assert_eq!(DEFAULT_DESKTOP_RESERVE, 8 * G);
        assert_eq!(p.slice_caps.ram_bytes, None, "free memory is no slice cap");
        // Written out, with its own reserve (0 is the OS reserve alone).
        let p = profile("ram = \"free\"\nram_reserve = \"12G\"").unwrap();
        assert_eq!(p.free_ram_reserve, Some(12 * G));
        assert_eq!(p.slice_caps.ram_bytes, None);
        assert_eq!(
            profile("ram_reserve = 0").unwrap().free_ram_reserve,
            Some(0)
        );
        // A fixed ram is honoured as before: the slice's cap, no budget.
        let p = profile("ram = \"6G\"").unwrap();
        assert_eq!(p.slice_caps.ram_bytes, Some(6 * G));
        assert_eq!(p.free_ram_reserve, None);
        // Nothing named, nothing budgeted.
        let cfg = parse("[presence]\ntick_secs = 10\n").unwrap();
        assert_eq!(cfg.present.free_ram_reserve, None);
        // Away reserves nothing for a desktop that is not there.
        let cfg = parse("[presence.profiles.away]\nclasses = [\"ci\"]\ncpu = \"50%\"\n").unwrap();
        assert_eq!(cfg.away.free_ram_reserve, None);
        // A named profile budgets like present.
        let cfg = parse(
            "[presence.profiles.game]\nclasses = [\"batch\"]\ngpu = false\n\n\
             [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n",
        )
        .unwrap();
        assert_eq!(
            cfg.named["game"].free_ram_reserve,
            Some(DEFAULT_DESKTOP_RESERVE)
        );
        for (text, want) in [
            (
                "[presence.profiles.present]\nclasses = [\"ci\"]\nram = \"6G\"\nram_reserve = \"4G\"\n",
                "ram_reserve goes with ram = \"free\"",
            ),
            (
                "[presence.profiles.away]\nclasses = [\"ci\"]\nram = \"free\"\n",
                "away reserves nothing",
            ),
            (
                "[presence.profiles.away]\nclasses = [\"ci\"]\nram_reserve = \"4G\"\n",
                "away reserves nothing",
            ),
            (
                "[presence.profiles.present]\nram = \"free\"\n",
                "caps without classes cap nothing",
            ),
            (
                "[presence.profiles.present]\nram_reserve = \"4G\"\n",
                "ram_reserve without classes",
            ),
            (
                "[presence.profiles.present]\nclasses = [\"ci\"]\nram_reserve = \"lots\"\n",
                "ram_reserve = \"lots\": write a size",
            ),
        ] {
            let err = parse(text).expect_err(text);
            assert!(err.contains(want), "{text}: {err}");
        }
    }

    #[test]
    fn the_cpu_share_gives_quota_and_floor_weight() {
        let range = CpuShare::new(CpuCeiling::Percent(40.0)).with_floor_pct(Some(10.0));
        assert_eq!(range.quota_pct(32), 1280);
        assert_eq!(range.quota_pct(1), 40);
        assert_eq!(range.floor_weight(), Some(26));
        assert_eq!(CpuShare::new(CpuCeiling::Cores(3.0)).quota_pct(64), 300);
        assert_eq!(CpuShare::new(CpuCeiling::Percent(0.01)).quota_pct(1), 1);
        assert_eq!(
            CpuShare::new(CpuCeiling::Percent(40.0)).floor_weight(),
            None
        );
        let full = CpuShare::new(CpuCeiling::Percent(100.0)).with_floor_pct(Some(100.0));
        assert_eq!(full.floor_weight(), Some(10_000));
        let half = CpuShare::new(CpuCeiling::Percent(100.0)).with_floor_pct(Some(50.0));
        assert_eq!(half.floor_weight(), Some(SIBLING_CPU_WEIGHT));
    }

    #[test]
    fn bad_participation_syntax_is_refused() {
        for (body, want) in [
            ("cpu = 0", "above 0"),
            ("cpu = -2", "above 0"),
            ("cpu = \"40\"", "must be a percent"),
            ("cpu = \"0%\"", "ceiling must be above 0%"),
            ("cpu = \"140%\"", "at most 100%"),
            ("cpu = \"50-40%\"", "floor must be from 0% to the ceiling"),
            ("cpu = \"a-40%\"", "is not a number"),
            ("cpu = \"lots%\"", "is not a number"),
            ("cpu = true", "not a number or a string"),
            ("ram = \"6X\"", "write a size"),
            ("ram = 0", "write a size"),
            ("ram = -1", "write a size"),
            ("io = 0", "from 1 to 10000"),
            ("io = 10001", "from 1 to 10000"),
            ("io = \"high\"", "from 1 to 10000"),
            ("gpu = \"yes\"", "true, false or a device count"),
            ("gpu = -1", "true, false or a device count"),
        ] {
            let err = profile(body).expect_err(body);
            assert!(err.contains(want), "{body}: {err}");
            assert!(err.contains(DOCS), "{body}: {err}");
        }
        for sub in ["cpu = 2", "ram = \"1G\""] {
            let text = format!(
                "[presence.profiles.present]\nclasses = [\"batch\"]\n\
                 [presence.profiles.present.batch]\n{sub}\n"
            );
            let err = parse(&text).expect_err(&text);
            assert!(err.contains("sub-cap takes only gpu"), "{text}: {err}");
        }
        let err = parse("[presence]\nslice = \"blut\"\n").unwrap_err();
        assert!(err.contains("not a slice unit name"), "{err}");
        let err = parse("[presence.profiles.away]\ncpu = \"40%\"\n").unwrap_err();
        assert!(err.contains("cap nothing"), "{err}");
    }

    #[test]
    fn cpu_lists_read_as_the_kernel_and_systemd_write_them() {
        let set = |cpus: &[u32]| {
            cpus.iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
        };
        for (text, want) in [
            ("16-31", (16..=31).collect::<Vec<_>>()),
            ("16-31\n", (16..=31).collect()),
            ("0,2-3", vec![0, 2, 3]),
            ("16-23 28", vec![16, 17, 18, 19, 20, 21, 22, 23, 28]),
            ("3,1,2", vec![1, 2, 3]),
            ("", vec![]),
        ] {
            assert_eq!(parse_cpu_list(text).unwrap(), set(&want), "{text:?}");
        }
        for bad in ["a", "3-1", "1-", "8192", "0-99999999"] {
            assert!(parse_cpu_list(bad).is_err(), "{bad:?}");
        }
        assert_eq!(
            format_cpu_list(&set(&[16, 17, 18, 20, 28, 29])),
            "16-18,20,28-29"
        );
        assert_eq!(format_cpu_list(&set(&[5])), "5");
        assert_eq!(format_cpu_list(&set(&[])), "");
    }

    /// PT-PIN: `cpuset` is `"auto"` by default in every profile but `away`
    /// that caps BLUT's slice; `"off"` and a profile without slice caps pin
    /// nothing; a list is kept canonical.
    #[test]
    fn cpuset_defaults_to_auto_while_the_owner_is_there() {
        assert_eq!(
            profile("cpu = \"40%\"").unwrap().slice_caps.cpuset,
            Some(CpuSet::Auto)
        );
        assert_eq!(
            profile("ram = \"6G\"").unwrap().slice_caps.cpuset,
            Some(CpuSet::Auto)
        );
        assert_eq!(
            profile("cpu = 4\ncpuset = \"off\"")
                .unwrap()
                .slice_caps
                .cpuset,
            None
        );
        let gpu_only = profile("gpu = false").unwrap();
        assert_eq!(gpu_only.slice_caps.cpuset, None, "no slice caps, no pin");
        assert!(gpu_only.slice_caps.is_empty());
        let pinned = profile("cpuset = \"31,16-30\"").unwrap();
        assert_eq!(pinned.slice_caps.cpuset, Some(CpuSet::List("16-31".into())));
        assert!(!pinned.slice_caps.is_empty(), "a pin alone is a slice cap");
        let cfg = parse(
            "[presence.profiles.present]\nclasses = [\"ci\"]\ncpu = 2\n\
             [presence.profiles.away]\nclasses = [\"ci\"]\ncpu = \"90%\"\n",
        )
        .unwrap();
        assert_eq!(cfg.present.slice_caps.cpuset, Some(CpuSet::Auto));
        assert_eq!(cfg.away.slice_caps.cpuset, None, "away uses every CPU");
        let cfg = parse(&format!("[presence]\ntick_secs = 10\n{GAME}")).unwrap();
        assert_eq!(
            cfg.named["game"].slice_caps.cpuset,
            Some(CpuSet::Auto),
            "a trigger's profile: the owner is there"
        );
        for (body, want) in [
            ("cpuset = 16", "not a string"),
            ("cpuset = \"e-cores\"", "is not a CPU number"),
            ("cpuset = \"31-16\"", "runs backwards"),
            ("cpuset = \"9000\"", "above 8191"),
            ("cpuset = \",\"", "no CPU"),
        ] {
            let err = profile(body).expect_err(body);
            assert!(err.contains(want), "{body}: {err}");
            assert!(err.contains("\"auto\""), "{body}: {err}");
            assert!(err.contains(DOCS), "{body}: {err}");
        }
        let err = parse("[presence.profiles.present]\ncpuset = \"auto\"\n").unwrap_err();
        assert!(err.contains("cap nothing"), "{err}");
    }

    const GAME: &str = r#"
[presence.freeze]
classes = ["batch"]

[presence.profiles.game]
classes = ["ci", "batch"]
cpu = "10%"
ram = "4G"
gpu = false
freeze_batch = true

[[presence.triggers]]
source = "gamemode"
profile = "game"
linger_secs = 30

[[presence.triggers]]
name = "steam games"
source = "process"
names = ["Game.exe", "factorio"]
profile = "game"

[[presence.triggers]]
source = "fullscreen"
profile = "present"

[[presence.triggers]]
source = "gpu_foreign"
ignore = ["kwin_wayland"]
profile = "game"
"#;

    #[test]
    fn triggers_select_named_profiles() {
        let cfg = parse(&format!("[presence]\ntick_secs = 10\n{GAME}")).unwrap();
        assert_eq!(cfg.triggers.len(), 4);
        let t = &cfg.triggers;
        assert_eq!((t[0].name.as_str(), t[0].linger_secs), ("gamemode", 30));
        assert_eq!(t[0].source.metric(), Metric::GamemodeClients);
        assert_eq!(t[1].name, "steam games");
        assert_eq!(
            t[1].source.metric().key(),
            "process_count:Game.exe,factorio"
        );
        assert_eq!(t[2].source, TriggerSource::Fullscreen);
        assert_eq!(t[3].source.above(), DEFAULT_GPU_FOREIGN_MIB);
        assert_eq!(t[3].source.metric().key(), "gpu_foreign_mib:kwin_wayland");
        let game = &cfg.named["game"];
        assert!(game.freeze_batch);
        assert_eq!(game.caps.gpu, Some(0));
        assert_eq!(game.slice_caps.ram_bytes, Some(4 << 30));
        assert_eq!(cfg.profile_for(PresenceState::Away, Some("game")).0, "game");
        assert_eq!(cfg.profile_for(PresenceState::Away, None).0, "away");
        assert_eq!(
            cfg.profile_for(PresenceState::Away, Some("present")).0,
            "present"
        );
        assert_eq!(
            cfg.profile_for(PresenceState::Present, Some("removed")).0,
            "present",
            "a profile the config no longer has falls back to the state's"
        );
        // With BLUT's own `background` (P16).
        let names: Vec<&str> = cfg.profiles().map(|(n, _)| n).collect();
        assert_eq!(names, ["present", "away", "background", "game"]);
    }

    #[test]
    fn bad_triggers_are_refused() {
        let base = "[presence.profiles.game]\nclasses = [\"batch\"]\ngpu = false\n";
        for (body, want) in [
            (
                "source = \"gamemode\"\nprofile = \"game\"\nwhen = 1",
                "unknown field `when`",
            ),
            ("source = \"steam\"\nprofile = \"game\"", "is not a trigger"),
            ("source = \"gamemode\"", "missing field `profile`"),
            (
                "source = \"gamemode\"\nprofile = \"nope\"",
                "names no profile",
            ),
            (
                "source = \"gamemode\"\nprofile = \"game\"\nnames = [\"x\"]",
                "takes no `names`",
            ),
            (
                "source = \"fullscreen\"\nprofile = \"game\"\nabove_mib = 1",
                "takes no `above_mib`",
            ),
            (
                "source = \"process\"\nprofile = \"game\"\nignore = [\"x\"]",
                "takes no `ignore`",
            ),
            ("source = \"process\"\nprofile = \"game\"", "needs names"),
            (
                "source = \"process\"\nprofile = \"game\"\nnames = [\"/usr/bin/x\"]",
                "is not a process name",
            ),
            (
                "source = \"gpu_foreign\"\nprofile = \"game\"\nabove_mib = -1",
                "0 or more",
            ),
            (
                "source = \"gamemode\"\nprofile = \"game\"\nlinger_secs = 99999",
                "at most 3600",
            ),
        ] {
            let text = format!("{base}[[presence.triggers]]\n{body}\n");
            let err = parse(&text).expect_err(&text);
            assert!(err.contains(want), "{text}: {err}");
        }
        for (text, want) in [
            (
                "[presence.profiles.Game]\nclasses = [\"batch\"]\n\
                 [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"Game\"\n",
                "lowercase letters",
            ),
            // The run history files runs under no known profile as
            // `unknown` (PT-EST), so no profile may take that name.
            (
                "[presence.profiles.unknown]\nclasses = [\"batch\"]\n\
                 [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"unknown\"\n",
                "`unknown` is reserved",
            ),
            (
                "[presence.profiles.present]\nclasses = [\"batch\"]\nfreeze_batch = true\n",
                "only to a profile a trigger selects",
            ),
            (
                "[presence.profiles.game]\nclasses = [\"ci\"]\nfreeze_batch = true\n\
                 [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n",
                "needs batch in classes",
            ),
            (
                "[presence.profiles.game]\nclasses = [\"batch\"]\nfreeze_batch = true\n\
                 [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n",
                "needs freezing on",
            ),
            (
                "[presence.profiles.game]\nclasses = [\"batch\"]\n\
                 gpu_hold = { metric = \"gpu_used_mib\", above = 1 }\n\
                 [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n",
                "only while present",
            ),
        ] {
            let err = parse(text).expect_err(text);
            assert!(err.contains(want), "{text}: {err}");
            assert!(err.contains(DOCS), "{text}: {err}");
        }
    }
}
