// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The scheduling keys of `[queue]` in `broker.toml` (0.4 scheduling track,
//! docs/HOST_SCHEDULING.md): the ordering policy, backfill, which resources
//! admission gates on, ageing bounds, class weights, fair share, default needs per class and supersede. They
//! are parsed and checked here; [`super::pools::QueueConfig`] holds them and
//! `broker::queue_policy::Policy::from_config` reads them.
//!
//! ```toml
//! [queue]
//! policy = "fifo"            # wspt, critical_path, pack, hybrid
//! backfill = "conservative"  # true, false, "off", "easy"
//! unknown_estimate = "30m"
//! reserve_depth = 1
//!
//! [queue.admission]
//! cpu = false                # gate on declared cpu= (default off)
//! ram = true                 # gate on each node's memory footprint (default on)
//! reserve = "2G"             # of the probed RAM, the OS's (default 2G)
//! default_ram = "2G"         # footprint of a node with none known (default 2G)
//!
//! [queue.max_wait]
//! batch = "12h"
//!
//! [queue.weights]
//! interactive = 4
//! ci = 2
//! batch = 1
//!
//! [queue.fair_share]
//! enabled = true
//! half_life = "6h"
//! weights = { "github.com/o/r" = 2 }
//!
//! [queue.default_needs]
//! ci = "cpu=2,ram=4G"
//!
//! [queue.supersede]
//! mode = "enforce"
//! classes = ["ci"]
//! protect = ["refs/heads/main"]
//! ```
//!
//! Every table refuses unknown keys. No key holds a float; maps are ordered.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use blut_types::admission::{QueueClass, ResourceNeeds};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub use blut_types::sched::{BackfillMode, QueuePolicyName};

/// A duration as `broker.toml` writes it: `30m`, `6h`, `1h 30m`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ConfigDuration(pub Duration);

impl ConfigDuration {
    /// `secs` seconds.
    pub fn from_secs(secs: u64) -> Self {
        Self(Duration::from_secs(secs))
    }

    /// The duration.
    pub fn get(self) -> Duration {
        self.0
    }

    /// The duration in whole milliseconds, saturating.
    pub fn as_millis_u64(self) -> u64 {
        u64::try_from(self.0.as_millis()).unwrap_or(u64::MAX)
    }
}

impl fmt::Display for ConfigDuration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.subsec_nanos() == 0 {
            f.write_str(&crate::human_duration::format_secs(self.0.as_secs()))
        } else {
            write!(f, "{}ms", self.0.as_millis())
        }
    }
}

impl Serialize for ConfigDuration {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ConfigDuration {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let text = String::deserialize(d)?;
        crate::human_duration::parse(&text)
            .map(ConfigDuration)
            .map_err(|e| serde::de::Error::custom(format!("`{text}`: {e}")))
    }
}

/// `[queue.max_wait]`: after how long a waiting ticket of each class starves
/// and goes to the front. Unset never starves.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MaxWaitConfig {
    /// Interactive tickets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interactive: Option<ConfigDuration>,
    /// CI tickets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ci: Option<ConfigDuration>,
    /// Batch tickets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch: Option<ConfigDuration>,
}

impl MaxWaitConfig {
    /// The bound of `class`.
    pub fn for_class(&self, class: QueueClass) -> Option<Duration> {
        match class {
            QueueClass::Interactive => self.interactive,
            QueueClass::Ci => self.ci,
            QueueClass::Batch => self.batch,
            _ => None,
        }
        .map(ConfigDuration::get)
    }

    /// Set the bound of `class`.
    pub fn with_class(mut self, class: QueueClass, wait: Duration) -> Self {
        let slot = Some(ConfigDuration(wait));
        match class {
            QueueClass::Interactive => self.interactive = slot,
            QueueClass::Ci => self.ci = slot,
            QueueClass::Batch => self.batch = slot,
            _ => {}
        }
        self
    }
}

/// `[queue.weights]`: the weight of each class (default 4, 2 and 1).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassWeights {
    /// Interactive.
    pub interactive: u32,
    /// CI.
    pub ci: u32,
    /// Batch.
    pub batch: u32,
}

impl Default for ClassWeights {
    fn default() -> Self {
        Self {
            interactive: 4,
            ci: 2,
            batch: 1,
        }
    }
}

impl ClassWeights {
    /// The weight of `class`; a class this build does not know weighs 1.
    pub fn for_class(&self, class: QueueClass) -> u32 {
        match class {
            QueueClass::Interactive => self.interactive,
            QueueClass::Ci => self.ci,
            QueueClass::Batch => self.batch,
            _ => 1,
        }
    }
}

/// `[queue.hybrid]`: the weight of each term of the `hybrid` policy.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct HybridWeights {
    /// Shortest estimated time.
    pub time: u32,
    /// Longest remaining dependency chain.
    pub dependency: u32,
    /// Best fit of the free capacity.
    pub pack: u32,
    /// Time waited.
    pub age: u32,
    /// Fair share.
    pub fair: u32,
}

impl Default for HybridWeights {
    fn default() -> Self {
        Self {
            time: 1,
            dependency: 1,
            pack: 1,
            age: 1,
            fair: 1,
        }
    }
}

impl HybridWeights {
    /// The weights in the order time, dependency, pack, age, fair.
    pub fn as_array(&self) -> [u32; 5] {
        [self.time, self.dependency, self.pack, self.age, self.fair]
    }
}

/// `[queue.admission]`: which resources the host ledger gates on, and how
/// it counts memory (docs/PARTICIPATION.md P14).
///
/// A resource that is on holds a node until its need fits what the live
/// leases leave of the host's capacity (`[queue.capacity]`, else the probe).
/// A resource that is off is never a reason to wait: the need is still
/// recorded on the ticket and the lease (history, estimates, `queue
/// status`), but it counts against no capacity, and the kernel shares the
/// resource through the per-class cgroup settings (`[queue.class.<class>]`:
/// `cpu_weight`, `io_weight`, `mem_high`, `mem_max`).
///
/// CPU is off by default (owner decision 2026-12-19: BLUT does not replace
/// the OS scheduler). RAM is on by default (owner decision 2026-12-26:
/// nothing may run the box out of memory): a node is billed its footprint
/// (its declared `ram=`, raised to its step's measured peak; else that peak;
/// else `default_ram`), and starts when BLUT's committed memory, what is in
/// use outside BLUT and its footprint fit the probed RAM less `reserve`.
/// GPU devices and pool slots have no switch: a GPU lease is an exclusive
/// device assignment and a pool slot is a slot someone asked for, so both
/// stay gated. `[queue.class.<class>.admission]` overrides `cpu` or `ram`
/// for one class; `reserve` and `default_ram` are the host's.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdmissionConfig {
    /// Gate on declared `cpu=` against the host's cores. Default off.
    pub cpu: bool,
    /// Gate on each node's memory footprint. Default on.
    pub ram: bool,
    /// RAM (bytes) of the probed total that BLUT never commits: the
    /// operating system's. Default [`DEFAULT_RAM_RESERVE`]. Not taken from a
    /// `[queue.capacity] ram`, which is what BLUT may commit.
    #[serde(with = "size_bytes")]
    pub reserve: u64,
    /// The footprint (bytes) of a node with none declared or measured.
    /// Default [`DEFAULT_UNKNOWN_RAM`].
    #[serde(with = "size_bytes")]
    pub default_ram: u64,
}

/// `[queue.admission] reserve` by default: 2 GiB of the probed RAM is the
/// operating system's.
pub const DEFAULT_RAM_RESERVE: u64 = 2 << 30;

/// `[queue.admission] default_ram` by default: a node with no declared or
/// measured footprint is billed 2 GiB, the floor the launch gate bills an
/// undeclared plan (docs/PARTICIPATION.md P14).
pub const DEFAULT_UNKNOWN_RAM: u64 = 2 << 30;

impl Default for AdmissionConfig {
    fn default() -> Self {
        Self {
            cpu: false,
            ram: true,
            reserve: DEFAULT_RAM_RESERVE,
            default_ram: DEFAULT_UNKNOWN_RAM,
        }
    }
}

impl AdmissionConfig {
    /// The defaults: ram gated, cpu not, the default reserve and unknown
    /// footprint.
    pub fn new() -> Self {
        Self::default()
    }

    /// Both cpu and ram gated: the 0.3 behaviour.
    pub fn gate_all() -> Self {
        Self {
            cpu: true,
            ram: true,
            ..Self::default()
        }
    }

    /// Neither cpu nor ram gated: the 0.4.0-alpha.1 default.
    pub fn gate_none() -> Self {
        Self {
            cpu: false,
            ram: false,
            ..Self::default()
        }
    }

    /// Set whether cpu is gated.
    pub fn with_cpu(mut self, on: bool) -> Self {
        self.cpu = on;
        self
    }

    /// Set whether ram is gated.
    pub fn with_ram(mut self, on: bool) -> Self {
        self.ram = on;
        self
    }

    /// Set the OS reserve (bytes).
    pub fn with_reserve(mut self, bytes: u64) -> Self {
        self.reserve = bytes;
        self
    }

    /// Set the footprint of a node with none known (bytes).
    pub fn with_default_ram(mut self, bytes: u64) -> Self {
        self.default_ram = bytes;
        self
    }
}

/// A byte size as `broker.toml` writes it (`"2G"`, `"512M"`, a bare number
/// of bytes), through the needs parser, so it takes exactly what `ram=`
/// takes.
pub(crate) mod size_bytes {
    use blut_types::admission::ResourceNeeds;
    use serde::{Deserialize, Deserializer, Serializer};

    pub(crate) fn serialize<S: Serializer>(bytes: &u64, s: S) -> Result<S::Ok, S::Error> {
        const UNITS: [(u64, &str); 4] = [
            (1 << 40, "T"),
            (1 << 30, "G"),
            (1 << 20, "M"),
            (1 << 10, "K"),
        ];
        let text = UNITS
            .iter()
            .find(|(unit, _)| *bytes != 0 && bytes.is_multiple_of(*unit))
            .map_or_else(
                || bytes.to_string(),
                |(unit, suffix)| format!("{}{suffix}", bytes / unit),
            );
        s.serialize_str(&text)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
        let value = toml::Value::deserialize(d)?;
        let text = match &value {
            toml::Value::Integer(n) if *n >= 0 => n.to_string(),
            toml::Value::String(s) => s.trim().to_string(),
            other => {
                return Err(serde::de::Error::custom(format!(
                    "expected a size such as \"2G\" or a number of bytes, got {other}"
                )));
            }
        };
        if text == "0" {
            return Ok(0);
        }
        format!("ram={text}")
            .parse::<ResourceNeeds>()
            .map(|needs| needs.ram_bytes)
            .map_err(|e| serde::de::Error::custom(format!("size {text:?}: {e}")))
    }
}

/// `[queue.class.<class>.admission]`: one class's override of
/// `[queue.admission]`. A key left out takes the `[queue.admission]` value.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AdmissionOverride {
    /// Gate this class on cpu, whatever `[queue.admission] cpu` says.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<bool>,
    /// Gate this class on ram, whatever `[queue.admission] ram` says.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram: Option<bool>,
}

impl AdmissionOverride {
    /// No override.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the cpu switch.
    pub fn with_cpu(mut self, on: bool) -> Self {
        self.cpu = Some(on);
        self
    }

    /// Override the ram switch.
    pub fn with_ram(mut self, on: bool) -> Self {
        self.ram = Some(on);
        self
    }

    /// Whether it overrides nothing.
    pub fn is_empty(&self) -> bool {
        self.cpu.is_none() && self.ram.is_none()
    }

    /// `base` with this override applied.
    pub fn over(self, base: AdmissionConfig) -> AdmissionConfig {
        AdmissionConfig {
            cpu: self.cpu.unwrap_or(base.cpu),
            ram: self.ram.unwrap_or(base.ram),
            ..base
        }
    }
}

/// `[queue.fair_share]`: share the host between projects by recent use.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FairShareConfig {
    /// Off by default.
    pub enabled: bool,
    /// Past use counts half after this long (default 6 h).
    pub half_life: ConfigDuration,
    /// The weight of a project `weights` does not name (default 1).
    pub default_weight: u32,
    /// Weight per project. It travels in `FairUsage`, never in the policy.
    pub weights: BTreeMap<String, u32>,
    /// The most of a class one project may hold, in permille, when set.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_permille"
    )]
    pub cap_permille: Option<u16>,
}

impl Default for FairShareConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            half_life: ConfigDuration::from_secs(6 * 3600),
            default_weight: 1,
            weights: BTreeMap::new(),
            cap_permille: None,
        }
    }
}

fn de_permille<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u16>, D::Error> {
    let raw = i64::deserialize(d)?;
    u16::try_from(raw)
        .ok()
        .filter(|p| (1..=1000).contains(p))
        .map(Some)
        .ok_or_else(|| serde::de::Error::custom(format!("cap_permille {raw} is outside 1..=1000")))
}

/// `[queue.default_needs]`: the needs a node of each class gets when neither
/// the launch nor the node declares any. A spec that asks for a GPU is
/// refused: every node without needs would otherwise take a GPU lease.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DefaultNeedsConfig {
    /// Interactive nodes.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "ser_needs",
        deserialize_with = "de_needs"
    )]
    pub interactive: Option<ResourceNeeds>,
    /// CI nodes.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "ser_needs",
        deserialize_with = "de_needs"
    )]
    pub ci: Option<ResourceNeeds>,
    /// Batch nodes.
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "ser_needs",
        deserialize_with = "de_needs"
    )]
    pub batch: Option<ResourceNeeds>,
}

impl DefaultNeedsConfig {
    /// The default needs of `class`.
    pub fn for_class(&self, class: QueueClass) -> Option<&ResourceNeeds> {
        match class {
            QueueClass::Interactive => self.interactive.as_ref(),
            QueueClass::Ci => self.ci.as_ref(),
            QueueClass::Batch => self.batch.as_ref(),
            _ => None,
        }
    }
}

/// The refusal of a `[queue.default_needs]` spec that asks for a GPU.
pub(crate) const DEFAULT_NEEDS_GPU: &str = "[queue.default_needs] must not inject gpu";

fn ser_needs<S: Serializer>(needs: &Option<ResourceNeeds>, s: S) -> Result<S::Ok, S::Error> {
    match needs {
        Some(needs) => s.serialize_str(&needs.to_string()),
        None => s.serialize_none(),
    }
}

fn de_needs<'de, D: Deserializer<'de>>(d: D) -> Result<Option<ResourceNeeds>, D::Error> {
    let text = String::deserialize(d)?;
    let needs = text
        .parse::<ResourceNeeds>()
        .map_err(|e| serde::de::Error::custom(format!("`{text}`: {e}")))?;
    if needs.gpu.count > 0 || needs.gpu.min_vram_mib > 0 {
        return Err(serde::de::Error::custom(format!(
            "`{text}`: {DEFAULT_NEEDS_GPU}"
        )));
    }
    Ok(Some(needs))
}

/// `[queue.supersede] mode`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SupersedeMode {
    /// Supersede tags are recorded and nothing else.
    #[default]
    Off,
    /// Superseded work is reported, not stopped.
    Report,
    /// Superseded work is withdrawn or cancelled.
    Enforce,
}

/// `[queue.supersede]`: a later generation of a supersede key replaces the
/// earlier ones.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SupersedeConfig {
    /// Off by default.
    pub mode: SupersedeMode,
    /// The classes it applies to (default `["ci"]`).
    pub classes: Vec<QueueClass>,
    /// Cancel a running victim too, not only a waiting one (default on).
    pub cancel_running: bool,
    /// Globs on the ref name that are never superseded. The engine ships no
    /// branch names, so the default is empty; `mode = "enforce"` needs the
    /// key written out.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub protect: Option<Vec<String>>,
}

impl Default for SupersedeConfig {
    fn default() -> Self {
        Self {
            mode: SupersedeMode::Off,
            classes: vec![QueueClass::Ci],
            cancel_running: true,
            protect: None,
        }
    }
}

impl SupersedeConfig {
    /// The protect globs; none when unset.
    pub fn protect(&self) -> &[String] {
        self.protect.as_deref().unwrap_or_default()
    }
}

/// The refusal of `mode = "enforce"` without `protect`.
pub(crate) const ENFORCE_NEEDS_PROTECT: &str =
    "[queue.supersede] mode = \"enforce\" needs an explicit `protect` key (it may be empty)";

impl<'de> Deserialize<'de> for SupersedeConfig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(default, deny_unknown_fields)]
        struct Raw {
            mode: SupersedeMode,
            classes: Vec<QueueClass>,
            cancel_running: bool,
            protect: Option<Vec<String>>,
        }
        impl Default for Raw {
            fn default() -> Self {
                let d = SupersedeConfig::default();
                Self {
                    mode: d.mode,
                    classes: d.classes,
                    cancel_running: d.cancel_running,
                    protect: d.protect,
                }
            }
        }
        let raw = Raw::deserialize(d)?;
        if raw.mode == SupersedeMode::Enforce && raw.protect.is_none() {
            return Err(serde::de::Error::custom(ENFORCE_NEEDS_PROTECT));
        }
        Ok(Self {
            mode: raw.mode,
            classes: raw.classes,
            cancel_running: raw.cancel_running,
            protect: raw.protect,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default, Serialize, Deserialize)]
    #[serde(default)]
    struct Doc {
        admission: AdmissionConfig,
        max_wait: MaxWaitConfig,
        weights: ClassWeights,
        hybrid: HybridWeights,
        fair_share: FairShareConfig,
        default_needs: DefaultNeedsConfig,
        supersede: SupersedeConfig,
        unknown_estimate: Option<ConfigDuration>,
    }

    fn parse(text: &str) -> Result<Doc, String> {
        toml::from_str::<Doc>(text).map_err(|e| e.to_string())
    }

    #[test]
    fn defaults() {
        let doc = parse("").unwrap();
        assert!(!doc.admission.cpu, "cpu is not gated by default");
        assert!(doc.admission.ram, "ram is gated by default (P14)");
        assert_eq!(doc.admission.reserve, DEFAULT_RAM_RESERVE);
        assert_eq!(doc.admission.default_ram, DEFAULT_UNKNOWN_RAM);
        assert_eq!(doc.weights, ClassWeights::default());
        assert_eq!(doc.weights.for_class(QueueClass::Interactive), 4);
        assert_eq!(doc.max_wait.for_class(QueueClass::Batch), None);
        assert!(!doc.fair_share.enabled);
        assert_eq!(
            doc.fair_share.half_life.get(),
            Duration::from_secs(6 * 3600)
        );
        assert_eq!(doc.supersede.mode, SupersedeMode::Off);
        assert_eq!(doc.supersede.classes, vec![QueueClass::Ci]);
        assert!(doc.supersede.cancel_running);
        assert!(
            doc.supersede.protect().is_empty(),
            "no shipped branch names"
        );
    }

    #[test]
    fn admission_takes_a_reserve_and_a_default_footprint() {
        let doc =
            parse("[admission]\nram = false\nreserve = \"4G\"\ndefault_ram = \"512M\"\n").unwrap();
        assert!(!doc.admission.ram);
        assert_eq!(doc.admission.reserve, 4 << 30);
        assert_eq!(doc.admission.default_ram, 512 << 20);
        let text = toml::to_string(&doc.admission).unwrap();
        let back: AdmissionConfig = toml::from_str(&text).unwrap();
        assert_eq!(back, doc.admission, "{text}");
        assert_eq!(
            parse("[admission]\nreserve = 0\n")
                .unwrap()
                .admission
                .reserve,
            0
        );
        assert_eq!(
            parse("[admission]\nreserve = 1048576\n")
                .unwrap()
                .admission
                .reserve,
            1 << 20
        );
        let err = parse("[admission]\nreserve = \"lots\"\n").unwrap_err();
        assert!(err.contains("lots"), "{err}");
        // A class override changes cpu and ram only; the reserve is the host's.
        let base = AdmissionConfig::new().with_reserve(8 << 30);
        let over = AdmissionOverride::new().with_ram(false).over(base);
        assert_eq!(over, base.with_ram(false));
    }

    #[test]
    fn every_table_parses() {
        let doc = parse(
            r#"
unknown_estimate = "45m"
[admission]
cpu = true
[max_wait]
batch = "12h"
[weights]
batch = 3
[hybrid]
time = 2
fair = 0
[fair_share]
enabled = true
half_life = "2h"
default_weight = 2
weights = { "github.com/o/r" = 5 }
cap_permille = 600
[default_needs]
ci = "cpu=2,ram=4G,pool=disk"
[supersede]
mode = "enforce"
classes = ["ci", "batch"]
cancel_running = false
protect = ["refs/heads/main", "refs/tags/*"]
"#,
        )
        .unwrap();
        assert_eq!(
            doc.unknown_estimate.unwrap().get(),
            Duration::from_secs(2700)
        );
        assert_eq!(
            doc.max_wait.for_class(QueueClass::Batch),
            Some(Duration::from_secs(12 * 3600))
        );
        assert_eq!(doc.admission, AdmissionConfig::new().with_cpu(true));
        assert_eq!(doc.weights.for_class(QueueClass::Batch), 3);
        assert_eq!(doc.hybrid.as_array(), [2, 1, 1, 1, 0]);
        assert_eq!(doc.fair_share.weights.get("github.com/o/r"), Some(&5));
        assert_eq!(doc.fair_share.cap_permille, Some(600));
        assert_eq!(
            doc.default_needs.for_class(QueueClass::Ci),
            Some(
                &ResourceNeeds::new()
                    .with_cpu_millis(2000)
                    .with_ram_bytes(4 << 30)
                    .with_pool("disk", 1)
            )
        );
        assert_eq!(doc.supersede.mode, SupersedeMode::Enforce);
        assert_eq!(doc.supersede.protect().len(), 2);
        let text = toml::to_string(&doc).unwrap();
        let back = parse(&text).unwrap();
        assert_eq!(back.fair_share, doc.fair_share);
        assert_eq!(back.default_needs, doc.default_needs);
        assert_eq!(back.supersede, doc.supersede);
        assert_eq!(back.max_wait, doc.max_wait);
        assert_eq!(back.admission, doc.admission);
    }

    #[test]
    fn refusals() {
        for (bad, why) in [
            ("[default_needs]\nbatch = \"gpu=1\"\n", DEFAULT_NEEDS_GPU),
            (
                "[default_needs]\nci = \"cpu=1,vram=8G\"\n",
                DEFAULT_NEEDS_GPU,
            ),
            ("[default_needs]\nci = \"cpu=lots\"\n", "cpu=lots"),
            ("[supersede]\nmode = \"enforce\"\n", "protect"),
            ("[supersede]\nmode = \"always\"\n", "always"),
            ("[supersede]\nkeep = 1\n", "keep"),
            ("[fair_share]\ncap_permille = 0\n", "1..=1000"),
            ("[fair_share]\nhalf_life = 6\n", "string"),
            ("[max_wait]\nnightly = \"1h\"\n", "nightly"),
            ("[weights]\nbatch = 1.5\n", "1.5"),
            ("unknown_estimate = \"soon\"\n", "soon"),
            ("[admission]\ngpu = false\n", "gpu"),
            ("[admission]\ncpu = \"off\"\n", "bool"),
        ] {
            let err = parse(bad).unwrap_err();
            assert!(err.contains(why), "{bad}: {err}");
        }
        // An explicit empty protect list is enough for enforce.
        let doc = parse("[supersede]\nmode = \"enforce\"\nprotect = []\n").unwrap();
        assert_eq!(doc.supersede.mode, SupersedeMode::Enforce);
    }

    #[test]
    fn durations_print_back_in_the_same_form() {
        for text in ["30m", "6h", "1h 30m", "250ms"] {
            let parsed: ConfigDuration = toml::Value::String(text.into()).try_into().unwrap();
            let shown = parsed.to_string();
            let again: ConfigDuration = toml::Value::String(shown.clone()).try_into().unwrap();
            assert_eq!(again, parsed, "{text} -> {shown}");
        }
    }
}
