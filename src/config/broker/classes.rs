// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[queue.class.<class>]` of `broker.toml` (0.4 scheduling track,
//! docs/HOST_SCHEDULING.md): the systemd resource settings each queue
//! class's units get. Package S1a applies them at launch; this module only
//! parses and checks them.
//!
//! ```toml
//! [queue.class.batch]
//! cpu_weight = "idle"          # or 1..=10000
//! idle_except = ["gpu", "pools"]
//! io_weight = 10
//! mem_high = "48G"
//! oom_score_adjust = 500
//! oom_policy = "kill"
//! cpu_quota_from_needs = false # the default; true maps cpu= to CPUQuota=
//!
//! [queue.class.ci.admission]   # override [queue.admission] for one class
//! cpu = true
//! ```

use std::fmt;

use blut_types::admission::{QueueClass, ResourceNeeds};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::BrokerConfig;
use super::policy::AdmissionOverride;

/// `[queue.class]`: settings per queue class. A class without a table keeps
/// what the launcher gives it.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassesConfig {
    /// `[queue.class.interactive]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interactive: Option<ClassSettings>,
    /// `[queue.class.ci]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ci: Option<ClassSettings>,
    /// `[queue.class.batch]`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch: Option<ClassSettings>,
}

impl ClassesConfig {
    /// No class settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the settings of `class`. A class this build does not know is
    /// ignored.
    pub fn with_class(mut self, class: QueueClass, settings: ClassSettings) -> Self {
        let slot = Some(settings);
        match class {
            QueueClass::Interactive => self.interactive = slot,
            QueueClass::Ci => self.ci = slot,
            QueueClass::Batch => self.batch = slot,
            _ => {}
        }
        self
    }

    /// The settings of `class`, when it has a table.
    pub fn for_class(&self, class: QueueClass) -> Option<&ClassSettings> {
        match class {
            QueueClass::Interactive => self.interactive.as_ref(),
            QueueClass::Ci => self.ci.as_ref(),
            QueueClass::Batch => self.batch.as_ref(),
            _ => None,
        }
    }
}

/// The settings of one queue class.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ClassSettings {
    /// `CPUWeight=`: a weight, or `idle`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu_weight: Option<CpuWeight>,
    /// What keeps a node off `idle`: a node holding a GPU (`gpu`) or any
    /// pool slot (`pools`) never gets the idle weight, so it cannot starve
    /// work that waits on what it holds (the priority-inversion guard).
    pub idle_except: Vec<IdleExcept>,
    /// `IOWeight=`, 1..=10000. It has no effect without iocost or BFQ.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_io_weight"
    )]
    pub io_weight: Option<u16>,
    /// `MemoryHigh=`: bytes (`48G`), a percentage or `infinity`.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_memory"
    )]
    pub mem_high: Option<String>,
    /// `MemoryMax=`, in the same forms.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_memory"
    )]
    pub mem_max: Option<String>,
    /// `MemorySwapMax=`, in the same forms.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_memory"
    )]
    pub swap_max: Option<String>,
    /// Set `MemoryHigh=` from the node's declared `ram=`.
    pub mem_high_from_needs: bool,
    /// `OOMScoreAdjust=`, 0..=1000. A negative value is refused: an
    /// unprivileged user manager cannot lower it.
    #[serde(
        skip_serializing_if = "Option::is_none",
        deserialize_with = "de_oom_score_adjust"
    )]
    pub oom_score_adjust: Option<u16>,
    /// `OOMPolicy=`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oom_policy: Option<OomPolicy>,
    /// Map the node's declared `cpu=` to `CPUQuota=`, as 0.3 does. Default
    /// off (owner decision 2026-12-19): a declared `cpu=` is a hint for
    /// history and, when `[queue.admission] cpu` is on, an admission need;
    /// the class's `cpu_weight` shares the CPU.
    pub cpu_quota_from_needs: bool,
    /// `[queue.class.<class>.admission]`: this class's override of
    /// `[queue.admission]`.
    #[serde(skip_serializing_if = "AdmissionOverride::is_empty")]
    pub admission: AdmissionOverride,
}

impl Default for ClassSettings {
    fn default() -> Self {
        Self {
            cpu_weight: None,
            idle_except: vec![IdleExcept::Gpu, IdleExcept::Pools],
            io_weight: None,
            mem_high: None,
            mem_max: None,
            swap_max: None,
            mem_high_from_needs: false,
            oom_score_adjust: None,
            oom_policy: None,
            cpu_quota_from_needs: false,
            admission: AdmissionOverride::default(),
        }
    }
}

impl ClassSettings {
    /// The defaults: no weights or limits, `idle_except = [gpu, pools]`,
    /// `cpu_quota_from_needs = false`, no admission override.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the CPU weight.
    pub fn with_cpu_weight(mut self, weight: CpuWeight) -> Self {
        self.cpu_weight = Some(weight);
        self
    }

    /// Set whether `cpu=` maps to `CPUQuota=`.
    pub fn with_cpu_quota_from_needs(mut self, on: bool) -> Self {
        self.cpu_quota_from_needs = on;
        self
    }

    /// Override `[queue.admission]` for this class.
    pub fn with_admission(mut self, admission: AdmissionOverride) -> Self {
        self.admission = admission;
        self
    }

    /// Set `OOMScoreAdjust=` (checked at parse only).
    pub fn with_oom_score_adjust(mut self, adjust: u16) -> Self {
        self.oom_score_adjust = Some(adjust);
        self
    }

    /// The CPU weight a node gets: `idle` falls back to no weight when the
    /// node holds a GPU or a pool slot that `idle_except` names.
    pub fn cpu_weight_for(&self, needs: Option<&ResourceNeeds>) -> Option<CpuWeight> {
        match self.cpu_weight {
            Some(CpuWeight::Idle) => {
                let holds_gpu = needs.is_some_and(|n| n.gpu.count > 0);
                let holds_pool = needs.is_some_and(|n| n.pools.values().any(|s| *s > 0));
                let excepted = (holds_gpu && self.idle_except.contains(&IdleExcept::Gpu))
                    || (holds_pool && self.idle_except.contains(&IdleExcept::Pools));
                (!excepted).then_some(CpuWeight::Idle)
            }
            other => other,
        }
    }
}

/// `CPUWeight=`: an integer 1..=10000, or `idle`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuWeight {
    /// A weight, 1..=10000.
    Weight(u16),
    /// The idle weight: runs only when nothing else wants the CPU.
    Idle,
}

impl fmt::Display for CpuWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CpuWeight::Weight(w) => write!(f, "{w}"),
            CpuWeight::Idle => f.write_str("idle"),
        }
    }
}

impl Serialize for CpuWeight {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            CpuWeight::Weight(w) => s.serialize_u16(*w),
            CpuWeight::Idle => s.serialize_str("idle"),
        }
    }
}

impl<'de> Deserialize<'de> for CpuWeight {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = CpuWeight;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a weight 1..=10000 or \"idle\"")
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<CpuWeight, E> {
                u16::try_from(v)
                    .ok()
                    .filter(|w| (1..=10000).contains(w))
                    .map(CpuWeight::Weight)
                    .ok_or_else(|| E::custom(format!("cpu_weight {v} is outside 1..=10000")))
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<CpuWeight, E> {
                self.visit_i64(i64::try_from(v).unwrap_or(i64::MAX))
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<CpuWeight, E> {
                match v.trim() {
                    "idle" => Ok(CpuWeight::Idle),
                    other => Err(E::custom(format!(
                        "cpu_weight `{other}`: expected a weight 1..=10000 or \"idle\""
                    ))),
                }
            }
        }
        d.deserialize_any(Visitor)
    }
}

/// What keeps a node off the `idle` CPU weight.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IdleExcept {
    /// A node holding a GPU.
    Gpu,
    /// A node holding any pool slot.
    Pools,
}

/// `OOMPolicy=`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OomPolicy {
    /// Stop the unit.
    Kill,
    /// Stop the unit, more gently.
    Stop,
    /// Keep the unit running.
    Continue,
}

fn de_io_weight<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u16>, D::Error> {
    let raw = i64::deserialize(d)?;
    u16::try_from(raw)
        .ok()
        .filter(|w| (1..=10000).contains(w))
        .map(Some)
        .ok_or_else(|| serde::de::Error::custom(format!("io_weight {raw} is outside 1..=10000")))
}

/// The error of an `OOMScoreAdjust=` below 0.
pub(crate) const NEGATIVE_OOM_SCORE: &str =
    "an unprivileged user manager cannot lower OOMScoreAdjust";

fn de_oom_score_adjust<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u16>, D::Error> {
    let raw = i64::deserialize(d)?;
    if raw < 0 {
        return Err(serde::de::Error::custom(format!(
            "oom_score_adjust {raw}: {NEGATIVE_OOM_SCORE}"
        )));
    }
    u16::try_from(raw)
        .ok()
        .filter(|v| *v <= 1000)
        .map(Some)
        .ok_or_else(|| {
            serde::de::Error::custom(format!("oom_score_adjust {raw} is outside 0..=1000"))
        })
}

/// Whether `text` is a memory setting systemd takes: a byte size in the
/// needs form (`48G`), a percentage 0..=100, or `infinity`.
fn valid_memory(text: &str) -> bool {
    let text = text.trim();
    if text == "infinity" {
        return true;
    }
    if let Some(pct) = text.strip_suffix('%') {
        return pct.parse::<u8>().is_ok_and(|p| p <= 100);
    }
    format!("ram={text}").parse::<ResourceNeeds>().is_ok()
}

fn de_memory<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    let raw = String::deserialize(d)?;
    if valid_memory(&raw) {
        Ok(Some(raw.trim().to_string()))
    } else {
        Err(serde::de::Error::custom(format!(
            "`{raw}`: expected bytes (48G), a percentage (50%) or infinity"
        )))
    }
}

/// The settings `[queue.class.<class>]` gives `class`, when any.
pub fn class_settings_for(cfg: &BrokerConfig, class: QueueClass) -> Option<ClassSettings> {
    cfg.queue.class_settings(class).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Doc {
        #[serde(default)]
        class: ClassesConfig,
    }

    fn parse(text: &str) -> Result<ClassesConfig, String> {
        toml::from_str::<Doc>(text)
            .map(|d| d.class)
            .map_err(|e| e.to_string())
    }

    #[test]
    fn a_full_table_round_trips() {
        let text = r#"
[class.batch]
cpu_weight = "idle"
idle_except = ["gpu"]
io_weight = 10
mem_high = "48G"
mem_max = "90%"
swap_max = "infinity"
mem_high_from_needs = true
oom_score_adjust = 500
oom_policy = "continue"
cpu_quota_from_needs = false

[class.batch.admission]
ram = true

[class.ci]
cpu_weight = 200
cpu_quota_from_needs = true
"#;
        let cfg = parse(text).unwrap();
        let batch = cfg.for_class(QueueClass::Batch).unwrap();
        assert_eq!(batch.cpu_weight, Some(CpuWeight::Idle));
        assert_eq!(batch.idle_except, vec![IdleExcept::Gpu]);
        assert_eq!(batch.io_weight, Some(10));
        assert_eq!(batch.oom_score_adjust, Some(500));
        assert_eq!(batch.oom_policy, Some(OomPolicy::Continue));
        assert!(!batch.cpu_quota_from_needs);
        assert_eq!(batch.admission, AdmissionOverride::new().with_ram(true));
        let ci = cfg.for_class(QueueClass::Ci).unwrap();
        assert_eq!(ci.cpu_weight, Some(CpuWeight::Weight(200)));
        assert!(ci.cpu_quota_from_needs);
        assert!(
            ci.admission.is_empty(),
            "no override inherits [queue.admission]"
        );
        assert!(
            !ClassSettings::default().cpu_quota_from_needs,
            "cpu= maps to no CPUQuota= by default"
        );
        assert_eq!(ci.idle_except, vec![IdleExcept::Gpu, IdleExcept::Pools]);
        assert!(cfg.for_class(QueueClass::Interactive).is_none());

        let back = parse(&toml::to_string(&Doc { class: cfg.clone() }).unwrap()).unwrap();
        assert_eq!(back, cfg);
    }

    #[test]
    fn every_refusal_names_its_reason() {
        for (bad, why) in [
            ("[class.batch]\noom_score_adjust = -1\n", NEGATIVE_OOM_SCORE),
            ("[class.batch]\noom_score_adjust = 1001\n", "0..=1000"),
            ("[class.batch]\ncpu_weight = 0\n", "1..=10000"),
            ("[class.batch]\ncpu_weight = 10001\n", "1..=10000"),
            ("[class.batch]\ncpu_weight = \"low\"\n", "idle"),
            ("[class.batch]\nio_weight = 0\n", "1..=10000"),
            ("[class.batch]\nmem_high = \"lots\"\n", "infinity"),
            ("[class.batch]\nmem_max = \"101%\"\n", "infinity"),
            ("[class.batch]\noom_policy = \"panic\"\n", "panic"),
            ("[class.batch]\nidle_except = [\"cpu\"]\n", "cpu"),
            ("[class.batch]\nnice = 5\n", "nice"),
            ("[class.batch.admission]\ngpu = false\n", "gpu"),
            ("[class.nightly]\ncpu_weight = 1\n", "nightly"),
        ] {
            let err = parse(bad).unwrap_err();
            assert!(err.contains(why), "{bad}: {err}");
        }
    }

    #[test]
    fn idle_never_reaches_a_gpu_or_pool_holder() {
        let settings = ClassSettings::new().with_cpu_weight(CpuWeight::Idle);
        let plain = ResourceNeeds::new().with_cpu_millis(1000);
        let gpu = ResourceNeeds::new().with_gpu(1, 0);
        let pool = ResourceNeeds::new().with_pool("disk", 1);
        assert_eq!(settings.cpu_weight_for(Some(&plain)), Some(CpuWeight::Idle));
        assert_eq!(settings.cpu_weight_for(None), Some(CpuWeight::Idle));
        assert_eq!(settings.cpu_weight_for(Some(&gpu)), None);
        assert_eq!(settings.cpu_weight_for(Some(&pool)), None);
        let weighted = ClassSettings::new().with_cpu_weight(CpuWeight::Weight(50));
        assert_eq!(
            weighted.cpu_weight_for(Some(&gpu)),
            Some(CpuWeight::Weight(50))
        );
    }
}
