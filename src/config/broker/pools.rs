// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `[pools.<name>]` and `[queue]` of `broker.toml` (#138): the named slot
//! pools the host ledger admits against, and the queue settings (ageing,
//! backfill, the shared GPU lock, capacity overrides and the systemd slice of
//! each queue class). See docs/GENERAL_RUNNER.md, "Ledger".
//!
//! ```toml
//! [pools.licence]
//! slots = 2
//!
//! [pools.disk]
//! slots = 2
//! legacy_flock_dir = "${XDG_RUNTIME_DIR}/heavy"   # also take a `heavy` slot
//!
//! [queue]
//! age_step_secs = 300
//! backfill = true
//! legacy_gpu_lock = true
//! capacity = { cpu = 16, ram = "64G", gpu = 2 }
//!
//! [queue.admission]       # which of cpu and ram gate admission (default: neither)
//! cpu = true
//!
//! [queue.slices]
//! ci = "ci.slice"
//! batch = "ci.slice"
//! ```

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use blut_types::admission::{QueueClass, ResourceNeeds};

use super::BrokerConfig;
use super::classes::{ClassSettings, ClassesConfig};
use super::policy::{
    AdmissionConfig, BackfillMode, ClassWeights, ConfigDuration, DefaultNeedsConfig,
    FairShareConfig, HybridWeights, MaxWaitConfig, QueuePolicyName, SupersedeConfig,
};

/// `[pools.<name>]`: named slot pools, one table per pool.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PoolsConfig(pub(crate) BTreeMap<String, PoolConfig>);

impl PoolsConfig {
    /// No pools.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add (or replace) pool `name`.
    pub fn with_pool(mut self, name: impl Into<String>, pool: PoolConfig) -> Self {
        self.0.insert(name.into(), pool);
        self
    }

    /// Pool `name`, when configured.
    pub fn get(&self, name: &str) -> Option<&PoolConfig> {
        self.0.get(name)
    }

    /// Every pool, by name.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &PoolConfig)> {
        self.0.iter().map(|(name, pool)| (name.as_str(), pool))
    }

    /// Whether no pool is configured.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// One named slot pool.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolConfig {
    /// Slots in the pool.
    pub slots: u32,
    /// Directory of the legacy `heavy` slot files. When set, a ledger lease
    /// on this pool also flocks one free `<legacy_prefix><i>` file per slot
    /// (`i` from 1), and slot files held outside the ledger count as used.
    /// `${VAR}` and `${VAR:-default}` expand from the environment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_flock_dir: Option<String>,
    /// File name prefix of the legacy slot files; `<name>-slot` when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_prefix: Option<String>,
}

impl PoolConfig {
    /// A pool of `slots` slots with no legacy slot files.
    pub fn new(slots: u32) -> Self {
        Self {
            slots,
            legacy_flock_dir: None,
            legacy_prefix: None,
        }
    }

    /// Mirror the legacy slot files in `dir` (unexpanded, as in the file).
    pub fn with_legacy_flock_dir(mut self, dir: impl Into<String>) -> Self {
        self.legacy_flock_dir = Some(dir.into());
        self
    }

    /// Set the legacy slot file prefix.
    pub fn with_legacy_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.legacy_prefix = Some(prefix.into());
        self
    }

    /// The legacy slot file prefix of pool `name`.
    pub fn legacy_prefix_for(&self, name: &str) -> String {
        self.legacy_prefix
            .clone()
            .unwrap_or_else(|| format!("{name}-slot"))
    }

    /// The legacy slot directory with its variables expanded; `Ok(None)` when
    /// the pool has none, `Err` naming the variable when one is unset.
    pub fn legacy_dir(&self) -> Result<Option<PathBuf>, String> {
        self.legacy_flock_dir
            .as_deref()
            .map(|dir| expand_vars(dir, |name| std::env::var(name).ok()).map(PathBuf::from))
            .transpose()
    }
}

/// Expand `${NAME}` and `${NAME:-default}` in `text`. An unset or empty
/// variable without a default is an error that names it.
fn expand_vars(text: &str, lookup: impl Fn(&str) -> Option<String>) -> Result<String, String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            return Err(format!("unterminated ${{ in {text:?}"));
        };
        let body = &after[..end];
        let (name, default) = match body.split_once(":-") {
            Some((name, default)) => (name, Some(default)),
            None => (body, None),
        };
        match (lookup(name).filter(|v| !v.is_empty()), default) {
            (Some(value), _) => out.push_str(&value),
            (None, Some(default)) => out.push_str(default),
            (None, None) => return Err(format!("${{{name}}} is not set (in {text:?})")),
        }
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// `[queue]`: queue settings, with `[queue.slices]`, `[queue.capacity]`,
/// `[queue.admission]`, `[queue.class.<class>]` and the scheduling keys of
/// [`super::policy`].
///
/// The keys this module types are read through the accessors. The keys in
/// [`UNTYPED_QUEUE_KEYS`] belong to another unit (`freezer_selftest_slice`,
/// #142) and are kept, untyped, in `.0` for that unit to read. Any other key
/// is refused, naming the closest typed key, so a typo such as `polcy` never
/// silently runs the default.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QueueConfig(pub(crate) toml::Table, QueueSettings);

/// The `[queue]` keys this module types, as one TOML table. Every field
/// serializes, at its default too (`Option` appears only inside
/// sub-tables), so [`QUEUE_KEYS`] can be checked against it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct QueueSettings {
    age_step_secs: u64,
    backfill: BackfillMode,
    legacy_gpu_lock: bool,
    capacity: CapacityConfig,
    admission: AdmissionConfig,
    slices: SlicesConfig,
    class: ClassesConfig,
    policy: QueuePolicyName,
    unknown_estimate: ConfigDuration,
    reserve_depth: u32,
    max_wait: MaxWaitConfig,
    weights: ClassWeights,
    hybrid: HybridWeights,
    fair_share: FairShareConfig,
    default_needs: DefaultNeedsConfig,
    supersede: SupersedeConfig,
}

/// The keys of [`QueueSettings`], split off `[queue]` before it is typed.
const QUEUE_KEYS: [&str; 16] = [
    "age_step_secs",
    "backfill",
    "legacy_gpu_lock",
    "capacity",
    "admission",
    "slices",
    "class",
    "policy",
    "unknown_estimate",
    "reserve_depth",
    "max_wait",
    "weights",
    "hybrid",
    "fair_share",
    "default_needs",
    "supersede",
];

/// The `[queue]` keys another unit reads from [`QueueConfig`]'s untyped
/// table. Every other unknown key is refused.
pub const UNTYPED_QUEUE_KEYS: [&str; 1] = ["freezer_selftest_slice"];

impl Default for QueueSettings {
    fn default() -> Self {
        Self {
            age_step_secs: 300,
            backfill: BackfillMode::Conservative,
            legacy_gpu_lock: true,
            capacity: CapacityConfig::default(),
            admission: AdmissionConfig::default(),
            slices: SlicesConfig::default(),
            class: ClassesConfig::default(),
            policy: QueuePolicyName::Fifo,
            unknown_estimate: ConfigDuration::from_secs(30 * 60),
            reserve_depth: 1,
            max_wait: MaxWaitConfig::default(),
            weights: ClassWeights::default(),
            hybrid: HybridWeights::default(),
            fair_share: FairShareConfig::default(),
            default_needs: DefaultNeedsConfig::default(),
            supersede: SupersedeConfig::default(),
        }
    }
}

/// The edit distance between `a` and `b` (insert, delete, substitute).
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != *cb);
            cur.push((prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The typed `[queue]` key closest to `key`.
fn closest_queue_key(key: &str) -> &'static str {
    QUEUE_KEYS
        .iter()
        .copied()
        .min_by_key(|typed| edit_distance(key, typed))
        .unwrap_or("policy")
}

impl Serialize for QueueConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::Error as _;
        let mut table = self.0.clone();
        match toml::Value::try_from(&self.1).map_err(S::Error::custom)? {
            toml::Value::Table(typed) => table.extend(typed),
            other => return Err(S::Error::custom(format!("[queue] serialized as {other}"))),
        }
        table.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for QueueConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let mut rest = toml::Table::deserialize(deserializer)?;
        if let Some(unknown) = rest.keys().find(|key| {
            !QUEUE_KEYS.contains(&key.as_str()) && !UNTYPED_QUEUE_KEYS.contains(&key.as_str())
        }) {
            return Err(D::Error::custom(format!(
                "unknown [queue] key `{unknown}`; did you mean `{}`?",
                closest_queue_key(unknown)
            )));
        }
        let typed: toml::Table = QUEUE_KEYS
            .iter()
            .filter_map(|key| rest.remove(*key).map(|value| (key.to_string(), value)))
            .collect();
        let settings = toml::Value::Table(typed)
            .try_into::<QueueSettings>()
            .map_err(D::Error::custom)?;
        Ok(Self(rest, settings))
    }
}

impl QueueConfig {
    /// The defaults: ageing every 300 s, conservative backfill, the shared
    /// GPU lock on, probed capacity, cpu and ram not gated, no slices, the fifo policy, and every
    /// scheduling key at its default.
    pub fn new() -> Self {
        Self::default()
    }

    /// A waiting ticket moves up one class rank per this many seconds of
    /// waiting (`0` turns ageing off).
    pub fn age_step_secs(&self) -> u64 {
        self.1.age_step_secs
    }

    /// Whether a lower ticket may start early when it fits without delaying
    /// any higher one (any backfill mode but `off`).
    pub fn backfill(&self) -> bool {
        self.1.backfill.is_on()
    }

    /// The backfill mode.
    pub fn backfill_mode(&self) -> BackfillMode {
        self.1.backfill
    }

    /// The ordering policy.
    pub fn policy(&self) -> QueuePolicyName {
        self.1.policy
    }

    /// The duration assumed for a node without history.
    pub fn unknown_estimate(&self) -> Duration {
        self.1.unknown_estimate.get()
    }

    /// How many tickets ahead a backfill reserves for.
    pub fn reserve_depth(&self) -> u32 {
        self.1.reserve_depth
    }

    /// After how long a waiting ticket of `class` starves; `None` never.
    pub fn max_wait(&self, class: QueueClass) -> Option<Duration> {
        self.1.max_wait.for_class(class)
    }

    /// The weight of `class`.
    pub fn class_weight(&self, class: QueueClass) -> u32 {
        self.1.weights.for_class(class)
    }

    /// The weights of the `hybrid` policy.
    pub fn hybrid(&self) -> &HybridWeights {
        &self.1.hybrid
    }

    /// `[queue.fair_share]`.
    pub fn fair_share(&self) -> &FairShareConfig {
        &self.1.fair_share
    }

    /// The default needs of `class`, when `[queue.default_needs]` sets them.
    pub fn default_needs(&self, class: QueueClass) -> Option<&ResourceNeeds> {
        self.1.default_needs.for_class(class)
    }

    /// `[queue.supersede]`.
    pub fn supersede(&self) -> &SupersedeConfig {
        &self.1.supersede
    }

    /// `[queue.class]`.
    pub fn classes(&self) -> &ClassesConfig {
        &self.1.class
    }

    /// The settings of `class`, when `[queue.class.<class>]` exists.
    pub fn class_settings(&self, class: QueueClass) -> Option<&ClassSettings> {
        self.1.class.for_class(class)
    }

    /// Whether the ledger's GPU leases share the box-wide `scheduler.lock`,
    /// so a blut that predates the ledger still sees the GPU held.
    pub fn legacy_gpu_lock(&self) -> bool {
        self.1.legacy_gpu_lock
    }

    /// Capacity overrides; unset resources are probed.
    pub fn capacity(&self) -> &CapacityConfig {
        &self.1.capacity
    }

    /// The systemd slice of each queue class.
    pub fn slices(&self) -> &SlicesConfig {
        &self.1.slices
    }

    /// `[queue.admission]`: which resources gate admission, before any
    /// class override.
    pub fn admission(&self) -> AdmissionConfig {
        self.1.admission
    }

    /// Which resources gate admission for `class`: `[queue.admission]` with
    /// `[queue.class.<class>.admission]` over it.
    pub fn admission_for(&self, class: QueueClass) -> AdmissionConfig {
        match self.class_settings(class) {
            Some(settings) => settings.admission.over(self.1.admission),
            None => self.1.admission,
        }
    }

    /// Set `[queue.admission]`.
    pub fn with_admission(mut self, admission: AdmissionConfig) -> Self {
        self.1.admission = admission;
        self
    }

    /// Set the ageing step.
    pub fn with_age_step_secs(mut self, secs: u64) -> Self {
        self.1.age_step_secs = secs;
        self
    }

    /// Turn backfill on (conservative) or off.
    pub fn with_backfill(mut self, backfill: bool) -> Self {
        self.1.backfill = BackfillMode::from_bool(backfill);
        self
    }

    /// Set the backfill mode.
    pub fn with_backfill_mode(mut self, mode: BackfillMode) -> Self {
        self.1.backfill = mode;
        self
    }

    /// Set the ordering policy.
    pub fn with_policy(mut self, policy: QueuePolicyName) -> Self {
        self.1.policy = policy;
        self
    }

    /// Set the starvation bounds.
    pub fn with_max_wait(mut self, max_wait: MaxWaitConfig) -> Self {
        self.1.max_wait = max_wait;
        self
    }

    /// Set the class settings.
    pub fn with_classes(mut self, classes: ClassesConfig) -> Self {
        self.1.class = classes;
        self
    }

    /// Turn the shared box-wide GPU lock on or off.
    pub fn with_legacy_gpu_lock(mut self, on: bool) -> Self {
        self.1.legacy_gpu_lock = on;
        self
    }

    /// Set the capacity overrides.
    pub fn with_capacity(mut self, capacity: CapacityConfig) -> Self {
        self.1.capacity = capacity;
        self
    }

    /// Set the slices.
    pub fn with_slices(mut self, slices: SlicesConfig) -> Self {
        self.1.slices = slices;
        self
    }
}

/// `[queue].capacity`: what the ledger may hand out, overriding the probe.
/// `cpu` is in cores (`16`, `0.5`), `ram` in bytes or with a binary suffix
/// (`"64G"`), `gpu` a device count.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawCapacity", into = "RawCapacity")]
pub struct CapacityConfig {
    /// CPU in millicores.
    pub cpu_millis: Option<u32>,
    /// RAM in bytes.
    pub ram_bytes: Option<u64>,
    /// GPU devices.
    pub gpu: Option<u32>,
}

impl CapacityConfig {
    /// No overrides.
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the CPU capacity (millicores).
    pub fn with_cpu_millis(mut self, millis: u32) -> Self {
        self.cpu_millis = Some(millis);
        self
    }

    /// Override the RAM capacity (bytes).
    pub fn with_ram_bytes(mut self, bytes: u64) -> Self {
        self.ram_bytes = Some(bytes);
        self
    }

    /// Override the GPU capacity (devices).
    pub fn with_gpu(mut self, devices: u32) -> Self {
        self.gpu = Some(devices);
        self
    }
}

/// The TOML form of [`CapacityConfig`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct RawCapacity {
    #[serde(skip_serializing_if = "Option::is_none")]
    cpu: Option<toml::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ram: Option<toml::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu: Option<u32>,
}

/// One scalar of a capacity table as the text the needs parser reads.
fn scalar_text(key: &str, value: &toml::Value) -> Result<String, String> {
    match value {
        toml::Value::Integer(n) if *n >= 0 => Ok(n.to_string()),
        toml::Value::Float(x) if x.is_finite() && *x >= 0.0 => Ok(format!("{x}")),
        toml::Value::String(s) => Ok(s.trim().to_string()),
        other => Err(format!(
            "capacity.{key}: expected a non-negative number or a string, got {other}"
        )),
    }
}

/// The value of `key` in the canonical needs form of `needs`.
fn canonical_part(needs: &ResourceNeeds, key: &str) -> String {
    needs
        .to_string()
        .split(',')
        .find_map(|token| {
            token
                .strip_prefix(key)
                .and_then(|rest| rest.strip_prefix('='))
                .map(str::to_string)
        })
        .unwrap_or_default()
}

impl TryFrom<RawCapacity> for CapacityConfig {
    type Error = String;

    fn try_from(raw: RawCapacity) -> Result<Self, String> {
        // Read through the needs parser, so `capacity` takes exactly the
        // forms `--needs` takes.
        let parse = |key: &str, value: &toml::Value| -> Result<ResourceNeeds, String> {
            let text = scalar_text(key, value)?;
            format!("{key}={text}")
                .parse::<ResourceNeeds>()
                .map_err(|e| format!("capacity.{e}"))
        };
        Ok(Self {
            cpu_millis: raw
                .cpu
                .as_ref()
                .map(|v| parse("cpu", v).map(|n| n.cpu_millis))
                .transpose()?,
            ram_bytes: raw
                .ram
                .as_ref()
                .map(|v| parse("ram", v).map(|n| n.ram_bytes))
                .transpose()?,
            gpu: raw.gpu,
        })
    }
}

impl From<CapacityConfig> for RawCapacity {
    fn from(cap: CapacityConfig) -> Self {
        Self {
            cpu: cap.cpu_millis.map(|millis| {
                let text = canonical_part(&ResourceNeeds::new().with_cpu_millis(millis), "cpu");
                match text.parse::<i64>() {
                    Ok(whole) => toml::Value::Integer(whole),
                    Err(_) => toml::Value::String(text),
                }
            }),
            ram: cap.ram_bytes.map(|bytes| {
                toml::Value::String(canonical_part(
                    &ResourceNeeds::new().with_ram_bytes(bytes),
                    "ram",
                ))
            }),
            gpu: cap.gpu,
        }
    }
}

/// `[queue.slices]`: the systemd slice each queue class runs in. A class
/// without one runs where the launcher puts it.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SlicesConfig {
    /// Slice of interactive work.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interactive: Option<String>,
    /// Slice of CI work.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ci: Option<String>,
    /// Slice of batch work.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
}

impl SlicesConfig {
    /// No slices.
    pub fn new() -> Self {
        Self::default()
    }

    /// Run `class` in `slice`. A class this build does not know is ignored.
    pub fn with_slice(mut self, class: QueueClass, slice: impl Into<String>) -> Self {
        let slice = Some(slice.into());
        match class {
            QueueClass::Interactive => self.interactive = slice,
            QueueClass::Ci => self.ci = slice,
            QueueClass::Batch => self.batch = slice,
            _ => {}
        }
        self
    }

    /// The slice of `class`, when one is configured.
    pub fn for_class(&self, class: QueueClass) -> Option<&str> {
        match class {
            QueueClass::Interactive => self.interactive.as_deref(),
            QueueClass::Ci => self.ci.as_deref(),
            QueueClass::Batch => self.batch.as_deref(),
            _ => None,
        }
    }
}

/// The systemd slice the nodes of `class` must run in, when `[queue.slices]`
/// maps one.
pub fn slice_for(cfg: &BrokerConfig, class: QueueClass) -> Option<String> {
    cfg.queue.slices().for_class(class).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: &str = r#"
[pools.licence]
slots = 2

[pools.disk]
slots = 2
legacy_flock_dir = "${XDG_RUNTIME_DIR}/heavy"
legacy_prefix = "disk-slot"

[queue]
age_step_secs = 120
backfill = false
legacy_gpu_lock = false
capacity = { cpu = 16, ram = "64G", gpu = 2 }

[queue.slices]
ci = "ci.slice"
batch = "batch.slice"
"#;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Doc {
        #[serde(default)]
        pools: PoolsConfig,
        #[serde(default)]
        queue: QueueConfig,
    }

    #[test]
    fn full_tables_parse_into_types() {
        let doc: Doc = toml::from_str(FULL).unwrap();
        assert_eq!(doc.pools.get("licence"), Some(&PoolConfig::new(2)));
        let disk = doc.pools.get("disk").unwrap();
        assert_eq!(disk.slots, 2);
        assert_eq!(
            disk.legacy_flock_dir.as_deref(),
            Some("${XDG_RUNTIME_DIR}/heavy")
        );
        assert_eq!(disk.legacy_prefix_for("disk"), "disk-slot");
        assert_eq!(
            doc.queue,
            QueueConfig::new()
                .with_age_step_secs(120)
                .with_backfill(false)
                .with_legacy_gpu_lock(false)
                .with_capacity(
                    CapacityConfig::new()
                        .with_cpu_millis(16_000)
                        .with_ram_bytes(64 << 30)
                        .with_gpu(2)
                )
                .with_slices(
                    SlicesConfig::new()
                        .with_slice(QueueClass::Ci, "ci.slice")
                        .with_slice(QueueClass::Batch, "batch.slice")
                )
        );
    }

    #[test]
    fn toml_round_trips() {
        let doc: Doc = toml::from_str(FULL).unwrap();
        let text = toml::to_string(&doc).unwrap();
        let back: Doc = toml::from_str(&text).unwrap();
        assert_eq!(back, doc, "{text}");

        let fractional = Doc {
            pools: PoolsConfig::new().with_pool("a", PoolConfig::new(3)),
            queue: QueueConfig::new().with_capacity(
                CapacityConfig::new()
                    .with_cpu_millis(1_500)
                    .with_ram_bytes(3 << 20),
            ),
        };
        let text = toml::to_string(&fractional).unwrap();
        let back: Doc = toml::from_str(&text).unwrap();
        assert_eq!(back, fractional, "{text}");
    }

    #[test]
    fn defaults_and_capacity_forms() {
        let doc: Doc = toml::from_str("").unwrap();
        assert_eq!(doc.queue.age_step_secs(), 300);
        assert!(doc.queue.backfill() && doc.queue.legacy_gpu_lock());
        assert_eq!(doc.queue.capacity(), &CapacityConfig::default());
        assert_eq!(PoolConfig::new(1).legacy_prefix_for("wd"), "wd-slot");

        let doc: Doc =
            toml::from_str("[queue.capacity]\ncpu = 0.5\nram = 1073741824\ngpu = 0\n").unwrap();
        assert_eq!(
            doc.queue.capacity(),
            &CapacityConfig::new()
                .with_cpu_millis(500)
                .with_ram_bytes(1 << 30)
                .with_gpu(0)
        );
        let doc: Doc = toml::from_str("[queue.capacity]\ncpu = \"2\"\nram = \"512M\"\n").unwrap();
        assert_eq!(doc.queue.capacity().cpu_millis, Some(2_000));
        assert_eq!(doc.queue.capacity().ram_bytes, Some(512 << 20));
    }

    #[test]
    fn bad_values_are_errors() {
        for bad in [
            "[queue.capacity]\nram = \"8Q\"\n",
            "[queue.capacity]\ncpu = -1\n",
            "[queue.capacity]\ndisk = 1\n",
            "[queue]\nbackfill = 1\n",
            "[queue.slices]\nnightly = \"x.slice\"\n",
            "[pools.a]\nslots = 1\nflavour = 2\n",
            "[pools.a]\nlegacy_prefix = \"a\"\n",
        ] {
            assert!(toml::from_str::<Doc>(bad).is_err(), "accepted: {bad}");
        }
    }

    #[test]
    fn other_units_queue_keys_are_kept_untyped() {
        let text = "[queue]\nfreezer_selftest_slice = \"selftest.slice\"\nbackfill = false\n";
        let doc: Doc = toml::from_str(text).unwrap();
        assert!(!doc.queue.backfill());
        assert_eq!(
            doc.queue
                .0
                .get("freezer_selftest_slice")
                .and_then(|v| v.as_str()),
            Some("selftest.slice")
        );
        assert!(doc.queue.0.get("backfill").is_none(), "typed keys move out");
        let back: Doc = toml::from_str(&toml::to_string(&doc).unwrap()).unwrap();
        assert_eq!(back, doc);
    }

    #[test]
    fn a_typo_key_is_refused_naming_the_closest_typed_key() {
        for (typo, closest) in [
            ("polcy", "policy"),
            ("backfil", "backfill"),
            ("max_wiat", "max_wait"),
        ] {
            let err = toml::from_str::<Doc>(&format!("[queue]\n{typo} = 1\n")).unwrap_err();
            let err = err.to_string();
            assert!(
                err.contains(&format!("`{typo}`")) && err.contains(&format!("`{closest}`")),
                "{err}"
            );
        }
        for untyped in UNTYPED_QUEUE_KEYS {
            let doc: Doc = toml::from_str(&format!("[queue]\n{untyped} = \"x\"\n")).unwrap();
            assert!(doc.queue.0.contains_key(untyped));
        }
    }

    #[test]
    fn scheduling_keys_parse_and_round_trip() {
        let text = r#"
[queue]
policy = "wspt"
backfill = "easy"
unknown_estimate = "45m"
reserve_depth = 2

[queue.max_wait]
batch = "12h"

[queue.class.batch]
cpu_weight = "idle"
cpu_quota_from_needs = false

[queue.default_needs]
batch = "cpu=1,ram=2G"

[queue.supersede]
mode = "report"
"#;
        let doc: Doc = toml::from_str(text).unwrap();
        assert_eq!(doc.queue.policy(), QueuePolicyName::Wspt);
        assert_eq!(doc.queue.backfill_mode(), BackfillMode::Easy);
        assert!(doc.queue.backfill());
        assert_eq!(doc.queue.unknown_estimate(), Duration::from_secs(45 * 60));
        assert_eq!(doc.queue.reserve_depth(), 2);
        assert_eq!(
            doc.queue.max_wait(QueueClass::Batch),
            Some(Duration::from_secs(12 * 3600))
        );
        assert_eq!(doc.queue.max_wait(QueueClass::Ci), None);
        assert_eq!(doc.queue.class_weight(QueueClass::Ci), 2);
        assert!(
            !doc.queue
                .class_settings(QueueClass::Batch)
                .unwrap()
                .cpu_quota_from_needs
        );
        assert_eq!(
            doc.queue.default_needs(QueueClass::Batch),
            Some(
                &ResourceNeeds::new()
                    .with_cpu_millis(1000)
                    .with_ram_bytes(2 << 30)
            )
        );
        let back: Doc = toml::from_str(&toml::to_string(&doc).unwrap()).unwrap();
        assert_eq!(back, doc);
        for (text, mode) in [
            ("backfill = true", BackfillMode::Conservative),
            ("backfill = false", BackfillMode::Off),
            ("backfill = \"off\"", BackfillMode::Off),
        ] {
            let doc: Doc = toml::from_str(&format!("[queue]\n{text}\n")).unwrap();
            assert_eq!(doc.queue.backfill_mode(), mode, "{text}");
        }
    }

    #[test]
    fn queue_keys_name_every_typed_key() {
        let settings = QueueSettings {
            capacity: CapacityConfig::new()
                .with_cpu_millis(1_000)
                .with_ram_bytes(1 << 30)
                .with_gpu(1),
            slices: SlicesConfig::new().with_slice(QueueClass::Ci, "ci.slice"),
            ..QueueSettings::default()
        };
        let toml::Value::Table(table) = toml::Value::try_from(&settings).unwrap() else {
            panic!("settings serialize as a table");
        };
        let mut keys: Vec<&str> = table.keys().map(String::as_str).collect();
        keys.sort_unstable();
        let mut expected = QUEUE_KEYS.to_vec();
        expected.sort_unstable();
        assert_eq!(keys, expected);
    }

    #[test]
    fn admission_gates_ram_by_default_and_a_class_overrides_either_way() {
        use crate::config::broker::policy::AdmissionOverride;
        let doc: Doc = toml::from_str("").unwrap();
        assert_eq!(doc.queue.admission(), AdmissionConfig::new());
        for class in [QueueClass::Interactive, QueueClass::Ci, QueueClass::Batch] {
            let gates = doc.queue.admission_for(class);
            assert!(!gates.cpu, "{class} gated on cpu by default");
            assert!(gates.ram, "{class} not gated on ram by default (P14)");
        }
        let text = r#"
[queue.admission]
cpu = true
ram = false

[queue.class.batch.admission]
cpu = false
ram = true

[queue.class.ci]
cpu_weight = 200
"#;
        let doc: Doc = toml::from_str(text).unwrap();
        let base = AdmissionConfig::new().with_cpu(true).with_ram(false);
        assert_eq!(doc.queue.admission(), base);
        assert_eq!(
            doc.queue.admission_for(QueueClass::Batch),
            AdmissionConfig::new().with_ram(true),
            "the class override turns cpu off and ram on"
        );
        assert_eq!(
            doc.queue.admission_for(QueueClass::Ci),
            base,
            "a class table without an override inherits"
        );
        assert_eq!(doc.queue.admission_for(QueueClass::Interactive), base);
        assert_eq!(
            doc.queue
                .class_settings(QueueClass::Batch)
                .unwrap()
                .admission,
            AdmissionOverride::new().with_cpu(false).with_ram(true)
        );
        let back: Doc = toml::from_str(&toml::to_string(&doc).unwrap()).unwrap();
        assert_eq!(back, doc);
        for bad in [
            "[queue.admission]
gpu = true
",
            "[queue.admission]
pools = false
",
            "[queue.class.ci.admission]
pool = true
",
        ] {
            assert!(toml::from_str::<Doc>(bad).is_err(), "accepted: {bad}");
        }
    }

    #[test]
    fn slice_for_maps_each_class() {
        let mut cfg = BrokerConfig::default();
        assert_eq!(slice_for(&cfg, QueueClass::Ci), None);
        cfg.queue = QueueConfig::new().with_slices(
            SlicesConfig::new()
                .with_slice(QueueClass::Ci, "ci.slice")
                .with_slice(QueueClass::Interactive, "user.slice"),
        );
        assert_eq!(slice_for(&cfg, QueueClass::Ci).as_deref(), Some("ci.slice"));
        assert_eq!(
            slice_for(&cfg, QueueClass::Interactive).as_deref(),
            Some("user.slice")
        );
        assert_eq!(slice_for(&cfg, QueueClass::Batch), None);
    }

    #[test]
    fn legacy_dir_expands_variables() {
        let env = |name: &str| (name == "RUN").then(|| "/run/user/1".to_string());
        assert_eq!(
            expand_vars("${RUN}/heavy", env).unwrap(),
            "/run/user/1/heavy"
        );
        assert_eq!(
            expand_vars("${MISSING:-/tmp}/heavy", env).unwrap(),
            "/tmp/heavy"
        );
        let err = expand_vars("${MISSING}/heavy", env).unwrap_err();
        assert!(err.contains("${MISSING} is not set"), "{err}");
        assert!(expand_vars("${RUN/heavy", env).is_err());
        assert_eq!(PoolConfig::new(1).legacy_dir().unwrap(), None);
    }
}
