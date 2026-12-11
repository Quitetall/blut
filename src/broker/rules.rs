// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Ambient admission rules from `[[rules]]` in broker.toml (#139): a host
//! reading (free RAM, load, free disk, a resident GPU process, or a number a
//! site command prints) compared against a configured limit. A rule whose
//! reading is on the wrong side of its limit holds a node back, and the hold
//! names the rule, the reading and the limit (docs/GENERAL_RUNNER.md, Rules).
//!
//! - [`Metric`] names a reading. [`Readings`] supplies them: [`LiveReadings`]
//!   reads the host and reuses each value for a poll interval;
//!   [`FixedReadings`] reads a JSON file (`$BLUT_ADMISSION_READINGS`, or
//!   `blut queue rules --readings FILE`).
//! - A [`Rule`] compares one metric against a [`Limit`] (absolute, or per
//!   CPU), raised by [`Credit`]s. Unreadable values follow the rule's
//!   `on_missing` and `on_error` policies, both `hold` by default.
//! - [`explain`] checks every rule; [`evaluate`] gives the holds for one queue
//!   class.
//! - [`admission`] is the host-admission layer `rules` the executor polls.
//!
//! The engine ships generic metrics only. Site specifics (thresholds, which
//! work to credit) are `broker.toml` values.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use blut_types::admission::{HoldKind, HoldReason, QueueClass};
use serde::ser::SerializeMap as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::config::broker::BrokerConfig;
use crate::error::{Result, TrainError};

use super::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};

/// The environment variable naming a readings file. When it is set, the
/// rules layer reads that file (again on every poll) instead of the host.
pub const READINGS_ENV: &str = "BLUT_ADMISSION_READINGS";

/// How often the executor re-checks a held node against the rules, and how
/// long a live reading is reused.
pub const POLL_INTERVAL: Duration = Duration::from_secs(5);

/// The reading key of the CPU count, which `per_core` limits multiply by.
pub const CPU_COUNT_KEY: &str = "cpu_count";

const DEFAULT_COMMAND_TIMEOUT_SECS: u64 = 10;

// ── readings ───────────────────────────────────────────────────────────

/// One host reading.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum Reading {
    /// The value.
    Value(f64),
    /// The reading does not exist here: no such tool, path or platform
    /// support. Rules apply their `on_missing` policy.
    Missing(String),
    /// The reading exists but could not be taken. Rules apply their
    /// `on_error` policy.
    Error(String),
}

impl Reading {
    /// A missing reading, and why.
    pub fn missing(why: impl Into<String>) -> Self {
        Reading::Missing(why.into())
    }

    /// A failed reading, and why.
    pub fn error(why: impl Into<String>) -> Self {
        Reading::Error(why.into())
    }

    /// The value, when there is one.
    pub fn value(&self) -> Option<f64> {
        match self {
            Reading::Value(v) => Some(*v),
            _ => None,
        }
    }

    /// A non-finite value is an error: no comparison with it means anything.
    fn finite(self) -> Self {
        match self {
            Reading::Value(v) if !v.is_finite() => Reading::error(format!("{v} is not a number")),
            other => other,
        }
    }
}

/// The readings-file form: a number, `{"missing": why}` or `{"error": why}`.
impl Serialize for Reading {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        let (kind, why) = match self {
            Reading::Value(v) => return s.serialize_f64(*v),
            Reading::Missing(why) => ("missing", why),
            Reading::Error(why) => ("error", why),
        };
        let mut map = s.serialize_map(Some(1))?;
        map.serialize_entry(kind, why)?;
        map.end()
    }
}

/// What a rule reads.
///
/// In TOML a metric without parameters is a string (`metric = "load1"`); one
/// with parameters is a table (`metric = { disk_free_gib = { path = "/srv" }
/// }`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Metric {
    /// Free RAM (`MemAvailable`, the source `ResourceSnapshot` reads), GiB.
    /// Missing off Linux.
    RamAvailableGib,
    /// The one-minute load average. Missing off Linux.
    Load1,
    /// The one-minute load average divided by the CPU count.
    Load1PerCore,
    /// Free space for unprivileged users on the filesystem holding `path`,
    /// GiB. Missing when `path` does not exist, and off Unix.
    DiskFreeGib {
        /// A path on the filesystem to read.
        path: PathBuf,
    },
    /// GPU memory held by the largest single compute process, MiB, from
    /// nvidia-smi's compute-apps query. Missing when nvidia-smi is not
    /// installed; zero when no compute process runs.
    GpuLargestProcMib,
    /// GPU memory in use on the busiest device, MiB, from nvidia-smi.
    /// Missing when nvidia-smi is not installed.
    GpuUsedMib,
    /// The number a site-configured command prints: `argv` runs without a
    /// shell (give `sh -c` yourself), and its trimmed stdout must parse as a
    /// number. Not finishing within `timeout_secs` (default 10), a non-zero
    /// exit or other output is an error.
    Command {
        /// Program and arguments.
        argv: Vec<String>,
        /// Seconds the command may run before it is killed.
        #[serde(default = "default_command_timeout")]
        timeout_secs: u64,
    },
    /// Seconds the owner's graphical session has been idle (logind's
    /// `IdleSinceHint`), generic on systemd hosts. The live reader lands with
    /// S2a; until then it reads missing.
    SessionIdleSecs,
    /// Seconds the owner's session has been locked (logind's `LockedHint`).
    /// The live reader lands with S2a.
    SessionLockedSecs,
    /// Remote (SSH, remote desktop) sessions logind reports. The live reader
    /// lands with S2a.
    RemoteSessions,
    /// A pressure stall reading of the kernel (PSI): `resource` (`cpu`,
    /// `memory` or `io`), `kind` (`some` or `full`) and `window` (`avg10`,
    /// `avg60` or `avg300`) of `cgroup` (`/` for the whole host), percent.
    /// The live reader lands with S2a.
    Psi {
        /// The cgroup, relative to the cgroup root; `/` is the whole host.
        #[serde(default = "default_psi_cgroup")]
        cgroup: String,
        /// What stalls.
        resource: PsiResource,
        /// Some or all tasks stalled.
        #[serde(default)]
        kind: PsiKind,
        /// The averaging window.
        #[serde(default)]
        window: PsiWindow,
    },
}

fn default_command_timeout() -> u64 {
    DEFAULT_COMMAND_TIMEOUT_SECS
}

fn default_psi_cgroup() -> String {
    "/".to_string()
}

/// The resource of a [`Metric::Psi`] reading.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PsiResource {
    /// CPU.
    Cpu,
    /// Memory.
    Memory,
    /// IO.
    Io,
}

impl PsiResource {
    /// The lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            PsiResource::Cpu => "cpu",
            PsiResource::Memory => "memory",
            PsiResource::Io => "io",
        }
    }
}

/// Which line of a PSI file: some tasks stalled, or all of them.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PsiKind {
    /// At least one task stalled.
    #[default]
    Some,
    /// Every non-idle task stalled.
    Full,
}

impl PsiKind {
    /// The lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            PsiKind::Some => "some",
            PsiKind::Full => "full",
        }
    }
}

/// The averaging window of a PSI reading.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PsiWindow {
    /// Ten seconds.
    #[default]
    Avg10,
    /// One minute.
    Avg60,
    /// Five minutes.
    Avg300,
}

impl PsiWindow {
    /// The name as the kernel writes it.
    pub fn as_str(self) -> &'static str {
        match self {
            PsiWindow::Avg10 => "avg10",
            PsiWindow::Avg60 => "avg60",
            PsiWindow::Avg300 => "avg300",
        }
    }
}

/// Which nodes a rule applies to by what they need (`needs = "gpu"` or
/// `"cpu-only"`); unset applies to every node. Package S2a evaluates it.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuleNeeds {
    /// Nodes that need a GPU.
    Gpu,
    /// Nodes that need no GPU.
    CpuOnly,
}

/// What a live reading of a metric this build cannot read yet says.
const LIVE_READER_LATER: &str = "live reader lands with S2a";

impl Metric {
    /// A `disk_free_gib` metric for `path`.
    pub fn disk_free_gib(path: impl Into<PathBuf>) -> Self {
        Metric::DiskFreeGib { path: path.into() }
    }

    /// A `command` metric.
    pub fn command(argv: Vec<String>, timeout_secs: u64) -> Self {
        Metric::Command { argv, timeout_secs }
    }

    /// A `psi` metric of `cgroup` (`/` for the whole host).
    pub fn psi(
        cgroup: impl Into<String>,
        resource: PsiResource,
        kind: PsiKind,
        window: PsiWindow,
    ) -> Self {
        Metric::Psi {
            cgroup: cgroup.into(),
            resource,
            kind,
            window,
        }
    }

    /// The key of this reading in a readings file and in `--json` output:
    /// the metric's name, then `:<path>` for `disk_free_gib` and `:<argv
    /// joined by spaces>` for `command` and
    /// `:<cgroup>:<resource>:<kind>:<window>` for `psi`.
    pub fn key(&self) -> String {
        match self {
            Metric::DiskFreeGib { path } => format!("disk_free_gib:{}", path.display()),
            Metric::Command { argv, .. } => format!("command:{}", argv.join(" ")),
            Metric::Psi {
                cgroup,
                resource,
                kind,
                window,
            } => format!(
                "psi:{cgroup}:{}:{}:{}",
                resource.as_str(),
                kind.as_str(),
                window.as_str()
            ),
            other => other.name().to_string(),
        }
    }

    /// The metric's name (`load1`, `disk_free_gib`, `command`, ...).
    pub fn name(&self) -> &'static str {
        match self {
            Metric::RamAvailableGib => "ram_available_gib",
            Metric::Load1 => "load1",
            Metric::Load1PerCore => "load1_per_core",
            Metric::DiskFreeGib { .. } => "disk_free_gib",
            Metric::GpuLargestProcMib => "gpu_largest_proc_mib",
            Metric::GpuUsedMib => "gpu_used_mib",
            Metric::Command { .. } => "command",
            Metric::SessionIdleSecs => "session_idle_secs",
            Metric::SessionLockedSecs => "session_locked_secs",
            Metric::RemoteSessions => "remote_sessions",
            Metric::Psi { .. } => "psi",
        }
    }

    /// A short label for tables: the key, except that a command is just
    /// `command`.
    pub fn label(&self) -> String {
        match self {
            Metric::Command { .. } => "command".to_string(),
            other => other.key(),
        }
    }

    /// The unit printed after a value.
    pub fn unit(&self) -> &'static str {
        match self {
            Metric::RamAvailableGib | Metric::DiskFreeGib { .. } => "GiB",
            Metric::GpuLargestProcMib | Metric::GpuUsedMib => "MiB",
            Metric::SessionIdleSecs | Metric::SessionLockedSecs => "s",
            Metric::Psi { .. } => "%",
            Metric::Load1
            | Metric::Load1PerCore
            | Metric::Command { .. }
            | Metric::RemoteSessions => "",
        }
    }

    /// The metric with its parameters, for listings.
    pub(crate) fn describe(&self) -> String {
        match self {
            Metric::Command { argv, timeout_secs } => {
                format!("command {} (timeout {timeout_secs}s)", quote_argv(argv))
            }
            other => other.key(),
        }
    }
}

/// The comparison a reading must pass against the limit for the rule to
/// admit. In TOML: `"<="`, `"<"`, `">="` or `">"`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cmp {
    /// The reading is at most the limit.
    #[serde(rename = "<=")]
    Le,
    /// The reading is below the limit.
    #[serde(rename = "<")]
    Lt,
    /// The reading is at least the limit.
    #[serde(rename = ">=")]
    Ge,
    /// The reading is above the limit.
    #[serde(rename = ">")]
    Gt,
}

impl Cmp {
    /// The operator as written.
    pub fn as_str(self) -> &'static str {
        match self {
            Cmp::Le => "<=",
            Cmp::Lt => "<",
            Cmp::Ge => ">=",
            Cmp::Gt => ">",
        }
    }

    /// Whether `reading` passes against `limit`.
    pub fn admits(self, reading: f64, limit: f64) -> bool {
        match self {
            Cmp::Le => reading <= limit,
            Cmp::Lt => reading < limit,
            Cmp::Ge => reading >= limit,
            Cmp::Gt => reading > limit,
        }
    }
}

impl fmt::Display for Cmp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A rule's base limit. In TOML: a number (`limit = 12`), or `limit = {
/// per_core = 3.0 }`, which multiplies by the CPU count.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Limit {
    /// This number.
    Value(f64),
    /// This number times the CPU count.
    PerCore(f64),
}

impl Serialize for Limit {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self {
            Limit::Value(v) => s.serialize_f64(*v),
            Limit::PerCore(v) => {
                let mut map = s.serialize_map(Some(1))?;
                map.serialize_entry("per_core", v)?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for Limit {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct LimitVisitor;

        impl<'de> serde::de::Visitor<'de> for LimitVisitor {
            type Value = Limit;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a number or { per_core = <number> }")
            }

            fn visit_f64<E: serde::de::Error>(self, v: f64) -> std::result::Result<Limit, E> {
                Ok(Limit::Value(v))
            }

            fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<Limit, E> {
                Ok(Limit::Value(v as f64))
            }

            fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<Limit, E> {
                Ok(Limit::Value(v as f64))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Limit, A::Error> {
                use serde::de::Error as _;
                let mut per_core = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key != "per_core" {
                        return Err(A::Error::unknown_field(&key, &["per_core"]));
                    }
                    per_core = Some(map.next_value::<f64>()?);
                }
                per_core
                    .map(Limit::PerCore)
                    .ok_or_else(|| A::Error::missing_field("per_core"))
            }
        }

        d.deserialize_any(LimitVisitor)
    }
}

/// What a rule does when its reading (or the CPU count of a `per_core`
/// limit) cannot be taken.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnUnreadable {
    /// Hold the node (the default: an unknown reading is not a safe one).
    #[default]
    Hold,
    /// Admit as if the rule passed.
    Admit,
}

impl OnUnreadable {
    fn as_str(self) -> &'static str {
        match self {
            OnUnreadable::Hold => "hold",
            OnUnreadable::Admit => "admit",
        }
    }
}

/// What a credit does when its reading cannot be taken.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OnUnknown {
    /// Hold the node (the default).
    #[default]
    Hold,
    /// Count the credit as zero.
    Zero,
}

impl OnUnknown {
    fn as_str(self) -> &'static str {
        match self {
            OnUnknown::Hold => "hold",
            OnUnknown::Zero => "zero",
        }
    }
}

/// A term added to a rule's limit: `scale` times another reading. For
/// example, credit each running job of your own with its CPU share, so that
/// a load limit measures everything else on the host.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Credit {
    /// The reading.
    pub metric: Metric,
    /// What one unit of the reading adds to the limit (default 1).
    #[serde(default = "default_scale")]
    pub scale: f64,
    /// What an unreadable credit does (default `hold`).
    #[serde(default)]
    pub on_unknown: OnUnknown,
}

fn default_scale() -> f64 {
    1.0
}

impl Credit {
    /// `scale` times `metric`, holding when it is unreadable.
    pub fn new(metric: Metric, scale: f64) -> Self {
        Self {
            metric,
            scale,
            on_unknown: OnUnknown::default(),
        }
    }

    /// Set what an unreadable credit does.
    pub fn with_on_unknown(mut self, on_unknown: OnUnknown) -> Self {
        self.on_unknown = on_unknown;
        self
    }

    /// `scale x metric (on_unknown = ...)`, for listings.
    pub(crate) fn describe(&self) -> String {
        format!(
            "{} x {} (on_unknown = {})",
            fmt_num(self.scale),
            self.metric.describe(),
            self.on_unknown.as_str()
        )
    }
}

/// One `[[rules]]` entry: admit while `metric cmp limit` holds, where the
/// limit is the base [`Limit`] plus every [`Credit`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Rule {
    /// The name holds report.
    pub name: String,
    /// What it reads.
    pub metric: Metric,
    /// The comparison that admits.
    pub cmp: Cmp,
    /// The base limit.
    pub limit: Limit,
    /// Terms added to the limit.
    pub credits: Vec<Credit>,
    /// Why the rule exists, shown with each hold.
    pub reason: Option<String>,
    /// The queue classes it applies to; empty means all.
    pub classes: Vec<QueueClass>,
    /// What a missing reading does (default `hold`).
    pub on_missing: OnUnreadable,
    /// What a failed reading does (default `hold`).
    pub on_error: OnUnreadable,
    /// The nodes it applies to by what they need; `None` is every node.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub needs: Option<RuleNeeds>,
}

impl Rule {
    /// A rule for every class, without credits or reason, that holds on an
    /// unreadable value.
    pub fn new(name: impl Into<String>, metric: Metric, cmp: Cmp, limit: Limit) -> Self {
        Self {
            name: name.into(),
            metric,
            cmp,
            limit,
            credits: Vec::new(),
            reason: None,
            classes: Vec::new(),
            on_missing: OnUnreadable::default(),
            on_error: OnUnreadable::default(),
            needs: None,
        }
    }

    /// Apply only to nodes that need (or do not need) a GPU.
    pub fn with_needs(mut self, needs: Option<RuleNeeds>) -> Self {
        self.needs = needs;
        self
    }

    /// Add a credit.
    pub fn with_credit(mut self, credit: Credit) -> Self {
        self.credits.push(credit);
        self
    }

    /// Set the reason.
    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }

    /// Apply only to these classes.
    pub fn with_classes(mut self, classes: Vec<QueueClass>) -> Self {
        self.classes = classes;
        self
    }

    /// Set what a missing reading does.
    pub fn with_on_missing(mut self, on_missing: OnUnreadable) -> Self {
        self.on_missing = on_missing;
        self
    }

    /// Set what a failed reading does.
    pub fn with_on_error(mut self, on_error: OnUnreadable) -> Self {
        self.on_error = on_error;
        self
    }

    /// Whether the rule applies to `class`.
    pub fn applies_to(&self, class: QueueClass) -> bool {
        self.classes.is_empty() || self.classes.contains(&class)
    }

    /// Check what the TOML types cannot: finite numbers, a non-empty command
    /// and a timeout of at least a second.
    pub(crate) fn validate(&self) -> std::result::Result<(), String> {
        let (Limit::Value(base) | Limit::PerCore(base)) = self.limit;
        if !base.is_finite() {
            return Err(format!("limit {base} is not a number"));
        }
        validate_metric(&self.metric)?;
        for credit in &self.credits {
            if !credit.scale.is_finite() {
                return Err(format!("credit scale {} is not a number", credit.scale));
            }
            validate_metric(&credit.metric).map_err(|e| format!("credit: {e}"))?;
        }
        Ok(())
    }

    /// The limit as listings print it: `>= 12GiB`, `<= 3 per cpu`.
    pub(crate) fn describe_limit(&self) -> String {
        let unit = self.metric.unit();
        match self.limit {
            Limit::Value(v) => format!("{} {}{unit}", self.cmp, fmt_num(v)),
            Limit::PerCore(v) => format!("{} {}{unit} per cpu", self.cmp, fmt_num(v)),
        }
    }

    /// The policies as listings print them.
    pub(crate) fn describe_policies(&self) -> String {
        format!(
            "on_missing = {}, on_error = {}",
            self.on_missing.as_str(),
            self.on_error.as_str()
        )
    }
}

fn validate_metric(metric: &Metric) -> std::result::Result<(), String> {
    if let Metric::Command { argv, timeout_secs } = metric {
        if argv.is_empty() {
            return Err("command metric needs a non-empty argv".into());
        }
        if *timeout_secs == 0 {
            return Err("command metric needs timeout_secs of at least 1".into());
        }
    }
    Ok(())
}

/// A source of readings.
pub trait Readings: Send + Sync {
    /// The current value of `metric`.
    fn read(&self, metric: &Metric) -> Reading;

    /// The CPU count, which `per_core` limits multiply by.
    fn cpu_count(&self) -> Reading;
}

/// `load / cpus` from two readings.
fn per_core(load: Reading, cpus: Reading) -> Reading {
    match (load, cpus) {
        (Reading::Value(load), Reading::Value(cpus)) if cpus > 0.0 => Reading::Value(load / cpus),
        (Reading::Value(_), Reading::Value(cpus)) => {
            Reading::error(format!("cpu count {cpus} is not positive"))
        }
        (Reading::Value(_), other) | (other, _) => other,
    }
}

/// Readings taken from the host, each reused for a time to live, so that a
/// waiting node's poll does not run nvidia-smi or a site command every time.
#[derive(Debug)]
pub struct LiveReadings {
    ttl: Duration,
    cache: Mutex<HashMap<String, (Instant, Reading)>>,
}

impl LiveReadings {
    /// Live readings, each reused for `ttl` (zero reads every time).
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            cache: Mutex::new(HashMap::new()),
        }
    }

    /// The cached reading for `key`, or a fresh one. The cache stays locked
    /// while reading, so concurrent polls share one probe.
    fn cached(&self, key: String, read: impl FnOnce() -> Reading) -> Reading {
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, reading)) = cache.get(&key)
            && at.elapsed() < self.ttl
        {
            return reading.clone();
        }
        let reading = read();
        cache.insert(key, (Instant::now(), reading.clone()));
        reading
    }
}

impl Readings for LiveReadings {
    fn read(&self, metric: &Metric) -> Reading {
        match metric {
            Metric::RamAvailableGib => self.cached(metric.key(), super::probe::mem_available_gib),
            Metric::Load1 => self.cached(metric.key(), super::probe::load1),
            Metric::Load1PerCore => per_core(self.read(&Metric::Load1), self.cpu_count()),
            Metric::DiskFreeGib { path } => {
                self.cached(metric.key(), || super::probe::disk_free_gib(path))
            }
            Metric::GpuLargestProcMib => {
                self.cached(metric.key(), super::gpu::largest_compute_app_mib)
            }
            Metric::GpuUsedMib => self.cached(metric.key(), super::gpu::gpu_used_mib),
            Metric::Command { argv, timeout_secs } => self.cached(metric.key(), || {
                read_command(argv, Duration::from_secs(*timeout_secs))
            }),
            Metric::SessionIdleSecs
            | Metric::SessionLockedSecs
            | Metric::RemoteSessions
            | Metric::Psi { .. } => Reading::missing(LIVE_READER_LATER),
        }
    }

    fn cpu_count(&self) -> Reading {
        self.cached(CPU_COUNT_KEY.to_string(), super::probe::cpu_count)
    }
}

/// Readings from a JSON object of reading key ([`Metric::key`], or
/// [`CPU_COUNT_KEY`]) to a number, `{"missing": why}` or `{"error": why}`. A
/// key the object lacks reads as missing, except that `load1_per_core` is
/// derived from `load1` and `cpu_count` when absent.
#[derive(Debug, Clone, Default)]
pub struct FixedReadings {
    values: BTreeMap<String, Reading>,
}

impl FixedReadings {
    /// Readings from a map of key to reading.
    pub fn new(values: BTreeMap<String, Reading>) -> Self {
        Self { values }
    }

    /// Parse the JSON form.
    pub fn from_json(text: &str) -> Result<Self> {
        let object: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(text).map_err(|e| TrainError::other(format!("readings: {e}")))?;
        let mut values = BTreeMap::new();
        for (key, value) in object {
            let reading = reading_from_json(&value).ok_or_else(|| {
                TrainError::other(format!(
                    "readings: `{key}` must be a number, {{\"missing\": why}} or {{\"error\": why}}"
                ))
            })?;
            values.insert(key, reading);
        }
        Ok(Self { values })
    }

    /// Read and parse a readings file.
    pub fn from_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|source| TrainError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_json(&text).map_err(|e| TrainError::other(format!("{}: {e}", path.display())))
    }

    fn get(&self, key: &str) -> Option<Reading> {
        self.values.get(key).cloned()
    }
}

fn reading_from_json(value: &serde_json::Value) -> Option<Reading> {
    if let Some(v) = value.as_f64() {
        return Some(Reading::Value(v));
    }
    let object = value.as_object()?;
    if object.len() != 1 {
        return None;
    }
    let (kind, why) = object.iter().next()?;
    let why = why.as_str()?.to_string();
    match kind.as_str() {
        "missing" => Some(Reading::Missing(why)),
        "error" => Some(Reading::Error(why)),
        _ => None,
    }
}

impl Readings for FixedReadings {
    fn read(&self, metric: &Metric) -> Reading {
        let key = metric.key();
        if let Some(reading) = self.get(&key) {
            return reading;
        }
        match metric {
            Metric::Load1PerCore => per_core(self.read(&Metric::Load1), self.cpu_count()),
            _ => Reading::missing(format!("no `{key}` in the readings")),
        }
    }

    fn cpu_count(&self) -> Reading {
        self.get(CPU_COUNT_KEY)
            .unwrap_or_else(|| Reading::missing(format!("no `{CPU_COUNT_KEY}` in the readings")))
    }
}

/// Every reading fails with the same message (an unreadable readings file).
struct Unreadable(String);

impl Readings for Unreadable {
    fn read(&self, _: &Metric) -> Reading {
        Reading::error(self.0.clone())
    }

    fn cpu_count(&self) -> Reading {
        Reading::error(self.0.clone())
    }
}

/// Remembers every reading it passes on, for the report.
struct Recorder<'a> {
    inner: &'a dyn Readings,
    seen: Mutex<BTreeMap<String, Reading>>,
}

impl Recorder<'_> {
    fn note(&self, key: String, reading: &Reading) {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, reading.clone());
    }
}

impl Readings for Recorder<'_> {
    fn read(&self, metric: &Metric) -> Reading {
        let reading = self.inner.read(metric);
        self.note(metric.key(), &reading);
        reading
    }

    fn cpu_count(&self) -> Reading {
        let reading = self.inner.cpu_count();
        self.note(CPU_COUNT_KEY.to_string(), &reading);
        reading
    }
}

// ── commands ───────────────────────────────────────────────────────────

/// Run `cmd` with stdin closed and return its stdout. `Err` is the reading
/// to report instead: missing when the program does not exist; an error
/// when it cannot start, exits non-zero, is still running after `timeout`
/// (it is then killed), or its output stays open after it exits.
pub(crate) fn run_for_stdout(
    cmd: &mut Command,
    timeout: Duration,
) -> std::result::Result<String, Reading> {
    let program = cmd.get_program().to_string_lossy().into_owned();
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Reading::missing(format!("{program}: not found")));
        }
        Err(e) => return Err(Reading::error(format!("{program}: {e}"))),
    };
    let stdout = drain(child.stdout.take());
    let stderr = drain(child.stderr.take());
    let deadline = Instant::now() + timeout;
    let mut step = Duration::from_millis(2);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Reading::error(format!(
                    "{program}: timed out after {}",
                    fmt_duration(timeout)
                )));
            }
            Ok(None) => {
                std::thread::sleep(step.min(deadline.saturating_duration_since(Instant::now())));
                step = (step * 2).min(Duration::from_millis(50));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Reading::error(format!("{program}: {e}")));
            }
        }
    };
    if !status.success() {
        let stderr = stderr
            .recv_timeout(Duration::from_millis(100))
            .unwrap_or_default();
        let stderr = String::from_utf8_lossy(&stderr);
        let tail = match stderr.lines().map(str::trim).find(|l| !l.is_empty()) {
            Some(line) => format!(": {}", clip(line, 160)),
            None => String::new(),
        };
        return Err(Reading::error(format!("{program}: {status}{tail}")));
    }
    let grace = deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(100));
    match stdout.recv_timeout(grace) {
        Ok(bytes) => Ok(String::from_utf8_lossy(&bytes).into_owned()),
        Err(_) => Err(Reading::error(format!(
            "{program}: its output stayed open after it exited"
        ))),
    }
}

/// Read a pipe to its end on a helper thread; the bytes arrive on the
/// channel. A pipe a grandchild keeps open never arrives, and the caller
/// stops waiting at its deadline.
fn drain(pipe: Option<impl std::io::Read + Send + 'static>) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    match pipe {
        Some(mut pipe) => {
            std::thread::spawn(move || {
                let mut bytes = Vec::new();
                let _ = pipe.read_to_end(&mut bytes);
                let _ = tx.send(bytes);
            });
        }
        None => {
            let _ = tx.send(Vec::new());
        }
    }
    rx
}

/// A `command` metric: the number `argv` prints.
fn read_command(argv: &[String], timeout: Duration) -> Reading {
    let Some((program, args)) = argv.split_first() else {
        return Reading::error("command metric has an empty argv");
    };
    let mut cmd = Command::new(program);
    cmd.args(args);
    match run_for_stdout(&mut cmd, timeout) {
        Ok(out) => {
            let out = out.trim();
            match out.parse::<f64>() {
                Ok(v) if v.is_finite() => Reading::Value(v),
                _ => Reading::error(format!(
                    "{program}: printed `{}`, not a number",
                    clip(out, 80)
                )),
            }
        }
        Err(reading) => reading,
    }
}

// ── evaluation ─────────────────────────────────────────────────────────

/// What one rule concluded.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleVerdict {
    /// The rule admits.
    Admit,
    /// The rule holds the node.
    Hold,
    /// The rule does not apply to the class asked about.
    NotForClass,
}

impl RuleVerdict {
    fn as_str(self) -> &'static str {
        match self {
            RuleVerdict::Admit => "admit",
            RuleVerdict::Hold => "HOLD",
            RuleVerdict::NotForClass => "n/a",
        }
    }
}

/// One rule's reading, effective limit and verdict.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RuleCheck {
    /// The rule's name.
    pub rule: String,
    /// The reading key ([`Metric::key`]).
    pub metric: String,
    /// The metric's table label ([`Metric::label`]).
    pub label: String,
    /// The reading.
    pub reading: Reading,
    /// The comparison that admits.
    pub cmp: Cmp,
    /// The effective limit (base plus credits), when it could be computed.
    pub limit: Option<f64>,
    /// The unit of the reading and the limit.
    pub unit: String,
    /// The verdict.
    pub verdict: RuleVerdict,
    /// How the limit was computed, why a reading was unreadable, and which
    /// policy decided.
    pub note: Option<String>,
    /// The hold, when the verdict is [`RuleVerdict::Hold`].
    pub hold: Option<HoldReason>,
}

/// Every rule's check for one queue class, and the readings they used.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// The class checked.
    pub class: QueueClass,
    /// One check per rule, in configuration order.
    pub checks: Vec<RuleCheck>,
    /// Every reading taken, by key, in the readings-file form: save this
    /// object as a file and `--readings` replays it.
    pub readings: BTreeMap<String, Reading>,
}

impl Report {
    /// The holds of the rules that apply to the class.
    pub fn holds(&self) -> Vec<HoldReason> {
        self.checks
            .iter()
            .filter_map(|check| check.hold.clone())
            .collect()
    }

    /// Whether no applicable rule holds.
    pub fn admitted(&self) -> bool {
        self.checks.iter().all(|check| check.hold.is_none())
    }

    /// The `blut queue rules --explain` text: one row per rule (only the
    /// rules for the class unless `all`), then the verdict and each hold.
    pub fn render(&self, all: bool) -> String {
        let mut rows: Vec<[String; 6]> =
            vec![["RULE", "METRIC", "READING", "LIMIT", "VERDICT", "NOTE"].map(String::from)];
        for check in &self.checks {
            if !all && check.verdict == RuleVerdict::NotForClass {
                continue;
            }
            let reading = match &check.reading {
                Reading::Value(v) => format!("{}{}", fmt_num(*v), check.unit),
                Reading::Missing(_) => "missing".into(),
                Reading::Error(_) => "error".into(),
            };
            let limit = match check.limit {
                Some(limit) => format!("{} {}{}", check.cmp, fmt_num(limit), check.unit),
                None => format!("{} ?", check.cmp),
            };
            rows.push([
                check.rule.clone(),
                check.label.clone(),
                reading,
                limit,
                check.verdict.as_str().into(),
                check.note.clone().unwrap_or_default(),
            ]);
        }
        let mut out = String::new();
        if rows.len() == 1 {
            out.push_str(&format!("no rules for class {}\n", self.class));
        } else {
            let mut widths = [0usize; 5];
            for row in &rows {
                for (width, cell) in widths.iter_mut().zip(row) {
                    *width = (*width).max(cell.chars().count());
                }
            }
            for row in &rows {
                let mut line = String::new();
                for (cell, width) in row.iter().zip(widths) {
                    line.push_str(&format!("{cell:<width$}  "));
                }
                line.push_str(&row[5]);
                out.push_str(line.trim_end());
                out.push('\n');
            }
        }
        let holds = self.holds();
        if holds.is_empty() {
            out.push_str(&format!("verdict: admitted (class {})\n", self.class));
        } else {
            out.push_str(&format!("verdict: held (class {})\n", self.class));
            for hold in holds {
                out.push_str(&format!("  {hold}\n"));
            }
        }
        out
    }
}

/// Why an effective limit could not be computed, and which policy applies.
struct LimitProblem {
    why: String,
    policy: OnUnreadable,
}

/// The base limit plus every credit, and a note saying how it was computed
/// when that is more than a plain number.
fn effective_limit(
    rule: &Rule,
    readings: &dyn Readings,
) -> std::result::Result<(f64, Option<String>), LimitProblem> {
    let mut terms: Vec<String> = Vec::new();
    let mut notes: Vec<String> = Vec::new();
    let mut value = match rule.limit {
        Limit::Value(v) => {
            terms.push(fmt_num(v));
            v
        }
        Limit::PerCore(factor) => match readings.cpu_count().finite() {
            Reading::Value(cpus) => {
                terms.push(format!("{} cpus x {}", fmt_num(cpus), fmt_num(factor)));
                cpus * factor
            }
            Reading::Missing(why) => {
                return Err(LimitProblem {
                    why: format!("cpu count missing: {why}"),
                    policy: rule.on_missing,
                });
            }
            Reading::Error(why) => {
                return Err(LimitProblem {
                    why: format!("cpu count unreadable: {why}"),
                    policy: rule.on_error,
                });
            }
        },
    };
    for credit in &rule.credits {
        let label = credit.metric.label();
        match readings.read(&credit.metric).finite() {
            Reading::Value(v) => {
                terms.push(format!(
                    "{} x {} ({label})",
                    fmt_num(v),
                    fmt_num(credit.scale)
                ));
                value += v * credit.scale;
            }
            Reading::Missing(why) | Reading::Error(why) => match credit.on_unknown {
                OnUnknown::Zero => {
                    terms.push(format!("0 x {} ({label})", fmt_num(credit.scale)));
                    notes.push(format!("credit {label} unreadable, counted as 0: {why}"));
                }
                OnUnknown::Hold => {
                    return Err(LimitProblem {
                        why: format!("credit {label} unreadable: {why}"),
                        policy: OnUnreadable::Hold,
                    });
                }
            },
        }
    }
    if terms.len() > 1 || matches!(rule.limit, Limit::PerCore(_)) {
        notes.insert(
            0,
            format!("limit {} = {}", fmt_num(value), terms.join(" + ")),
        );
    }
    Ok((value, join_notes(notes.into_iter().map(Some))))
}

fn join_notes(parts: impl IntoIterator<Item = Option<String>>) -> Option<String> {
    let parts: Vec<String> = parts.into_iter().flatten().collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("; "))
    }
}

/// Check one rule for `class`.
fn check(rule: &Rule, readings: &dyn Readings, class: QueueClass) -> RuleCheck {
    let reading = readings.read(&rule.metric).finite();
    let unit = rule.metric.unit();
    let limit = effective_limit(rule, readings);
    let (limit_value, limit_note) = match &limit {
        Ok((value, note)) => (Some(*value), note.clone()),
        Err(_) => (None, None),
    };
    let mut out = RuleCheck {
        rule: rule.name.clone(),
        metric: rule.metric.key(),
        label: rule.metric.label(),
        reading: reading.clone(),
        cmp: rule.cmp,
        limit: limit_value,
        unit: unit.to_string(),
        verdict: RuleVerdict::Admit,
        note: limit_note.clone(),
        hold: None,
    };
    if !rule.applies_to(class) {
        let classes: Vec<&str> = rule.classes.iter().map(|c| c.as_str()).collect();
        out.verdict = RuleVerdict::NotForClass;
        out.note = join_notes([Some(format!("only for {}", classes.join(", "))), limit_note]);
        return out;
    }
    let hold = |current: Option<f64>, why: Option<String>| {
        let mut hold = HoldReason::new(rule.name.clone(), HoldKind::Ambient)
            .with_resource(rule.metric.key())
            .with_unit(unit);
        hold.cmp = rule.cmp.as_str().to_string();
        hold.current = current;
        hold.limit = limit_value;
        hold.reason = join_notes([why, rule.reason.clone()]);
        hold
    };
    let unreadable = |kind: &str, why: &str, policy: OnUnreadable, field: &str| {
        let note = join_notes([
            Some(format!("{kind}: {why}; {field} = {}", policy.as_str())),
            limit_note.clone(),
        ]);
        match policy {
            OnUnreadable::Admit => (RuleVerdict::Admit, note, None),
            OnUnreadable::Hold => (RuleVerdict::Hold, note, Some(hold(None, Some(why.into())))),
        }
    };
    let (verdict, note, held) = match (&reading, &limit) {
        (Reading::Missing(why), _) => unreadable("missing", why, rule.on_missing, "on_missing"),
        (Reading::Error(why), _) => unreadable("unreadable", why, rule.on_error, "on_error"),
        (Reading::Value(v), Err(problem)) => {
            let note = Some(format!("{}; {}", problem.why, problem.policy.as_str()));
            match problem.policy {
                OnUnreadable::Admit => (RuleVerdict::Admit, note, None),
                OnUnreadable::Hold => (
                    RuleVerdict::Hold,
                    note,
                    Some(hold(Some(*v), Some(problem.why.clone()))),
                ),
            }
        }
        (Reading::Value(v), Ok((limit, _))) => {
            if rule.cmp.admits(*v, *limit) {
                (RuleVerdict::Admit, limit_note.clone(), None)
            } else {
                (
                    RuleVerdict::Hold,
                    limit_note.clone(),
                    Some(hold(Some(*v), None)),
                )
            }
        }
    };
    out.verdict = verdict;
    out.note = note;
    out.hold = held;
    out
}

/// Check every rule against `readings` for `class`. Rules for other classes
/// are read too, and reported as [`RuleVerdict::NotForClass`].
pub fn explain(rules: &[Rule], readings: &dyn Readings, class: QueueClass) -> Report {
    let recorder = Recorder {
        inner: readings,
        seen: Mutex::new(BTreeMap::new()),
    };
    let checks = rules
        .iter()
        .map(|rule| check(rule, &recorder, class))
        .collect();
    Report {
        class,
        checks,
        readings: recorder
            .seen
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner),
    }
}

/// The holds the rules for `class` give; empty means admit. Rules for other
/// classes are not read.
pub fn evaluate(rules: &[Rule], readings: &dyn Readings, class: QueueClass) -> Vec<HoldReason> {
    rules
        .iter()
        .filter(|rule| rule.applies_to(class))
        .filter_map(|rule| check(rule, readings, class).hold)
        .collect()
}

// ── the admission layer ────────────────────────────────────────────────

/// Where the layer's readings come from.
#[derive(Debug)]
enum Source {
    Live(LiveReadings),
    /// A readings file, read again on every poll.
    File(PathBuf),
}

/// The `rules` host-admission layer: admits while no rule for the node's
/// class holds. It files nothing; a ledger layer after it sees its holds as
/// prior holds.
#[derive(Debug)]
struct RulesLayer {
    /// The rules, or why the configuration cannot be used.
    rules: std::result::Result<Vec<Rule>, String>,
    source: Source,
}

impl HostAdmission for RulesLayer {
    fn name(&self) -> &str {
        "rules"
    }

    fn try_admit(&self, q: &AdmissionQuery, _prior_holds: &[HoldReason]) -> HostVerdict {
        let rules = match &self.rules {
            Ok(rules) => rules,
            Err(message) => return HostVerdict::Refuse(message.clone()),
        };
        let holds = match &self.source {
            Source::Live(live) => evaluate(rules, live, q.class),
            Source::File(path) => match FixedReadings::from_file(path) {
                Ok(fixed) => evaluate(rules, &fixed, q.class),
                Err(e) => evaluate(rules, &Unreadable(e.to_string()), q.class),
            },
        };
        if holds.is_empty() {
            return HostVerdict::Admit(HostLease::new("rules"));
        }
        let now = unix_ms();
        HostVerdict::Hold(
            holds
                .into_iter()
                .map(|hold| match now {
                    Some(ms) => hold.with_observed_unix_ms(ms),
                    None => hold,
                })
                .collect(),
        )
    }

    fn poll_interval(&self) -> Duration {
        POLL_INTERVAL
    }
}

fn unix_ms() -> Option<u64> {
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    u64::try_from(since.as_millis()).ok()
}

/// The rules layer for this host, when `broker.toml` declares rules. It reads
/// the file `$BLUT_ADMISSION_READINGS` names when that is set, else the host.
pub fn admission(cfg: &BrokerConfig) -> Option<Arc<dyn HostAdmission>> {
    if cfg.rules.is_empty() {
        return None;
    }
    let rules = cfg.rules.checked().map(<[Rule]>::to_vec);
    let source = match std::env::var_os(READINGS_ENV) {
        Some(path) if !path.is_empty() => Source::File(PathBuf::from(path)),
        _ => Source::Live(LiveReadings::new(POLL_INTERVAL)),
    };
    Some(Arc::new(RulesLayer { rules, source }))
}

// ── formatting ─────────────────────────────────────────────────────────

/// A number as holds print it: integers without decimals, else at most two.
fn fmt_num(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.2}");
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s
        }
    }
}

fn fmt_duration(d: Duration) -> String {
    if d.subsec_millis() == 0 {
        format!("{}s", d.as_secs())
    } else {
        format!("{}ms", d.as_millis())
    }
}

fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max).collect();
        format!("{cut}...")
    }
}

/// `argv` as a shell would need it typed, for display.
fn quote_argv(argv: &[String]) -> String {
    argv.iter()
        .map(|arg| {
            let plain = !arg.is_empty()
                && arg
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_./=:,+%@".contains(c));
            if plain {
                arg.clone()
            } else {
                format!("'{}'", arg.replace('\'', r"'\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixed(pairs: &[(&str, Reading)]) -> FixedReadings {
        FixedReadings::new(
            pairs
                .iter()
                .map(|(key, reading)| (key.to_string(), reading.clone()))
                .collect(),
        )
    }

    fn gpu_rule() -> Rule {
        Rule::new(
            "gpu",
            Metric::GpuLargestProcMib,
            Cmp::Le,
            Limit::Value(6144.0),
        )
    }

    #[test]
    fn cmp_admits_on_the_right_side() {
        assert!(Cmp::Le.admits(1.0, 1.0));
        assert!(!Cmp::Lt.admits(1.0, 1.0));
        assert!(Cmp::Ge.admits(1.0, 1.0));
        assert!(!Cmp::Gt.admits(1.0, 1.0));
        assert!(Cmp::Gt.admits(2.0, 1.0));
    }

    #[test]
    fn a_value_over_the_limit_holds_with_the_rule_reading_and_limit() {
        let readings = fixed(&[("gpu_largest_proc_mib", Reading::Value(9800.0))]);
        let holds = evaluate(&[gpu_rule()], &readings, QueueClass::Ci);
        assert_eq!(holds.len(), 1);
        assert_eq!(
            holds[0].to_string(),
            "held by gpu: 9800MiB (limit <= 6144MiB)"
        );
        assert_eq!(holds[0].kind, HoldKind::Ambient);
        assert_eq!(holds[0].resource, "gpu_largest_proc_mib");
    }

    #[test]
    fn non_finite_values_are_errors() {
        let readings = fixed(&[("gpu_largest_proc_mib", Reading::Value(f64::NAN))]);
        let rule = gpu_rule().with_on_error(OnUnreadable::Admit);
        assert!(evaluate(std::slice::from_ref(&rule), &readings, QueueClass::Ci).is_empty());
        let rule = rule.with_on_error(OnUnreadable::Hold);
        let holds = evaluate(&[rule], &readings, QueueClass::Ci);
        assert!(holds[0].to_string().contains("unreadable"), "{}", holds[0]);
    }

    #[test]
    fn per_core_limits_multiply_and_credits_add() {
        let rule = Rule::new("load", Metric::Load1, Cmp::Le, Limit::PerCore(3.0))
            .with_credit(Credit::new(Metric::command(vec!["ci".into()], 5), 6.0));
        let readings = fixed(&[
            ("cpu_count", Reading::Value(4.0)),
            ("load1", Reading::Value(20.0)),
            ("command:ci", Reading::Value(2.0)),
        ]);
        let report = explain(std::slice::from_ref(&rule), &readings, QueueClass::Batch);
        assert_eq!(report.checks[0].limit, Some(24.0));
        assert!(report.admitted());
        assert_eq!(
            report.checks[0].note.as_deref(),
            Some("limit 24 = 4 cpus x 3 + 2 x 6 (command)")
        );
        assert_eq!(report.readings.len(), 3, "{:?}", report.readings);
    }

    #[test]
    fn an_unreadable_credit_holds_or_counts_zero() {
        let credit = Credit::new(Metric::command(vec!["ci".into()], 5), 6.0);
        let base = Rule::new("load", Metric::Load1, Cmp::Le, Limit::Value(12.0));
        let readings = fixed(&[
            ("load1", Reading::Value(13.0)),
            ("command:ci", Reading::error("timed out after 5s")),
        ]);
        let hold = base.clone().with_credit(credit.clone());
        let holds = evaluate(&[hold], &readings, QueueClass::Ci);
        assert_eq!(holds.len(), 1);
        assert_eq!(holds[0].current, Some(13.0));
        assert_eq!(holds[0].limit, None);
        assert!(
            holds[0].to_string().contains("credit command unreadable"),
            "{}",
            holds[0]
        );

        let zero = base.with_credit(credit.with_on_unknown(OnUnknown::Zero));
        let holds = evaluate(&[zero], &readings, QueueClass::Ci);
        assert_eq!(holds[0].limit, Some(12.0), "the credit counted as zero");
    }

    #[test]
    fn a_missing_cpu_count_applies_on_missing() {
        let rule = Rule::new("load", Metric::Load1, Cmp::Le, Limit::PerCore(3.0));
        let readings = fixed(&[("load1", Reading::Value(1.0))]);
        let holds = evaluate(std::slice::from_ref(&rule), &readings, QueueClass::Ci);
        assert_eq!(holds.len(), 1);
        let rule = rule.with_on_missing(OnUnreadable::Admit);
        assert!(evaluate(&[rule], &readings, QueueClass::Ci).is_empty());
    }

    #[test]
    fn load1_per_core_derives_from_load1_and_cpu_count() {
        let readings = fixed(&[
            ("load1", Reading::Value(8.0)),
            ("cpu_count", Reading::Value(4.0)),
        ]);
        assert_eq!(readings.read(&Metric::Load1PerCore), Reading::Value(2.0));
        let given = fixed(&[("load1_per_core", Reading::Value(0.5))]);
        assert_eq!(given.read(&Metric::Load1PerCore), Reading::Value(0.5));
        assert!(matches!(
            FixedReadings::default().read(&Metric::Load1PerCore),
            Reading::Missing(_)
        ));
    }

    #[test]
    fn rules_for_other_classes_are_skipped() {
        let rule = gpu_rule().with_classes(vec![QueueClass::Batch]);
        let readings = fixed(&[("gpu_largest_proc_mib", Reading::Value(9800.0))]);
        let ci = evaluate(std::slice::from_ref(&rule), &readings, QueueClass::Ci);
        assert!(ci.is_empty());
        let batch = evaluate(std::slice::from_ref(&rule), &readings, QueueClass::Batch);
        assert_eq!(batch.len(), 1);
        let report = explain(&[rule], &readings, QueueClass::Ci);
        assert_eq!(report.checks[0].verdict, RuleVerdict::NotForClass);
        assert!(report.admitted());
    }

    #[test]
    fn readings_json_round_trips() {
        let text = r#"{"load1": 2.5, "cpu_count": 8, "gpu_used_mib": {"missing": "no tool"},
            "ram_available_gib": {"error": "boom"}}"#;
        let readings = FixedReadings::from_json(text).unwrap();
        assert_eq!(readings.read(&Metric::Load1), Reading::Value(2.5));
        assert_eq!(readings.cpu_count(), Reading::Value(8.0));
        assert_eq!(
            readings.read(&Metric::GpuUsedMib),
            Reading::missing("no tool")
        );
        let back = serde_json::to_value(&readings.values).unwrap();
        assert_eq!(
            back["ram_available_gib"],
            serde_json::json!({"error": "boom"})
        );
        assert!(FixedReadings::from_json(r#"{"load1": "high"}"#).is_err());
        assert!(FixedReadings::from_json(r#"{"load1": {"missing": 1}}"#).is_err());
    }

    #[test]
    fn metric_keys_name_their_parameters() {
        assert_eq!(Metric::disk_free_gib("/srv").key(), "disk_free_gib:/srv");
        let cmd = Metric::command(vec!["sh".into(), "-c".into(), "echo 1".into()], 5);
        assert_eq!(cmd.key(), "command:sh -c echo 1");
        assert_eq!(cmd.label(), "command");
        assert_eq!(cmd.describe(), "command sh -c 'echo 1' (timeout 5s)");
    }

    #[test]
    fn validate_rejects_empty_commands_and_zero_timeouts() {
        let empty = Rule::new(
            "c",
            Metric::command(Vec::new(), 5),
            Cmp::Le,
            Limit::Value(1.0),
        );
        assert!(empty.validate().is_err());
        let zero = Rule::new(
            "c",
            Metric::command(vec!["true".into()], 0),
            Cmp::Le,
            Limit::Value(1.0),
        );
        assert!(zero.validate().unwrap_err().contains("timeout_secs"));
        let nan = Rule::new("n", Metric::Load1, Cmp::Le, Limit::Value(f64::NAN));
        assert!(nan.validate().is_err());
    }

    #[test]
    fn a_missing_program_reads_missing() {
        let reading = read_command(
            &["blut-no-such-program-139".to_string()],
            Duration::from_secs(5),
        );
        assert!(matches!(reading, Reading::Missing(_)), "{reading:?}");
    }

    #[cfg(unix)]
    mod unix {
        use super::*;

        fn sh(script: &str, timeout_secs: u64) -> Reading {
            read_command(
                &["sh".to_string(), "-c".to_string(), script.to_string()],
                Duration::from_secs(timeout_secs),
            )
        }

        #[test]
        fn a_command_metric_reads_its_trimmed_stdout() {
            assert_eq!(sh("echo 3", 5), Reading::Value(3.0));
            assert_eq!(sh("printf ' 2.5\\n\\n'", 5), Reading::Value(2.5));
        }

        #[test]
        fn a_command_metric_that_overruns_is_killed_and_errors() {
            let started = Instant::now();
            let reading = sh("sleep 30", 1);
            assert!(
                matches!(&reading, Reading::Error(why) if why.contains("timed out after 1s")),
                "{reading:?}"
            );
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "killed promptly"
            );
        }

        #[test]
        fn a_failing_or_wordy_command_errors() {
            let failed = sh("echo nope >&2; exit 3", 5);
            assert!(
                matches!(&failed, Reading::Error(why) if why.contains("nope")),
                "{failed:?}"
            );
            let wordy = sh("echo three", 5);
            assert!(
                matches!(&wordy, Reading::Error(why) if why.contains("not a number")),
                "{wordy:?}"
            );
        }

        #[test]
        fn live_readings_reuse_a_value_for_the_ttl() {
            let dir = tempfile::tempdir().unwrap();
            let counter = dir.path().join("n");
            let script = format!("echo x >> '{0}'; wc -l < '{0}'", counter.display());
            let metric = Metric::command(vec!["sh".into(), "-c".into(), script], 5);
            let cached = LiveReadings::new(Duration::from_secs(3600));
            assert_eq!(cached.read(&metric), Reading::Value(1.0));
            assert_eq!(cached.read(&metric), Reading::Value(1.0), "reused");
            let fresh = LiveReadings::new(Duration::ZERO);
            assert_eq!(fresh.read(&metric), Reading::Value(2.0));
            assert_eq!(fresh.read(&metric), Reading::Value(3.0), "read again");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn live_host_readings_on_linux() {
        let live = LiveReadings::new(Duration::ZERO);
        assert!(live.read(&Metric::Load1).value().is_some_and(|v| v >= 0.0));
        assert!(live.cpu_count().value().is_some_and(|v| v >= 1.0));
        assert!(live.read(&Metric::Load1PerCore).value().is_some());
        let ram = live.read(&Metric::RamAvailableGib);
        assert!(ram.value().is_some_and(|v| v > 0.0), "{ram:?}");
    }
    #[test]
    fn fixed_readings_serve_the_scheduling_metrics_and_live_ones_wait_for_s2a() {
        let psi = Metric::psi("/", PsiResource::Cpu, PsiKind::Some, PsiWindow::Avg10);
        assert_eq!(psi.key(), "psi:/:cpu:some:avg10");
        assert_eq!(psi.unit(), "%");
        let readings = FixedReadings::from_json(
            r#"{"session_idle_secs": 120, "session_locked_secs": 0, "remote_sessions": 1,
                "psi:/:cpu:some:avg10": 37.5}"#,
        )
        .unwrap();
        for (metric, value) in [
            (Metric::SessionIdleSecs, 120.0),
            (Metric::SessionLockedSecs, 0.0),
            (Metric::RemoteSessions, 1.0),
            (psi.clone(), 37.5),
        ] {
            assert_eq!(readings.read(&metric), Reading::Value(value), "{metric:?}");
        }
        let live = LiveReadings::new(Duration::ZERO);
        for metric in [
            Metric::SessionIdleSecs,
            Metric::SessionLockedSecs,
            Metric::RemoteSessions,
            psi,
        ] {
            match live.read(&metric) {
                Reading::Missing(why) => assert!(why.contains("S2a"), "{why}"),
                other => panic!("{metric:?}: {other:?}"),
            }
        }
    }
}
