// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Ambient admission rules from `[[rules]]` in broker.toml (#139): a host
//! reading (free RAM, load, free disk, a resident GPU process, or a number a
//! site command prints) compared against a configured limit. A rule whose
//! reading is on the wrong side of its limit holds a node back, and the hold
//! names the rule, the reading and the limit (docs/GENERAL_RUNNER.md, Rules).
//!
//! - [`Metric`] names a reading. [`Readings`] supplies them: [`LiveReadings`]
//!   reads the host and reuses each value for a poll interval, host-wide
//!   through `<admission_state_dir>/readings.json` ([`LiveReadings::shared`]);
//!   [`FixedReadings`] reads a JSON file (`$BLUT_ADMISSION_READINGS`, or
//!   `blut queue rules --readings FILE`).
//! - A [`Rule`] compares one metric against a [`Limit`] (absolute, or per
//!   CPU), raised by [`Credit`]s. Unreadable values follow the rule's
//!   `on_missing` and `on_error` policies, both `hold` by default. `classes`,
//!   `needs` and `pools` choose the nodes it applies to ([`RuleTarget`]).
//! - [`explain_for`] checks every rule; [`evaluate_for`] gives the holds for
//!   one node. [`explain`] and [`evaluate`] ask for a node of a class that
//!   needs nothing.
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

use blut_types::admission::{HoldKind, HoldReason, QueueClass, ResourceNeeds};
use serde::ser::SerializeMap as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::config::broker::BrokerConfig;
use crate::error::{Result, TrainError};

use super::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};

/// The environment variable naming a readings file. When it is set, the
/// rules layer reads that file (again on every poll) instead of the host.
pub const READINGS_ENV: &str = "BLUT_ADMISSION_READINGS";

/// How often the executor re-checks a held node against the rules, and how
/// long a live reading is reused, unless `$BLUT_RULES_POLL_MS` says otherwise
/// ([`poll_interval`]).
pub const POLL_INTERVAL: Duration = Duration::from_secs(5);

/// The environment variable that overrides [`POLL_INTERVAL`], in
/// milliseconds. It changes only the poll rate (and so how long a reading is
/// reused), so every process honours it.
pub const POLL_MS_ENV: &str = "BLUT_RULES_POLL_MS";

/// The poll interval: `$BLUT_RULES_POLL_MS` when it is a positive whole
/// number of milliseconds, else [`POLL_INTERVAL`].
pub fn poll_interval() -> Duration {
    std::env::var(POLL_MS_ENV)
        .ok()
        .and_then(|ms| ms.trim().parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map_or(POLL_INTERVAL, Duration::from_millis)
}

/// The host-wide readings cache, in the admission state directory.
pub const READINGS_CACHE_FILE: &str = "readings.json";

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
    /// Seconds this user's Display session (logind's graphical session) has
    /// been idle: now minus `IdleSinceHint` while `IdleHint` is `yes`, else
    /// 0. Read with `loginctl`. Missing without a Display session, without
    /// `loginctl`, and off Linux.
    SessionIdleSecs,
    /// Seconds the Display session has been locked (`LockedHint`), timed from
    /// the first poll that saw the lock; 0 while unlocked. Missing as
    /// `session_idle_secs`.
    SessionLockedSecs,
    /// This user's active sessions with `Remote=yes` (SSH, remote desktop),
    /// from `loginctl`; 0 when the user has no session. Missing without
    /// `loginctl` and off Linux.
    RemoteSessions,
    /// Seconds since the input of this user's active remote session that saw
    /// input last: logind's `IdleSinceHint` while `IdleHint=yes`, else the
    /// access time of the session's TTY. Missing when no active remote
    /// session shows its activity (logind has neither for it), without
    /// `loginctl` and off Linux.
    RemoteSessionIdleSecs,
    /// Games running under Feral GameMode: the `ClientCount` property of
    /// `com.feralinteractive.GameMode` on the session bus, read with
    /// `busctl --user`. Missing while GameMode is not running or without
    /// `busctl` (PT-GAME).
    GamemodeClients,
    /// 1 while the active X11 window (an X11 session, or an XWayland window
    /// under Wayland) is fullscreen, else 0, read with `xprop`. A native
    /// Wayland window is invisible to it (reads 0). Missing without a
    /// display or `xprop` (PT-GAME).
    FullscreenWindow,
    /// How many processes of these names run: a process matches by `comm`
    /// (its first 15 bytes) or by the last part of `argv[0]`, so
    /// `Game.exe` under Wine matches too (PT-GAME). Missing off Linux.
    ProcessCount {
        /// The names.
        names: Vec<String>,
    },
    /// GPU memory of the largest process on an NVIDIA GPU that BLUT did not
    /// launch (no `blut-*` unit or slice in its cgroup), compute or
    /// graphics, MiB, from `nvidia-smi pmon`; processes named in `ignore`
    /// never count. Missing without nvidia-smi (PT-GAME).
    GpuForeignMib {
        /// Process names never counted.
        #[serde(default)]
        ignore: Vec<String>,
    },
    /// A pressure stall reading of the kernel (PSI), percent: `resource`
    /// (`cpu`, `memory`, `io` or `irq`), `kind` (`some` or `full`) and
    /// `window` (`avg10`, `avg60` or `avg300`) of `cgroup`. `/` is the whole
    /// host (`/proc/pressure`); anything else is relative to the user
    /// manager's cgroup (`.` is that cgroup), with `*` and `?` wildcards
    /// whose matches give their maximum. Missing when nothing matches, when
    /// the file has no `kind` line, and off Linux.
    Psi {
        /// The cgroup: `/` is the whole host, else a path relative to the
        /// user manager's cgroup.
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
    /// Interrupts (Linux 6.1): its file has a `full` line only.
    Irq,
}

impl PsiResource {
    /// The lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            PsiResource::Cpu => "cpu",
            PsiResource::Memory => "memory",
            PsiResource::Io => "io",
            PsiResource::Irq => "irq",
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
/// `"cpu-only"`); unset applies to every node. A node needs a GPU when its
/// resolved needs ask for a device or for VRAM.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuleNeeds {
    /// Nodes that need a GPU.
    Gpu,
    /// Nodes that need no GPU.
    CpuOnly,
}

impl RuleNeeds {
    /// The name as written in `broker.toml`.
    pub fn as_str(self) -> &'static str {
        match self {
            RuleNeeds::Gpu => "gpu",
            RuleNeeds::CpuOnly => "cpu-only",
        }
    }
}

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
            Metric::ProcessCount { names } => format!("process_count:{}", names.join(",")),
            Metric::GpuForeignMib { ignore } if !ignore.is_empty() => {
                format!("gpu_foreign_mib:{}", ignore.join(","))
            }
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
            Metric::RemoteSessionIdleSecs => "remote_session_idle_secs",
            Metric::GamemodeClients => "gamemode_clients",
            Metric::FullscreenWindow => "fullscreen_window",
            Metric::ProcessCount { .. } => "process_count",
            Metric::GpuForeignMib { .. } => "gpu_foreign_mib",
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
            Metric::GpuLargestProcMib | Metric::GpuUsedMib | Metric::GpuForeignMib { .. } => "MiB",
            Metric::SessionIdleSecs | Metric::SessionLockedSecs | Metric::RemoteSessionIdleSecs => {
                "s"
            }
            Metric::Psi { .. } => "%",
            Metric::Load1
            | Metric::Load1PerCore
            | Metric::Command { .. }
            | Metric::RemoteSessions
            | Metric::GamemodeClients
            | Metric::FullscreenWindow
            | Metric::ProcessCount { .. } => "",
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
    /// The pools whose nodes it applies to: a node that needs a slot of one
    /// of them. Empty means every node.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub pools: Vec<String>,
}

/// The node a rule is checked for: its queue class and resolved needs.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RuleTarget {
    /// The node's queue class.
    pub class: QueueClass,
    /// What the node needs (its GPU ask and pool slots choose the rules).
    pub needs: ResourceNeeds,
}

impl RuleTarget {
    /// A node of `class` that needs nothing.
    pub fn new(class: QueueClass) -> Self {
        Self {
            class,
            needs: ResourceNeeds::new(),
        }
    }

    /// Set the node's needs.
    pub fn with_needs(mut self, needs: ResourceNeeds) -> Self {
        self.needs = needs;
        self
    }

    /// The node an admission query asks about.
    pub fn of_query(q: &AdmissionQuery) -> Self {
        Self::new(q.class).with_needs(q.needs.clone())
    }

    /// Whether the node asks for a GPU device or for VRAM.
    pub fn needs_gpu(&self) -> bool {
        self.needs.gpu.count > 0 || self.needs.gpu.min_vram_mib > 0
    }

    /// Whether the node needs a slot of pool `name`.
    pub fn needs_pool(&self, name: &str) -> bool {
        self.needs.pools.get(name).is_some_and(|&slots| slots > 0)
    }

    /// What the node needs that rules filter on, for listings: `a GPU`,
    /// `pool NAME`; `None` when it needs neither.
    pub(crate) fn describe_needs(&self) -> Option<String> {
        let mut parts = Vec::new();
        if self.needs_gpu() {
            parts.push("a GPU".to_string());
        }
        for (name, &slots) in &self.needs.pools {
            if slots > 0 {
                parts.push(format!("pool {name}"));
            }
        }
        (!parts.is_empty()).then(|| parts.join(", "))
    }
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
            pools: Vec::new(),
        }
    }

    /// Apply only to nodes that need a slot of one of these pools (empty:
    /// every node).
    pub fn with_pools(mut self, pools: Vec<String>) -> Self {
        self.pools = pools;
        self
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

    /// Whether the rule applies to the node: its class, its GPU ask
    /// (`needs`) and its pools all match.
    pub fn applies_to_node(&self, target: &RuleTarget) -> bool {
        self.applies_to(target.class) && self.node_filter_miss(target).is_none()
    }

    /// Why the rule does not apply to the node by its needs or pools, or
    /// `None` when it does (the class is checked apart).
    fn node_filter_miss(&self, target: &RuleTarget) -> Option<String> {
        match self.needs {
            Some(RuleNeeds::Gpu) if !target.needs_gpu() => {
                return Some("only for nodes that need a GPU".into());
            }
            Some(RuleNeeds::CpuOnly) if target.needs_gpu() => {
                return Some("only for nodes that need no GPU".into());
            }
            _ => {}
        }
        if !self.pools.is_empty() && !self.pools.iter().any(|p| target.needs_pool(p)) {
            return Some(format!(
                "only for nodes that need pool {}",
                self.pools.join(", ")
            ));
        }
        None
    }

    /// The node filters as listings print them: `gpu`, `pools a, b`; `None`
    /// when the rule has none.
    pub(crate) fn describe_filters(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(needs) = self.needs {
            parts.push(format!("needs {}", needs.as_str()));
        }
        if !self.pools.is_empty() {
            parts.push(format!("pools {}", self.pools.join(", ")));
        }
        (!parts.is_empty()).then(|| parts.join("; "))
    }

    /// Check what the TOML types cannot: finite numbers, a non-empty command
    /// and a timeout of at least a second.
    pub(crate) fn validate(&self) -> std::result::Result<(), String> {
        let (Limit::Value(base) | Limit::PerCore(base)) = self.limit;
        if !base.is_finite() {
            return Err(format!("limit {base} is not a number"));
        }
        validate_metric(&self.metric)?;
        for pool in &self.pools {
            let valid = !pool.is_empty()
                && pool
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'));
            if !valid {
                return Err(format!(
                    "pools: `{pool}` is not a pool name (letters, digits, `_`, `-`, `.`)"
                ));
            }
        }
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
    match metric {
        Metric::Command { argv, timeout_secs } => {
            if argv.is_empty() {
                return Err("command metric needs a non-empty argv".into());
            }
            if *timeout_secs == 0 {
                return Err("command metric needs timeout_secs of at least 1".into());
            }
        }
        Metric::ProcessCount { names } => {
            if names.is_empty() || names.iter().any(|n| n.trim().is_empty()) {
                return Err("process_count needs non-empty names".into());
            }
        }
        Metric::Psi { cgroup, .. } if cgroup != "/" => {
            if cgroup.is_empty() || cgroup.starts_with('/') {
                return Err(format!(
                    "psi cgroup `{cgroup}` must be `/` (the whole host) or a path relative \
                     to the user manager's cgroup"
                ));
            }
            if cgroup.split('/').any(|part| part == "..") {
                return Err(format!("psi cgroup `{cgroup}` may not hold `..`"));
            }
        }
        _ => {}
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
///
/// [`LiveReadings::shared`] also shares them between processes through
/// `<admission_state_dir>/readings.json`: a stale reading is refreshed by the
/// one process that takes `readings.lock` (a try-lock; the others wait for
/// its result), so N waiting processes run each probe once per interval.
/// A corrupt or stale file is probed again. Readings taken through a test
/// seam ([`super::probe::seams`]) go to `readings.seam.json` instead, never
/// to `readings.json`.
#[derive(Debug)]
pub struct LiveReadings {
    ttl: Duration,
    seams: Option<super::probe::Seams>,
    shared: Option<SharedCache>,
    memo: Mutex<Memo>,
}

/// The in-process half of [`LiveReadings`].
#[derive(Debug, Default)]
struct Memo {
    readings: HashMap<String, (Instant, Reading)>,
    /// When the Display session was first seen locked, without a shared
    /// cache.
    locked_since_ms: Option<u64>,
}

/// What a probe keeps from one poll to the next.
#[derive(Debug, Default)]
struct ProbeState {
    /// When the Display session was first seen locked.
    locked_since_ms: Option<u64>,
}

/// How long a reader waits for another process's refresh of a cheap reading
/// before it probes on its own.
const QUICK_PROBE_BOUND: Duration = Duration::from_secs(2);
/// The same for the GPU readings (nvidia-smi may take 20 s).
const GPU_PROBE_BOUND: Duration = Duration::from_secs(22);
/// The same for the logind readings (one `loginctl` call per session).
const LOGIND_PROBE_BOUND: Duration = Duration::from_secs(20);

impl LiveReadings {
    /// Live readings for this process only, each reused for `ttl` (zero
    /// reads every time). Test seams are honoured as [`super::probe::seams`]
    /// says.
    pub fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            seams: super::probe::seams(),
            shared: None,
            memo: Mutex::new(Memo::default()),
        }
    }

    /// Live readings shared host-wide through the admission state
    /// directory's `readings.json`, each reused for the [`poll_interval`].
    /// Without an admission state directory they are this process's only.
    pub fn shared() -> Self {
        let seams = super::probe::seams();
        let shared = crate::paths::locate_admission_state_dir()
            .ok()
            .map(|dir| SharedCache::new(&dir, seams.clone()));
        Self {
            ttl: poll_interval(),
            seams,
            shared,
            memo: Mutex::new(Memo::default()),
        }
    }

    /// The file readings are shared through, if any.
    pub fn cache_file(&self) -> Option<&Path> {
        self.shared.as_ref().map(|shared| shared.file.as_path())
    }

    /// The test seams these readings honour.
    pub fn seams(&self) -> Option<&super::probe::Seams> {
        self.seams.as_ref()
    }

    /// The reading for `key`: from this process's memo, else from the shared
    /// file (`bound` is how long to wait for another process's refresh;
    /// `None` keeps the reading in this process), else from `probe`, which
    /// returns every reading it took. The memo stays locked while reading,
    /// so concurrent polls in one process share one probe.
    fn cached(
        &self,
        key: &str,
        bound: Option<Duration>,
        probe: impl FnOnce(&mut ProbeState, u64) -> Vec<(String, Reading)>,
    ) -> Reading {
        let mut memo = self.memo.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((at, reading)) = memo.readings.get(key)
            && at.elapsed() < self.ttl
        {
            return reading.clone();
        }
        let taken = match (&self.shared, bound) {
            (Some(shared), Some(bound)) if !self.ttl.is_zero() => {
                shared.read_through(key, self.ttl, bound, probe)
            }
            _ => {
                let mut state = ProbeState {
                    locked_since_ms: memo.locked_since_ms,
                };
                let taken = probe(&mut state, now_ms());
                memo.locked_since_ms = state.locked_since_ms;
                taken
            }
        };
        let at = Instant::now();
        let mut found = None;
        for (taken_key, reading) in taken {
            if taken_key == key {
                found = Some(reading.clone());
            }
            memo.readings.insert(taken_key, (at, reading));
        }
        found.unwrap_or_else(|| Reading::error(format!("no `{key}` reading was taken")))
    }

    /// [`cached`](Self::cached) of one reading.
    fn single(
        &self,
        key: String,
        bound: Option<Duration>,
        read: impl FnOnce() -> Reading,
    ) -> Reading {
        let probe_key = key.clone();
        self.cached(&key, bound, move |_, _| vec![(probe_key, read())])
    }
}

impl Readings for LiveReadings {
    fn read(&self, metric: &Metric) -> Reading {
        use super::probe;
        let key = metric.key();
        let quick = Some(QUICK_PROBE_BOUND);
        match metric {
            Metric::RamAvailableGib => self.single(key, quick, probe::mem_available_gib),
            Metric::Load1 => self.single(key, quick, probe::load1),
            Metric::Load1PerCore => per_core(self.read(&Metric::Load1), self.cpu_count()),
            Metric::DiskFreeGib { path } => self.single(key, quick, || probe::disk_free_gib(path)),
            Metric::GpuLargestProcMib => self.single(
                key,
                Some(GPU_PROBE_BOUND),
                super::gpu::largest_compute_app_mib,
            ),
            Metric::GpuUsedMib => self.single(key, Some(GPU_PROBE_BOUND), super::gpu::gpu_used_mib),
            Metric::Command { argv, timeout_secs } => {
                let timeout = Duration::from_secs(*timeout_secs);
                self.single(key, Some(timeout + QUICK_PROBE_BOUND), || {
                    read_command(argv, timeout)
                })
            }
            Metric::GamemodeClients => {
                let seams = self.seams.as_ref();
                self.single(key, quick, || super::probe::gamemode_clients(seams))
            }
            Metric::FullscreenWindow => {
                let seams = self.seams.as_ref();
                self.single(key, quick, || super::probe::fullscreen_window(seams))
            }
            Metric::ProcessCount { names } => {
                let seams = self.seams.as_ref();
                self.single(key, quick, || super::probe::process_count(names, seams))
            }
            Metric::GpuForeignMib { ignore } => {
                let seams = self.seams.as_ref();
                self.single(key, Some(GPU_PROBE_BOUND), || {
                    super::gpu::gpu_foreign_mib(ignore, seams)
                })
            }
            Metric::SessionIdleSecs
            | Metric::SessionLockedSecs
            | Metric::RemoteSessions
            | Metric::RemoteSessionIdleSecs => {
                let seams = self.seams.as_ref();
                self.cached(&key, Some(LOGIND_PROBE_BOUND), |state, now_ms| {
                    logind_readings(seams, state, now_ms)
                })
            }
            Metric::Psi {
                cgroup,
                resource,
                kind,
                window,
            } => {
                let seams = self.seams.as_ref();
                self.single(key, quick, || {
                    probe::psi(cgroup, *resource, *kind, *window, seams)
                })
            }
        }
    }

    fn cpu_count(&self) -> Reading {
        // The CPUs this process may use: never shared between processes.
        self.single(CPU_COUNT_KEY.to_string(), None, super::probe::cpu_count)
    }
}

/// The four logind readings from one round of `loginctl` calls. The lock
/// is timed from the first poll that saw it (`state`); an unlock or a
/// missing Display session resets that, a failed call does not.
fn logind_readings(
    seams: Option<&super::probe::Seams>,
    state: &mut ProbeState,
    now_ms: u64,
) -> Vec<(String, Reading)> {
    let found = super::probe::logind(seams, now_ms);
    vec![
        (Metric::SessionIdleSecs.key(), found.idle_secs),
        (
            Metric::SessionLockedSecs.key(),
            time_lock(found.locked, state, now_ms),
        ),
        (Metric::RemoteSessions.key(), found.remote_sessions),
        (Metric::RemoteSessionIdleSecs.key(), found.remote_idle_secs),
    ]
}

/// Seconds locked, from whether the Display session is locked now and when
/// a poll first saw it locked (`state`, updated).
fn time_lock(
    locked: std::result::Result<bool, Reading>,
    state: &mut ProbeState,
    now_ms: u64,
) -> Reading {
    match locked {
        Ok(true) => {
            let since = *state.locked_since_ms.get_or_insert(now_ms);
            Reading::Value(now_ms.saturating_sub(since) as f64 / 1000.0)
        }
        Ok(false) => {
            state.locked_since_ms = None;
            Reading::Value(0.0)
        }
        Err(Reading::Missing(why)) => {
            state.locked_since_ms = None;
            Reading::Missing(why)
        }
        Err(other) => other,
    }
}

/// The wall clock, in ms since the epoch (0 if it is before 1970).
fn now_ms() -> u64 {
    unix_ms().unwrap_or(0)
}

// ── the host-wide readings cache ───────────────────────────────────────

/// The version of the readings cache document.
const CACHE_VERSION: u32 = 1;

/// A cached reading older than this is dropped when the file is rewritten.
const CACHE_KEEP_MS: u64 = 24 * 60 * 60 * 1000;

/// `readings.json` (or, under test seams, `readings.seam.json`) and its
/// lock file.
#[derive(Debug)]
struct SharedCache {
    file: PathBuf,
    lock: PathBuf,
    seams: Option<super::probe::Seams>,
}

/// The cache file's document.
#[derive(Debug, Default, Serialize, Deserialize)]
struct CacheDoc {
    #[serde(default)]
    version: u32,
    /// The seams its readings were taken through (only in
    /// `readings.seam.json`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seams: Option<super::probe::Seams>,
    #[serde(default)]
    readings: BTreeMap<String, CachedReading>,
    /// When the Display session was first seen locked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    locked_since_ms: Option<u64>,
}

/// One reading and when it was taken.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedReading {
    at_ms: u64,
    /// The readings-file form: a number, `{"missing": why}` or
    /// `{"error": why}`.
    reading: serde_json::Value,
}

impl SharedCache {
    fn new(dir: &Path, seams: Option<super::probe::Seams>) -> Self {
        let stem = if seams.is_some() {
            "readings.seam"
        } else {
            "readings"
        };
        Self {
            file: dir.join(format!("{stem}.json")),
            lock: dir.join(format!("{stem}.lock")),
            seams,
        }
    }

    /// The document, when the file holds a readable one taken through the
    /// same seams. A missing, corrupt or foreign file is `None`.
    fn load(&self) -> Option<CacheDoc> {
        let bytes = std::fs::read(&self.file).ok()?;
        let doc: CacheDoc = serde_json::from_slice(&bytes).ok()?;
        (doc.version == CACHE_VERSION && doc.seams == self.seams).then_some(doc)
    }

    /// `key`'s reading in `doc` when it is younger than `ttl`. One stamped in
    /// the future (the clock went back) is stale.
    fn fresh(doc: &CacheDoc, key: &str, now_ms: u64, ttl: Duration) -> Option<Reading> {
        let entry = doc.readings.get(key)?;
        let age = now_ms.checked_sub(entry.at_ms)?;
        if u128::from(age) >= ttl.as_millis() {
            return None;
        }
        reading_from_json(&entry.reading)
    }

    /// `key` from the file when fresh, else from `probe` under the lock,
    /// written back for the other processes. While another process holds
    /// the lock this waits up to `bound` for its result, then probes on its
    /// own without writing.
    fn read_through(
        &self,
        key: &str,
        ttl: Duration,
        bound: Duration,
        probe: impl FnOnce(&mut ProbeState, u64) -> Vec<(String, Reading)>,
    ) -> Vec<(String, Reading)> {
        let fresh_now = || {
            self.load()
                .and_then(|doc| Self::fresh(&doc, key, now_ms(), ttl))
                .map(|reading| vec![(key.to_string(), reading)])
        };
        if let Some(found) = fresh_now() {
            return found;
        }
        let deadline = Instant::now() + bound;
        let mut step = Duration::from_millis(5);
        loop {
            match self.try_lock() {
                Ok(Some(_guard)) => {
                    let mut doc = self.load().unwrap_or_default();
                    let now = now_ms();
                    if let Some(reading) = Self::fresh(&doc, key, now, ttl) {
                        return vec![(key.to_string(), reading)];
                    }
                    let mut state = ProbeState {
                        locked_since_ms: doc.locked_since_ms,
                    };
                    let taken = probe(&mut state, now);
                    doc.version = CACHE_VERSION;
                    doc.seams = self.seams.clone();
                    doc.locked_since_ms = state.locked_since_ms;
                    doc.readings
                        .retain(|_, entry| now.saturating_sub(entry.at_ms) < CACHE_KEEP_MS);
                    for (taken_key, reading) in &taken {
                        let reading = serde_json::to_value(reading).unwrap_or_default();
                        doc.readings.insert(
                            taken_key.clone(),
                            CachedReading {
                                at_ms: now,
                                reading,
                            },
                        );
                    }
                    if let Err(e) = self.write(&doc) {
                        tracing::debug!("readings cache {}: {e}", self.file.display());
                    }
                    return taken;
                }
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(step);
                    step = (step * 2).min(Duration::from_millis(50));
                    if let Some(found) = fresh_now() {
                        return found;
                    }
                }
                Ok(None) | Err(_) => break,
            }
        }
        let mut state = ProbeState {
            locked_since_ms: self.load().and_then(|doc| doc.locked_since_ms),
        };
        probe(&mut state, now_ms())
    }

    /// Take the cache lock if it is free right now.
    fn try_lock(&self) -> std::io::Result<Option<crate::fslock::Guard>> {
        if let Some(dir) = self.lock.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&self.lock)?;
        crate::fslock::try_lock_exclusive(file)
    }

    /// Replace the file atomically (the caller holds the lock).
    fn write(&self, doc: &CacheDoc) -> std::io::Result<()> {
        let body = serde_json::to_vec_pretty(doc).map_err(std::io::Error::other)?;
        let name = self
            .file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let tmp = self
            .file
            .with_file_name(format!(".{name}.{}.tmp", std::process::id()));
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, &self.file).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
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
    /// The rule does not apply to the node by what it needs: its `needs`
    /// or `pools` filter.
    NotForNode,
}

impl RuleVerdict {
    fn as_str(self) -> &'static str {
        match self {
            RuleVerdict::Admit => "admit",
            RuleVerdict::Hold => "HOLD",
            RuleVerdict::NotForClass | RuleVerdict::NotForNode => "n/a",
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

/// Every rule's check for one node, and the readings they used.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Report {
    /// The class checked.
    pub class: QueueClass,
    /// What the node checked needs, as the `needs` and `pools` filters see
    /// it (`a GPU`, `pool NAME`); `None` when it needs neither.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node_needs: Option<String>,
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
            if !all
                && matches!(
                    check.verdict,
                    RuleVerdict::NotForClass | RuleVerdict::NotForNode
                )
            {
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
        let target = match &self.node_needs {
            Some(needs) => format!("class {}, needs {needs}", self.class),
            None => format!("class {}", self.class),
        };
        let mut out = String::new();
        if rows.len() == 1 {
            out.push_str(&format!("no rules for {target}\n"));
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
            out.push_str(&format!("verdict: admitted ({target})\n"));
        } else {
            out.push_str(&format!("verdict: held ({target})\n"));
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

/// Check one rule for the node.
fn check(rule: &Rule, readings: &dyn Readings, target: &RuleTarget) -> RuleCheck {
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
    if !rule.applies_to(target.class) {
        let classes: Vec<&str> = rule.classes.iter().map(|c| c.as_str()).collect();
        out.verdict = RuleVerdict::NotForClass;
        out.note = join_notes([Some(format!("only for {}", classes.join(", "))), limit_note]);
        return out;
    }
    if let Some(miss) = rule.node_filter_miss(target) {
        out.verdict = RuleVerdict::NotForNode;
        out.note = join_notes([Some(miss), limit_note]);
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

/// Check every rule against `readings` for a node of `class` that needs
/// nothing ([`explain_for`]).
pub fn explain(rules: &[Rule], readings: &dyn Readings, class: QueueClass) -> Report {
    explain_for(rules, readings, &RuleTarget::new(class))
}

/// Check every rule against `readings` for the node. Rules for other classes
/// or other needs are read too, and reported as [`RuleVerdict::NotForClass`]
/// or [`RuleVerdict::NotForNode`].
pub fn explain_for(rules: &[Rule], readings: &dyn Readings, target: &RuleTarget) -> Report {
    let recorder = Recorder {
        inner: readings,
        seen: Mutex::new(BTreeMap::new()),
    };
    let checks = rules
        .iter()
        .map(|rule| check(rule, &recorder, target))
        .collect();
    Report {
        class: target.class,
        node_needs: target.describe_needs(),
        checks,
        readings: recorder
            .seen
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner),
    }
}

/// The holds the rules give a node of `class` that needs nothing
/// ([`evaluate_for`]).
pub fn evaluate(rules: &[Rule], readings: &dyn Readings, class: QueueClass) -> Vec<HoldReason> {
    evaluate_for(rules, readings, &RuleTarget::new(class))
}

/// The holds the rules that apply to the node give; empty means admit. A
/// rule that does not apply (by class, `needs` or `pools`) is filtered out
/// before its metric is read, so a CPU-only node never runs nvidia-smi for a
/// GPU rule.
pub fn evaluate_for(
    rules: &[Rule],
    readings: &dyn Readings,
    target: &RuleTarget,
) -> Vec<HoldReason> {
    rules
        .iter()
        .filter(|rule| rule.applies_to_node(target))
        .filter_map(|rule| check(rule, readings, target).hold)
        .collect()
}

// ── the admission layer ────────────────────────────────────────────────

/// Where the layer's readings come from.
#[derive(Debug)]
enum Source {
    Live(Box<LiveReadings>),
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
        let target = RuleTarget::of_query(q);
        let holds = match &self.source {
            Source::Live(live) => evaluate_for(rules, live.as_ref(), &target),
            Source::File(path) => match FixedReadings::from_file(path) {
                Ok(fixed) => evaluate_for(rules, &fixed, &target),
                Err(e) => evaluate_for(rules, &Unreadable(e.to_string()), &target),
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
        poll_interval()
    }
}

fn unix_ms() -> Option<u64> {
    let since = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    u64::try_from(since.as_millis()).ok()
}

/// The rules layer for this host, when `broker.toml` declares rules. It reads
/// the file `$BLUT_ADMISSION_READINGS` names when that is set, else the host
/// through the shared readings cache ([`LiveReadings::shared`]).
pub fn admission(cfg: &BrokerConfig) -> Option<Arc<dyn HostAdmission>> {
    if cfg.rules.is_empty() {
        return None;
    }
    let rules = cfg.rules.checked().map(<[Rule]>::to_vec);
    let source = match std::env::var_os(READINGS_ENV) {
        Some(path) if !path.is_empty() => Source::File(PathBuf::from(path)),
        _ => Source::Live(Box::new(LiveReadings::shared())),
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
    fn fixed_readings_serve_the_scheduling_metrics() {
        let psi = Metric::psi("/", PsiResource::Cpu, PsiKind::Some, PsiWindow::Avg10);
        assert_eq!(psi.key(), "psi:/:cpu:some:avg10");
        assert_eq!(psi.unit(), "%");
        let readings = FixedReadings::from_json(
            r#"{"session_idle_secs": 120, "session_locked_secs": 0, "remote_sessions": 1,
                "remote_session_idle_secs": 30, "psi:/:cpu:some:avg10": 37.5}"#,
        )
        .unwrap();
        for (metric, value) in [
            (Metric::SessionIdleSecs, 120.0),
            (Metric::SessionLockedSecs, 0.0),
            (Metric::RemoteSessions, 1.0),
            (Metric::RemoteSessionIdleSecs, 30.0),
            (psi, 37.5),
        ] {
            assert_eq!(readings.read(&metric), Reading::Value(value), "{metric:?}");
        }
    }

    fn node(class: QueueClass, needs: &str) -> RuleTarget {
        RuleTarget::new(class).with_needs(needs.parse().unwrap())
    }

    #[test]
    fn needs_and_pools_choose_the_nodes_a_rule_holds() {
        let busy = fixed(&[("gpu_largest_proc_mib", Reading::Value(9800.0))]);
        let gpu_only = gpu_rule().with_needs(Some(RuleNeeds::Gpu));
        let cpu_only = gpu_rule().with_needs(Some(RuleNeeds::CpuOnly));
        let pooled = gpu_rule().with_pools(vec!["gha-lamquant".into()]);
        let held = |rule: &Rule, target: &RuleTarget| {
            !evaluate_for(std::slice::from_ref(rule), &busy, target).is_empty()
        };
        let cpu_node = node(QueueClass::Ci, "cpu=1");
        let gpu_node = node(QueueClass::Ci, "cpu=1,gpu=1");
        let vram_node = node(QueueClass::Ci, "vram=4G");
        assert!(!held(&gpu_only, &cpu_node));
        assert!(held(&gpu_only, &gpu_node));
        assert!(held(&gpu_only, &vram_node), "a VRAM ask is a GPU ask");
        assert!(held(&cpu_only, &cpu_node));
        assert!(!held(&cpu_only, &gpu_node));
        assert!(held(&pooled, &node(QueueClass::Ci, "pool=gha-lamquant")));
        assert!(!held(&pooled, &node(QueueClass::Ci, "pool=heavy-wd")));
        assert!(!held(&pooled, &cpu_node));
        // No filter: every node, as in 0.3.
        assert!(held(&gpu_rule(), &cpu_node) && held(&gpu_rule(), &gpu_node));

        let report = explain_for(&[gpu_only.clone(), pooled], &busy, &cpu_node);
        assert_eq!(report.checks[0].verdict, RuleVerdict::NotForNode);
        assert_eq!(
            report.checks[0].note.as_deref(),
            Some("only for nodes that need a GPU")
        );
        assert_eq!(
            report.checks[1].note.as_deref(),
            Some("only for nodes that need pool gha-lamquant")
        );
        assert!(report.admitted());
        assert!(report.render(false).contains("no rules for class ci"));
        let report = explain_for(&[gpu_only], &busy, &gpu_node);
        assert!(
            report.render(false).ends_with(
                "verdict: held (class ci, needs a GPU)\n  held by gpu: 9800MiB (limit <= 6144MiB)\n"
            ),
            "{}",
            report.render(false)
        );
    }

    /// Readings that count every metric they are asked for.
    struct Counting(Mutex<Vec<String>>);

    impl Readings for Counting {
        fn read(&self, metric: &Metric) -> Reading {
            self.0.lock().unwrap().push(metric.key());
            Reading::Value(9800.0)
        }
        fn cpu_count(&self) -> Reading {
            Reading::Value(1.0)
        }
    }

    #[test]
    fn a_filtered_rule_is_never_read() {
        let counting = Counting(Mutex::new(Vec::new()));
        let rule = gpu_rule().with_needs(Some(RuleNeeds::Gpu));
        let holds = evaluate_for(&[rule], &counting, &node(QueueClass::Ci, "cpu=1"));
        assert!(holds.is_empty());
        assert!(
            counting.0.lock().unwrap().is_empty(),
            "the GPU metric was never read"
        );
    }

    #[test]
    fn filters_are_listed_only_when_set() {
        assert_eq!(gpu_rule().describe_filters(), None);
        let rule = gpu_rule()
            .with_needs(Some(RuleNeeds::Gpu))
            .with_pools(vec!["a".into(), "b".into()]);
        assert_eq!(
            rule.describe_filters().as_deref(),
            Some("needs gpu; pools a, b")
        );
        let json = serde_json::to_value(gpu_rule()).unwrap();
        assert!(
            json.get("pools").is_none() && json.get("needs").is_none(),
            "{json}"
        );
    }

    #[test]
    fn the_poll_interval_defaults_to_five_seconds() {
        // The variable is unset in unit tests; a value is checked end to end.
        if std::env::var_os(POLL_MS_ENV).is_none() {
            assert_eq!(poll_interval(), POLL_INTERVAL);
        }
    }

    fn counting_probe(
        runs: &std::sync::atomic::AtomicUsize,
        value: f64,
    ) -> impl FnOnce(&mut ProbeState, u64) -> Vec<(String, Reading)> + '_ {
        move |_, _| {
            runs.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            vec![("k".to_string(), Reading::Value(value))]
        }
    }

    #[test]
    fn the_shared_cache_reuses_a_reading_until_it_is_stale() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let cache = SharedCache::new(dir.path(), None);
        let runs = AtomicUsize::new(0);
        let hour = Duration::from_secs(3600);
        let bound = Duration::from_secs(2);
        let first = cache.read_through("k", hour, bound, counting_probe(&runs, 1.0));
        assert_eq!(first, [("k".to_string(), Reading::Value(1.0))]);
        let again = cache.read_through("k", hour, bound, counting_probe(&runs, 2.0));
        assert_eq!(again, [("k".to_string(), Reading::Value(1.0))], "reused");
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        let stale = cache.read_through("k", Duration::ZERO, bound, counting_probe(&runs, 3.0));
        assert_eq!(stale, [("k".to_string(), Reading::Value(3.0))]);
        assert_eq!(runs.load(Ordering::SeqCst), 2);

        std::fs::write(&cache.file, b"{ not json").unwrap();
        let repaired = cache.read_through("k", hour, bound, counting_probe(&runs, 4.0));
        assert_eq!(
            repaired,
            [("k".to_string(), Reading::Value(4.0))],
            "corrupt is ignored"
        );
        assert!(cache.load().is_some(), "and rewritten");
    }

    #[test]
    fn a_held_cache_lock_is_waited_for_then_probed_alone() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let cache = SharedCache::new(dir.path(), None);
        let guard = cache.try_lock().unwrap().expect("free");
        let runs = AtomicUsize::new(0);
        let started = Instant::now();
        let got = cache.read_through(
            "k",
            Duration::from_secs(3600),
            Duration::from_millis(200),
            counting_probe(&runs, 5.0),
        );
        assert_eq!(got, [("k".to_string(), Reading::Value(5.0))]);
        assert!(started.elapsed() >= Duration::from_millis(200));
        assert!(
            cache.load().is_none(),
            "a reader without the lock writes nothing"
        );
        drop(guard);
        assert_eq!(runs.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn seam_readings_never_reach_the_shared_file() {
        let dir = tempfile::tempdir().unwrap();
        let seams = super::super::probe::Seams {
            loginctl: Some("/fake/loginctl".into()),
            ..Default::default()
        };
        let cache = SharedCache::new(dir.path(), Some(seams));
        assert!(cache.file.ends_with("readings.seam.json"));
        let runs = std::sync::atomic::AtomicUsize::new(0);
        cache.read_through(
            "k",
            Duration::from_secs(60),
            Duration::from_secs(1),
            counting_probe(&runs, 1.0),
        );
        assert!(!dir.path().join(READINGS_CACHE_FILE).exists());
        // A file written under other seams is not read.
        let other = SharedCache::new(
            dir.path(),
            Some(super::super::probe::Seams {
                loginctl: Some("/other".into()),
                ..Default::default()
            }),
        );
        assert!(other.load().is_none());
    }

    #[test]
    fn the_lock_is_timed_from_the_first_poll_that_saw_it() {
        let mut state = ProbeState::default();
        let mut at = |now: u64, locked| time_lock(locked, &mut state, now);
        assert_eq!(at(10_000, Ok(true)), Reading::Value(0.0));
        assert_eq!(at(25_000, Ok(true)), Reading::Value(15.0));
        // A failed call keeps the timer; an unlock or no session resets it.
        assert!(matches!(
            at(26_000, Err(Reading::error("dbus"))),
            Reading::Error(_)
        ));
        assert_eq!(at(27_000, Ok(true)), Reading::Value(17.0));
        assert_eq!(at(28_000, Ok(false)), Reading::Value(0.0));
        assert_eq!(at(30_000, Ok(true)), Reading::Value(0.0));
        assert!(matches!(
            at(31_000, Err(Reading::missing("none"))),
            Reading::Missing(_)
        ));
        assert_eq!(at(40_000, Ok(true)), Reading::Value(0.0));
    }
}
