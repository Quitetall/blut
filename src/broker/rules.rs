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

use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use blut_types::admission::{QueueClass, ResourceNeeds};
use serde::ser::SerializeMap as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::host_admission::AdmissionQuery;

mod command;
mod eval;
mod readings;

pub(crate) use self::command::run_for_stdout;
pub use self::eval::{
    Report, RuleCheck, RuleVerdict, admission, evaluate, evaluate_for, explain, explain_for,
};
pub use self::readings::{FixedReadings, LiveReadings, Readings};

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

    /// Whether a reading is a probe of the whole host (docs/EXPORT_BOUNDARY.md
    /// §8, AL-W1): its free memory or disk, its load, a GPU's memory in use,
    /// the host's pressure, the owner's session and desktop. Not the GPU
    /// memory of one process (perhaps one job's), a count of processes (of
    /// jobs, too), a cgroup's pressure (a job's own) or a command's output
    /// (anything at all): a hold over one of those states no number as the
    /// host's own, so an export shows neither its reading nor its limit.
    pub fn is_host_sensor(&self) -> bool {
        match self {
            Metric::RamAvailableGib
            | Metric::Load1
            | Metric::Load1PerCore
            | Metric::DiskFreeGib { .. }
            | Metric::GpuUsedMib
            | Metric::SessionIdleSecs
            | Metric::SessionLockedSecs
            | Metric::RemoteSessions
            | Metric::RemoteSessionIdleSecs
            | Metric::GamemodeClients
            | Metric::FullscreenWindow => true,
            Metric::Psi { cgroup, .. } => cgroup == "/",
            Metric::GpuLargestProcMib
            | Metric::Command { .. }
            | Metric::ProcessCount { .. }
            | Metric::GpuForeignMib { .. } => false,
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
mod tests;
