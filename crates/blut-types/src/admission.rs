// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Host admission wire types for the general runner (#138, docs/GENERAL_RUNNER.md).
//!
//! A plan node may declare what it needs from the host ([`ResourceNeeds`]),
//! which queue class it runs in ([`QueueClass`]), where it may run
//! ([`NodeLaunch`]) and whether its result may be cached ([`CachePolicy`]).
//! The host admission layer answers with a grant ([`NodeResources`]) or with
//! the reasons the node is held ([`HoldReason`]).
//!
//! wasm32-safe: no filesystem, clocks or threads.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::envelope::ResourceEnvelope;

const KIB: u64 = 1024;

/// A parse failure for one of the admission string forms. It names the
/// offending token so the message points at what to fix.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseAdmissionError {
    /// The token that failed to parse, as written.
    pub token: String,
    /// What is wrong with it.
    pub reason: String,
}

impl ParseAdmissionError {
    /// An error about `token`.
    pub fn new(token: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            token: token.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for ParseAdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid token '{}': {}", self.token, self.reason)
    }
}

impl std::error::Error for ParseAdmissionError {}

/// GPU part of a node's needs: how many devices and the VRAM floor per device.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct GpuNeed {
    /// Devices the node holds while it runs. `0` means no GPU.
    pub count: u32,
    /// Minimum VRAM (MiB) each granted device must have. `0` means any device.
    pub min_vram_mib: u64,
}

impl GpuNeed {
    /// `count` devices with at least `min_vram_mib` MiB each.
    pub fn new(count: u32, min_vram_mib: u64) -> Self {
        Self {
            count,
            min_vram_mib,
        }
    }
}

/// IO part of a node's needs: a relative IO weight (`1..=10000`, as systemd's
/// `IOWeight=`).
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct IoNeed {
    /// Relative IO weight, `1..=10000`.
    pub weight: u16,
}

impl IoNeed {
    /// An IO need with this weight.
    pub fn new(weight: u16) -> Self {
        Self { weight }
    }
}

/// What a node needs from the host before it may start.
///
/// The string form is `cpu=4,ram=8G,gpu=0,pool=4tb`:
/// - `cpu`: decimal cores (`0.5`, `4`), stored as millicores;
/// - `ram`: bytes with an optional binary `K`/`M`/`G`/`T` suffix;
/// - `gpu`: device count;
/// - `vram`: MiB per device, with an optional `M`/`G` suffix;
/// - `io`: IO weight `1..=10000`;
/// - `pool`: `name` (one slot) or `name:slots`, repeatable.
///
/// [`Display`](fmt::Display) prints the canonical order `cpu`, `ram`, `gpu`,
/// `vram`, `io`, then pools sorted by name; `cpu`, `ram` and `gpu` are always
/// printed, `vram` and `io` only when set. Parsing the printed form gives the
/// same value back.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct ResourceNeeds {
    /// CPU in millicores (`1000` is one core).
    pub cpu_millis: u32,
    /// Peak host RAM in bytes.
    pub ram_bytes: u64,
    /// GPU devices and VRAM floor.
    pub gpu: GpuNeed,
    /// IO weight, when the node asks for one.
    pub io: Option<IoNeed>,
    /// Named pool slots (pool name to slot count).
    pub pools: BTreeMap<String, u32>,
}

impl ResourceNeeds {
    /// No needs: zero CPU, RAM and GPU, no IO weight, no pools.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the CPU need in millicores.
    pub fn with_cpu_millis(mut self, cpu_millis: u32) -> Self {
        self.cpu_millis = cpu_millis;
        self
    }

    /// Set the RAM need in bytes.
    pub fn with_ram_bytes(mut self, ram_bytes: u64) -> Self {
        self.ram_bytes = ram_bytes;
        self
    }

    /// Set the GPU need.
    pub fn with_gpu(mut self, count: u32, min_vram_mib: u64) -> Self {
        self.gpu = GpuNeed::new(count, min_vram_mib);
        self
    }

    /// Set the IO weight.
    pub fn with_io_weight(mut self, weight: u16) -> Self {
        self.io = Some(IoNeed::new(weight));
        self
    }

    /// Ask for `slots` slots of pool `name`.
    pub fn with_pool(mut self, name: impl Into<String>, slots: u32) -> Self {
        self.pools.insert(name.into(), slots);
        self
    }

    /// Needs derived from a stage's declared resource envelope: RAM from the
    /// envelope, the GPU ask only when the stage uses a GPU, and
    /// `cpu_cores` whole cores.
    pub fn from_envelope(env: &ResourceEnvelope, uses_gpu: bool, cpu_cores: u32) -> Self {
        let gpu = if uses_gpu {
            GpuNeed::new(env.gpu.count, env.gpu.min_vram_mib)
        } else {
            GpuNeed::default()
        };
        Self {
            cpu_millis: cpu_cores.saturating_mul(1000),
            ram_bytes: env.ram_bytes,
            gpu,
            io: None,
            pools: BTreeMap::new(),
        }
    }

    /// Check these needs against a capacity. `Err` lists every dimension
    /// that does not fit.
    pub fn fits_within(&self, capacity: &Self) -> Result<(), Vec<String>> {
        let mut over = Vec::new();
        if self.cpu_millis > capacity.cpu_millis {
            over.push(format!(
                "cpu: needs {} cores, capacity {}",
                fmt_cores(self.cpu_millis),
                fmt_cores(capacity.cpu_millis)
            ));
        }
        if self.ram_bytes > capacity.ram_bytes {
            over.push(format!(
                "ram: needs {}, capacity {}",
                fmt_bytes(self.ram_bytes),
                fmt_bytes(capacity.ram_bytes)
            ));
        }
        if self.gpu.count > capacity.gpu.count {
            over.push(format!(
                "gpu: needs {}, capacity {}",
                self.gpu.count, capacity.gpu.count
            ));
        }
        if self.gpu.count > 0 && self.gpu.min_vram_mib > capacity.gpu.min_vram_mib {
            over.push(format!(
                "vram: needs {}, capacity {}",
                fmt_mib(self.gpu.min_vram_mib),
                fmt_mib(capacity.gpu.min_vram_mib)
            ));
        }
        for (name, slots) in &self.pools {
            match capacity.pools.get(name) {
                None => over.push(format!("pool {name}: not configured")),
                Some(cap) if slots > cap => {
                    over.push(format!("pool {name}: needs {slots} slots, capacity {cap}"))
                }
                Some(_) => {}
            }
        }
        if over.is_empty() { Ok(()) } else { Err(over) }
    }
}

fn fmt_cores(millis: u32) -> String {
    let whole = millis / 1000;
    let frac = millis % 1000;
    if frac == 0 {
        return whole.to_string();
    }
    let digits = format!("{frac:03}");
    format!("{whole}.{}", digits.trim_end_matches('0'))
}

fn fmt_bytes(bytes: u64) -> String {
    const SUFFIXES: [(u64, &str); 4] = [
        (KIB * KIB * KIB * KIB, "T"),
        (KIB * KIB * KIB, "G"),
        (KIB * KIB, "M"),
        (KIB, "K"),
    ];
    if bytes != 0 {
        for (unit, suffix) in SUFFIXES {
            if bytes.is_multiple_of(unit) {
                return format!("{}{suffix}", bytes / unit);
            }
        }
    }
    bytes.to_string()
}

fn fmt_mib(mib: u64) -> String {
    if mib != 0 && mib.is_multiple_of(KIB) {
        format!("{}G", mib / KIB)
    } else {
        format!("{mib}M")
    }
}

impl fmt::Display for ResourceNeeds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cpu={},ram={},gpu={}",
            fmt_cores(self.cpu_millis),
            fmt_bytes(self.ram_bytes),
            self.gpu.count
        )?;
        if self.gpu.min_vram_mib != 0 {
            write!(f, ",vram={}", fmt_mib(self.gpu.min_vram_mib))?;
        }
        if let Some(io) = &self.io {
            write!(f, ",io={}", io.weight)?;
        }
        for (name, slots) in &self.pools {
            if *slots == 1 {
                write!(f, ",pool={name}")?;
            } else {
                write!(f, ",pool={name}:{slots}")?;
            }
        }
        Ok(())
    }
}

fn parse_cores(token: &str, value: &str) -> Result<u32, ParseAdmissionError> {
    let bad = |why: &str| ParseAdmissionError::new(token, why);
    let (whole, frac) = match value.split_once('.') {
        Some((w, f)) => (w, f),
        None => (value, ""),
    };
    if whole.is_empty() && frac.is_empty() {
        return Err(bad("expected decimal cores, e.g. 4 or 0.5"));
    }
    if !whole.chars().all(|c| c.is_ascii_digit()) || !frac.chars().all(|c| c.is_ascii_digit()) {
        return Err(bad("expected decimal cores, e.g. 4 or 0.5"));
    }
    if value.contains('.') && frac.is_empty() {
        return Err(bad("expected digits after the decimal point"));
    }
    if frac.len() > 3 {
        return Err(bad("at most three decimal places (millicores)"));
    }
    let whole: u64 = if whole.is_empty() {
        0
    } else {
        whole.parse().map_err(|_| bad("cores out of range"))?
    };
    let frac_millis: u64 = if frac.is_empty() {
        0
    } else {
        let padded = format!("{frac:0<3}");
        padded.parse().map_err(|_| bad("expected decimal cores"))?
    };
    let millis = whole
        .checked_mul(1000)
        .and_then(|m| m.checked_add(frac_millis))
        .filter(|m| *m <= u64::from(u32::MAX))
        .ok_or_else(|| bad("cores out of range"))?;
    Ok(millis as u32)
}

fn split_number(value: &str) -> (&str, &str) {
    let end = value
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(value.len());
    value.split_at(end)
}

fn parse_bytes(token: &str, value: &str) -> Result<u64, ParseAdmissionError> {
    let bad = |why: &str| ParseAdmissionError::new(token, why);
    let (digits, suffix) = split_number(value);
    if digits.is_empty() {
        return Err(bad("expected a byte count, e.g. 8G or 512M"));
    }
    let n: u64 = digits.parse().map_err(|_| bad("byte count out of range"))?;
    let unit = match suffix {
        "" => 1,
        "K" | "k" => KIB,
        "M" | "m" => KIB * KIB,
        "G" | "g" => KIB * KIB * KIB,
        "T" | "t" => KIB * KIB * KIB * KIB,
        _ => return Err(bad("unknown unit; use K, M, G or T")),
    };
    n.checked_mul(unit)
        .ok_or_else(|| bad("byte count out of range"))
}

fn parse_mib(token: &str, value: &str) -> Result<u64, ParseAdmissionError> {
    let bad = |why: &str| ParseAdmissionError::new(token, why);
    let (digits, suffix) = split_number(value);
    if digits.is_empty() {
        return Err(bad("expected MiB, e.g. 24G or 512M"));
    }
    let n: u64 = digits.parse().map_err(|_| bad("VRAM out of range"))?;
    let unit = match suffix {
        "" | "M" | "m" => 1,
        "G" | "g" => KIB,
        _ => return Err(bad("unknown unit; use M or G")),
    };
    n.checked_mul(unit).ok_or_else(|| bad("VRAM out of range"))
}

fn valid_pool_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

impl FromStr for ResourceNeeds {
    type Err = ParseAdmissionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.trim().is_empty() {
            return Err(ParseAdmissionError::new(s, "empty needs spec"));
        }
        let mut needs = ResourceNeeds::default();
        let mut seen: Vec<&str> = Vec::new();
        for raw in s.split(',') {
            let token = raw.trim();
            let Some((key, value)) = token.split_once('=') else {
                return Err(ParseAdmissionError::new(
                    token,
                    "expected key=value (cpu, ram, gpu, vram, io or pool)",
                ));
            };
            let (key, value) = (key.trim(), value.trim());
            if value.is_empty() {
                return Err(ParseAdmissionError::new(token, "empty value"));
            }
            if key != "pool" {
                if seen.contains(&key) {
                    return Err(ParseAdmissionError::new(token, "duplicate key"));
                }
                seen.push(key);
            }
            match key {
                "cpu" => needs.cpu_millis = parse_cores(token, value)?,
                "ram" => needs.ram_bytes = parse_bytes(token, value)?,
                "gpu" => {
                    needs.gpu.count = value
                        .parse()
                        .map_err(|_| ParseAdmissionError::new(token, "expected a device count"))?
                }
                "vram" => needs.gpu.min_vram_mib = parse_mib(token, value)?,
                "io" => {
                    let weight: u16 = value.parse().map_err(|_| {
                        ParseAdmissionError::new(token, "expected an IO weight 1..=10000")
                    })?;
                    if !(1..=10000).contains(&weight) {
                        return Err(ParseAdmissionError::new(
                            token,
                            "expected an IO weight 1..=10000",
                        ));
                    }
                    needs.io = Some(IoNeed::new(weight));
                }
                "pool" => {
                    let (name, slots) = match value.split_once(':') {
                        Some((name, slots)) => {
                            let slots: u32 = slots.parse().map_err(|_| {
                                ParseAdmissionError::new(token, "expected pool=name:slots")
                            })?;
                            (name, slots)
                        }
                        None => (value, 1),
                    };
                    if !valid_pool_name(name) {
                        return Err(ParseAdmissionError::new(
                            token,
                            "pool names use letters, digits, '_', '-' and '.'",
                        ));
                    }
                    if needs.pools.insert(name.to_string(), slots).is_some() {
                        return Err(ParseAdmissionError::new(token, "duplicate pool"));
                    }
                }
                _ => {
                    return Err(ParseAdmissionError::new(
                        token,
                        "unknown key (cpu, ram, gpu, vram, io or pool)",
                    ));
                }
            }
        }
        Ok(needs)
    }
}

/// The queue class a launch runs in. Interactive work outranks CI, which
/// outranks batch work.
#[non_exhaustive]
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "lowercase")]
pub enum QueueClass {
    /// A person is waiting at a terminal.
    #[default]
    Interactive,
    /// A CI job.
    Ci,
    /// Background work.
    Batch,
}

impl QueueClass {
    /// Priority rank: 0 for interactive, 1 for ci, 2 for batch. Lower runs first.
    pub fn rank(self) -> u8 {
        match self {
            QueueClass::Interactive => 0,
            QueueClass::Ci => 1,
            QueueClass::Batch => 2,
        }
    }

    /// The lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            QueueClass::Interactive => "interactive",
            QueueClass::Ci => "ci",
            QueueClass::Batch => "batch",
        }
    }
}

impl fmt::Display for QueueClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QueueClass {
    type Err = ParseAdmissionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "interactive" => Ok(QueueClass::Interactive),
            "ci" => Ok(QueueClass::Ci),
            "batch" => Ok(QueueClass::Batch),
            _ => Err(ParseAdmissionError::new(
                s,
                "unknown queue class (interactive, ci or batch)",
            )),
        }
    }
}

/// Which kind of limit holds a node back.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HoldKind {
    /// Not enough capacity in the host ledger.
    Capacity,
    /// An ambient host reading (load, free RAM, a busy GPU) is over a rule.
    Ambient,
    /// The node or its job is paused.
    Paused,
    /// A named pool has no free slot.
    Pool,
    /// The target host is unavailable.
    Host,
    /// Higher-priority work is queued ahead.
    Queue,
    /// The owner is at the machine and the node's class waits for them to
    /// leave (docs/HOST_SCHEDULING.md). An external hold: the ticket keeps
    /// its place and reserves nothing.
    Presence,
    /// A job named by `--after` has not finished. An external hold: the
    /// ticket keeps its place and reserves nothing.
    Dependency,
}

/// Which of a hold's numbers are facts of the host that made it, stated
/// where the hold is made (docs/EXPORT_BOUNDARY.md §8): an export shows a
/// hold's reading or limit only when this says the number is a sensor's of
/// the host. The default states none, so a hold whose maker said nothing (an
/// older writer, a new layer) shows neither.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HoldNumbers {
    /// Neither number is the host's own: a sum of live leases, a share, a
    /// count of processes or of queued work, a single process's use, a
    /// command's output, or a hold that does not say.
    #[default]
    Unstated,
    /// The limit is the host's configured cap; the reading sums leases.
    /// Neither leaves: beside the use of the jobs shown, the cap counts the
    /// use of those withheld (docs/EXPORT_BOUNDARY.md §8, R2.7).
    Cap,
    /// The reading is a probe of the whole host (its free memory, its load,
    /// a GPU's memory in use), and the limit is the rule's, drawn from
    /// configuration and such probes only.
    Sensor,
}

impl HoldNumbers {
    /// Whether no number is stated as the host's own.
    pub fn is_unstated(&self) -> bool {
        *self == Self::Unstated
    }
}

/// Why a node is held. `Display` reads
/// `held by <rule>: <current><unit> (limit <cmp> <limit><unit>)`, followed by
/// ` on <host>` and ` - <reason>` when present. A missing reading prints
/// `unreadable`; a hold with neither a reading nor a limit prints only
/// `held by <rule>`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct HoldReason {
    /// The rule or layer that holds the node.
    pub rule: String,
    /// What kind of limit it is.
    pub kind: HoldKind,
    /// The resource the rule reads (for example `ram` or `load`).
    pub resource: String,
    /// The current reading, `None` when it could not be read.
    pub current: Option<f64>,
    /// The limit the reading is compared against.
    pub limit: Option<f64>,
    /// The comparison the reading must satisfy to admit (for example `<=`).
    pub cmp: String,
    /// Unit printed after the reading and the limit (for example `G` or `%`).
    pub unit: String,
    /// Free-text detail.
    pub reason: Option<String>,
    /// The host the reading came from, for remote placement.
    pub host: Option<String>,
    /// When the reading was taken (unix ms).
    pub observed_unix_ms: Option<u64>,
    /// Which of the reading and the limit are the host's own; a line
    /// without it states none.
    #[serde(skip_serializing_if = "HoldNumbers::is_unstated")]
    pub numbers: HoldNumbers,
}

impl Default for HoldReason {
    fn default() -> Self {
        Self::new(String::new(), HoldKind::Capacity)
    }
}

impl HoldReason {
    /// A hold by `rule` of the given kind, with no reading or limit yet.
    pub fn new(rule: impl Into<String>, kind: HoldKind) -> Self {
        Self {
            rule: rule.into(),
            kind,
            resource: String::new(),
            current: None,
            limit: None,
            cmp: "<=".to_string(),
            unit: String::new(),
            reason: None,
            host: None,
            observed_unix_ms: None,
            numbers: HoldNumbers::Unstated,
        }
    }

    /// State which of its numbers are the host's own ([`HoldNumbers`]).
    pub fn with_numbers(mut self, numbers: HoldNumbers) -> Self {
        self.numbers = numbers;
        self
    }

    /// Set the resource name.
    pub fn with_resource(mut self, resource: impl Into<String>) -> Self {
        self.resource = resource.into();
        self
    }

    /// Set the current reading.
    pub fn with_current(mut self, current: f64) -> Self {
        self.current = Some(current);
        self
    }

    /// Set the limit and the comparison it uses.
    pub fn with_limit(mut self, cmp: impl Into<String>, limit: f64) -> Self {
        self.cmp = cmp.into();
        self.limit = Some(limit);
        self
    }

    /// Set the unit.
    pub fn with_unit(mut self, unit: impl Into<String>) -> Self {
        self.unit = unit.into();
        self
    }

    /// Set the free-text reason.
    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }

    /// Set the host.
    pub fn with_host(mut self, host: impl Into<String>) -> Self {
        self.host = Some(host.into());
        self
    }

    /// Set the observation time (unix ms).
    pub fn with_observed_unix_ms(mut self, ms: u64) -> Self {
        self.observed_unix_ms = Some(ms);
        self
    }
}

fn fmt_reading(v: f64) -> String {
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

impl fmt::Display for HoldReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "held by {}", self.rule)?;
        if self.current.is_some() || self.limit.is_some() {
            match self.current {
                Some(c) => write!(f, ": {}{}", fmt_reading(c), self.unit)?,
                None => f.write_str(": unreadable")?,
            }
            if let Some(limit) = self.limit {
                write!(
                    f,
                    " (limit {} {}{})",
                    self.cmp,
                    fmt_reading(limit),
                    self.unit
                )?;
            }
        }
        if let Some(host) = &self.host {
            write!(f, " on {host}")?;
        }
        if let Some(reason) = &self.reason {
            write!(f, " - {reason}")?;
        }
        Ok(())
    }
}

/// Where a node may run. The string form is `local`, `ssh:h1,h2`, `p2p` or
/// `auto`, and it is also the JSON form.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeLaunch {
    /// On this host.
    Local,
    /// Over SSH on one of these hosts.
    Ssh {
        /// Candidate hosts, in preference order.
        hosts: Vec<String>,
    },
    /// On a peer of the p2p mesh.
    P2p,
    /// Wherever placement decides.
    Auto,
}

impl NodeLaunch {
    /// An SSH launch on these hosts.
    pub fn ssh(hosts: Vec<String>) -> Self {
        NodeLaunch::Ssh { hosts }
    }
}

impl fmt::Display for NodeLaunch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NodeLaunch::Local => f.write_str("local"),
            NodeLaunch::Ssh { hosts } => write!(f, "ssh:{}", hosts.join(",")),
            NodeLaunch::P2p => f.write_str("p2p"),
            NodeLaunch::Auto => f.write_str("auto"),
        }
    }
}

impl FromStr for NodeLaunch {
    type Err = ParseAdmissionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "local" => Ok(NodeLaunch::Local),
            "p2p" => Ok(NodeLaunch::P2p),
            "auto" => Ok(NodeLaunch::Auto),
            other => {
                let Some(list) = other.strip_prefix("ssh:") else {
                    return Err(ParseAdmissionError::new(
                        s,
                        "unknown launch (local, ssh:h1,h2, p2p or auto)",
                    ));
                };
                let hosts: Vec<String> = list.split(',').map(|h| h.trim().to_string()).collect();
                if hosts.iter().any(String::is_empty) {
                    return Err(ParseAdmissionError::new(
                        s,
                        "ssh needs a host list, e.g. ssh:h1,h2",
                    ));
                }
                Ok(NodeLaunch::Ssh { hosts })
            }
        }
    }
}

impl Serialize for NodeLaunch {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for NodeLaunch {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

impl JsonSchema for NodeLaunch {
    fn schema_name() -> String {
        "NodeLaunch".to_string()
    }

    fn json_schema(generator: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        String::json_schema(generator)
    }
}

/// Whether a node's result may be cached.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum CachePolicy {
    /// Cache as the stage allows.
    #[default]
    Auto,
    /// Never look up or store a cached result.
    Never,
}

/// What the host granted a node: the concrete resources it may use.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct NodeResources {
    /// Granted CPU in millicores.
    pub cpu_millis: u32,
    /// Granted RAM in bytes.
    pub ram_bytes: u64,
    /// The GPU device indices the node runs on.
    pub gpu_devices: Vec<u32>,
    /// Granted pool slots.
    pub pools: BTreeMap<String, u32>,
}

impl NodeResources {
    /// An empty grant.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the CPU grant.
    pub fn with_cpu_millis(mut self, cpu_millis: u32) -> Self {
        self.cpu_millis = cpu_millis;
        self
    }

    /// Set the RAM grant.
    pub fn with_ram_bytes(mut self, ram_bytes: u64) -> Self {
        self.ram_bytes = ram_bytes;
        self
    }

    /// Set the granted GPU devices.
    pub fn with_gpu_devices(mut self, devices: Vec<u32>) -> Self {
        self.gpu_devices = devices;
        self
    }

    /// Grant `slots` slots of pool `name`.
    pub fn with_pool(mut self, name: impl Into<String>, slots: u32) -> Self {
        self.pools.insert(name.into(), slots);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROUND_TRIPS: [&str; 12] = [
        "cpu=4,ram=8G,gpu=0,pool=4tb",
        "cpu=0,ram=0,gpu=0",
        "cpu=0.5,ram=512M,gpu=0",
        "cpu=1.25,ram=1536M,gpu=1",
        "cpu=16,ram=2T,gpu=2,vram=24G",
        "cpu=2,ram=100,gpu=1,vram=512M",
        "cpu=8,ram=3K,gpu=0,io=500",
        "cpu=0.001,ram=1G,gpu=0,io=10000",
        "cpu=4,ram=8G,gpu=0,pool=a,pool=b:3",
        "cpu=1,ram=7M,gpu=4,vram=1G,io=1,pool=gpu-box.1:2",
        "cpu=4294967.295,ram=16G,gpu=0",
        "cpu=12,ram=64G,gpu=1,vram=10G,pool=4tb:2,pool=nvme",
    ];

    #[test]
    fn fixed_strings_round_trip() {
        for s in ROUND_TRIPS {
            let needs: ResourceNeeds = s.parse().unwrap_or_else(|e| panic!("{s}: {e}"));
            assert_eq!(needs.to_string(), s, "display of {s}");
            let again: ResourceNeeds = needs.to_string().parse().unwrap();
            assert_eq!(again, needs);
        }
    }

    #[test]
    fn parse_reads_each_key() {
        let n: ResourceNeeds = "cpu=0.5,ram=2G,gpu=1,vram=24G,io=200,pool=x:2"
            .parse()
            .unwrap();
        assert_eq!(n.cpu_millis, 500);
        assert_eq!(n.ram_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(n.gpu, GpuNeed::new(1, 24 * 1024));
        assert_eq!(n.io, Some(IoNeed::new(200)));
        assert_eq!(n.pools.get("x"), Some(&2));
        let lower: ResourceNeeds = "ram=8g,vram=512".parse().unwrap();
        assert_eq!(lower.ram_bytes, 8 << 30);
        assert_eq!(lower.gpu.min_vram_mib, 512);
    }

    #[test]
    fn errors_name_their_token() {
        let cases = [
            ("cpu=4,foo=1", "foo=1"),
            ("cpu=4,cpu=2", "cpu=2"),
            ("cpu=", "cpu="),
            ("ram=8X", "ram=8X"),
            ("vram=8T", "vram=8T"),
            ("io=0", "io=0"),
            ("io=10001", "io=10001"),
            ("cpu=1.2345", "cpu=1.2345"),
            ("cpu=abc", "cpu=abc"),
            ("gpu=-1", "gpu=-1"),
            ("pool=a,pool=a", "pool=a"),
            ("pool=bad name", "pool=bad name"),
            ("pool=a:x", "pool=a:x"),
            ("cpu4", "cpu4"),
            ("ram=", "ram="),
        ];
        for (input, token) in cases {
            let err = input.parse::<ResourceNeeds>().expect_err(input);
            assert_eq!(err.token, token, "token for {input}");
            assert!(err.to_string().contains(token), "{err}");
        }
        assert!("".parse::<ResourceNeeds>().is_err());
    }

    #[test]
    fn from_envelope_takes_gpu_only_when_used() {
        let mut env = ResourceEnvelope {
            ram_bytes: 3 << 30,
            ..ResourceEnvelope::default()
        };
        env.gpu.count = 2;
        env.gpu.min_vram_mib = 8000;
        let with = ResourceNeeds::from_envelope(&env, true, 4);
        assert_eq!(with.cpu_millis, 4000);
        assert_eq!(with.ram_bytes, 3 << 30);
        assert_eq!(with.gpu, GpuNeed::new(2, 8000));
        let without = ResourceNeeds::from_envelope(&env, false, 1);
        assert_eq!(without.gpu, GpuNeed::default());
    }

    #[test]
    fn fits_within_lists_each_overrun() {
        let cap = ResourceNeeds::new()
            .with_cpu_millis(4000)
            .with_ram_bytes(8 << 30)
            .with_gpu(1, 24 * 1024)
            .with_pool("a", 2);
        let ok = ResourceNeeds::new().with_cpu_millis(4000).with_pool("a", 2);
        assert_eq!(ok.fits_within(&cap), Ok(()));
        let over = ResourceNeeds::new()
            .with_cpu_millis(4001)
            .with_ram_bytes(9 << 30)
            .with_gpu(2, 48 * 1024)
            .with_pool("a", 3)
            .with_pool("b", 1);
        let errs = over.fits_within(&cap).unwrap_err();
        assert_eq!(errs.len(), 6, "{errs:?}");
    }

    #[test]
    fn queue_class_parses_and_ranks() {
        for (s, c, r) in [
            ("interactive", QueueClass::Interactive, 0),
            ("ci", QueueClass::Ci, 1),
            ("batch", QueueClass::Batch, 2),
        ] {
            assert_eq!(s.parse::<QueueClass>().unwrap(), c);
            assert_eq!(c.to_string(), s);
            assert_eq!(c.rank(), r);
            assert_eq!(serde_json::to_string(&c).unwrap(), format!("\"{s}\""));
        }
        assert_eq!(QueueClass::default(), QueueClass::Interactive);
        assert!(QueueClass::Interactive < QueueClass::Batch);
        assert_eq!("bulk".parse::<QueueClass>().unwrap_err().token, "bulk");
    }

    #[test]
    fn hold_reason_display_goldens() {
        let full = HoldReason::new("ram-free", HoldKind::Ambient)
            .with_resource("ram")
            .with_current(10.5)
            .with_limit(">=", 16.0)
            .with_unit("G");
        assert_eq!(full.to_string(), "held by ram-free: 10.5G (limit >= 16G)");
        let unreadable = HoldReason::new("gpu-idle", HoldKind::Ambient)
            .with_limit("<", 5.0)
            .with_unit("%");
        assert_eq!(
            unreadable.to_string(),
            "held by gpu-idle: unreadable (limit < 5%)"
        );
        let hosted = HoldReason::new("load", HoldKind::Ambient)
            .with_current(7.25)
            .with_limit("<=", 4.0)
            .with_host("box2")
            .with_reason("load average over the CI ceiling");
        assert_eq!(
            hosted.to_string(),
            "held by load: 7.25 (limit <= 4) on box2 - load average over the CI ceiling"
        );
        let bare = HoldReason::new("pause", HoldKind::Paused).with_reason("paused by user");
        assert_eq!(bare.to_string(), "held by pause - paused by user");
    }

    /// AL-W1: a hold states which of its numbers are the host's own, and a
    /// line that says nothing (an older writer's) states none.
    #[test]
    fn a_hold_states_its_numbers_and_an_older_line_states_none() {
        let sensor = HoldReason::new("free_ram", HoldKind::Ambient)
            .with_current(3.5)
            .with_numbers(HoldNumbers::Sensor);
        let json = serde_json::to_string(&sensor).unwrap();
        assert!(json.contains(r#""numbers":"sensor""#), "{json}");
        assert_eq!(serde_json::from_str::<HoldReason>(&json).unwrap(), sensor);
        let cap =
            HoldReason::new("capacity.gpu", HoldKind::Capacity).with_numbers(HoldNumbers::Cap);
        assert!(
            serde_json::to_string(&cap)
                .unwrap()
                .contains(r#""numbers":"cap""#)
        );
        let unstated = HoldReason::new("fair.cap", HoldKind::Queue).with_current(75.0);
        let json = serde_json::to_string(&unstated).unwrap();
        assert!(!json.contains("numbers"), "{json}");
        let older: HoldReason = serde_json::from_str(
            r#"{"rule":"gpu","kind":"ambient","resource":"gpu_largest_proc_mib","current":9800.0,"limit":6144.0}"#,
        )
        .unwrap();
        assert_eq!(older.numbers, HoldNumbers::Unstated);
    }

    #[test]
    fn presence_and_dependency_holds_name_themselves() {
        for (kind, name) in [
            (HoldKind::Presence, "presence"),
            (HoldKind::Dependency, "dependency"),
        ] {
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(json, format!("\"{name}\""));
            assert_eq!(serde_json::from_str::<HoldKind>(&json).unwrap(), kind);
            let hold = HoldReason::new(name, kind).with_reason("waits");
            assert_eq!(hold.to_string(), format!("held by {name} - waits"));
        }
    }

    #[test]
    fn node_launch_round_trips() {
        for s in ["local", "ssh:h1,h2", "ssh:one", "p2p", "auto"] {
            let l: NodeLaunch = s.parse().unwrap();
            assert_eq!(l.to_string(), s);
            let json = serde_json::to_string(&l).unwrap();
            assert_eq!(json, format!("\"{s}\""));
            assert_eq!(serde_json::from_str::<NodeLaunch>(&json).unwrap(), l);
        }
        for bad in ["ssh", "ssh:", "ssh:a,,b", "remote"] {
            assert!(bad.parse::<NodeLaunch>().is_err(), "{bad}");
        }
    }

    #[test]
    fn cache_policy_is_lowercase() {
        assert_eq!(
            serde_json::to_string(&CachePolicy::Never).unwrap(),
            "\"never\""
        );
        assert_eq!(
            serde_json::from_str::<CachePolicy>("\"auto\"").unwrap(),
            CachePolicy::Auto
        );
    }

    #[test]
    fn needs_serde_round_trips() {
        let n = ResourceNeeds::new().with_cpu_millis(1500).with_pool("p", 1);
        let json = serde_json::to_string(&n).unwrap();
        assert_eq!(serde_json::from_str::<ResourceNeeds>(&json).unwrap(), n);
        let partial: ResourceNeeds = serde_json::from_str(r#"{"cpu_millis":2000}"#).unwrap();
        assert_eq!(partial, ResourceNeeds::new().with_cpu_millis(2000));
    }
}
