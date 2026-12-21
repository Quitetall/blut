// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What `blut host show` reads about this host, and what it concludes
//! (docs/HOST_SCHEDULING.md, S1b-host-show).
//!
//! [`collect`] only reads. Every `systemctl` call is a `show` through
//! [`crate::jobs::systemctl_command`] (`$BLUT_SYSTEMCTL` in tests), bounded
//! by [`CALL_TIMEOUT`]:
//!
//! - the user manager's session, app, background and ci slices, and every
//!   `[queue.slices]` target;
//! - the user manager's own cgroup, which names its ancestors in the system
//!   manager (`user.slice`, `user-<uid>.slice`, `user@<uid>.service`), and
//!   those ancestors' `MemoryLow` and `OOMScoreAdjust`, unprivileged;
//! - `systemd-oomd.service`'s state;
//! - the transient `systemd-run` units in `app.slice`.
//!
//! Besides those it reads the installed `systemd-run`'s version, the IO
//! schedulers and `io.cost.qos` under the sysfs root ([`ProbeInputs`]), the
//! live entries of the host ledger ([`crate::broker::ledger::queue_entries`]),
//! and the engine-linked binaries on `PATH` and in `~/.cargo/bin` with the
//! install manifest. It never writes, never runs `sudo`, and reads nothing
//! under `/proc` and no GPU.
//!
//! [`findings`] is pure: the same probe always gives the same findings, so
//! a probe read back from JSON (a fixture) is judged exactly as a live one.
//! Whatever could not be read is `unknown`, never assumed fine.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use blut_types::admission::QueueClass;
use blut_types::queue::{QueueEntry, QueueEntryState};
use serde::{Deserialize, Serialize};

/// The schema tag of `blut host show --json`.
pub(crate) const SCHEMA: &str = "blut.host/v1";

/// The schema tag of the install manifest the H packages write.
pub(crate) const MANIFEST_SCHEMA: &str = "blut.install-manifest/v1";

/// The slices every probe reads, mapped or not.
pub(crate) const STANDARD_SLICES: [&str; 4] =
    ["session.slice", "app.slice", "background.slice", "ci.slice"];

/// The binaries that link the engine and read `broker.toml`.
pub(crate) const ENGINE_BINARIES: [&str; 3] = ["blut", "blut-tui", "blut-web"];

/// The bound on each `systemctl` call.
pub(crate) const CALL_TIMEOUT: Duration = Duration::from_secs(10);

/// What is read of each slice.
const SLICE_PROPERTIES: [&str; 14] = [
    "Id",
    "LoadState",
    "ActiveState",
    "FragmentPath",
    "DropInPaths",
    "CPUWeight",
    "IOWeight",
    "MemoryLow",
    "MemoryHigh",
    "MemorySwapMax",
    "ManagedOOMSwap",
    "ManagedOOMMemoryPressure",
    "ManagedOOMMemoryPressureLimit",
    "ManagedOOMPreference",
];

/// What is read of the user manager's ancestors.
const ANCESTOR_PROPERTIES: [&str; 3] = ["Id", "MemoryLow", "OOMScoreAdjust"];

/// What is read of each loaded service and scope, to find the transient
/// `systemd-run` units in `app.slice`.
const TRANSIENT_PROPERTIES: [&str; 6] = [
    "Id",
    "Description",
    "Slice",
    "Transient",
    "ActiveState",
    "MemoryCurrent",
];

/// Block devices that are not drives: their IO weight means nothing.
const VIRTUAL_DEVICES: [&str; 8] = ["loop", "ram", "zram", "dm-", "md", "nbd", "sr", "fd"];

/// Where [`collect`] reads from.
#[derive(Debug, Clone)]
pub(crate) struct ProbeInputs {
    /// What stands for `/sys`.
    sysfs_root: PathBuf,
    /// Searched in order for [`ENGINE_BINARIES`]: `PATH`, then
    /// `$CARGO_HOME/bin` (default `~/.cargo/bin`).
    bin_dirs: Vec<PathBuf>,
    /// The install manifest.
    manifest: Option<PathBuf>,
}

impl ProbeInputs {
    /// This host: `/sys`, `PATH` and `~/.cargo/bin`, and the install manifest
    /// at `$XDG_STATE_HOME/blut/install-manifest.json` (default
    /// `~/.local/state/blut/install-manifest.json`). No test seam.
    pub(crate) fn host() -> Self {
        let mut bin_dirs: Vec<PathBuf> = std::env::var_os("PATH")
            .map(|path| std::env::split_paths(&path).collect())
            .unwrap_or_default();
        let cargo_home = std::env::var_os("CARGO_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| dirs::home_dir().map(|home| home.join(".cargo")));
        if let Some(cargo_home) = cargo_home {
            bin_dirs.push(cargo_home.join("bin"));
        }
        bin_dirs.retain(|dir| dir.is_absolute());
        let mut seen = BTreeSet::new();
        bin_dirs.retain(|dir| seen.insert(dir.clone()));
        Self {
            sysfs_root: PathBuf::from("/sys"),
            bin_dirs,
            manifest: install_manifest_path(),
        }
    }

    /// Read `/sys` from `root` instead: the `$BLUT_SYSFS_ROOT` seam, which
    /// only read-only CLI entries honour.
    pub(crate) fn with_sysfs_root(mut self, root: PathBuf) -> Self {
        self.sysfs_root = root;
        self
    }
}

/// `$XDG_STATE_HOME/blut/install-manifest.json`, else
/// `~/.local/state/blut/install-manifest.json`.
fn install_manifest_path() -> Option<PathBuf> {
    let state = std::env::var_os("XDG_STATE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| dirs::home_dir().map(|home| home.join(".local").join("state")))?;
    Some(state.join("blut").join("install-manifest.json"))
}

// ── The probe ──────────────────────────────────────────────────────────────

/// Everything `blut host show` read: the body of `blut.host/v1`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct HostProbe {
    /// The installed `systemd-run`'s version; `None` when unknown.
    pub systemd_version: Option<u32>,
    /// What `broker.toml` maps.
    pub broker_config: ConfigView,
    /// The standard slices, then every other `[queue.slices]` target.
    pub slices: Vec<SliceView>,
    /// The user manager and its ancestors in the system manager.
    pub user_manager: UserManagerView,
    /// `systemd-oomd.service`'s `ActiveState`, or `unknown`.
    pub oomd: String,
    /// IO schedulers and iocost.
    pub io: IoView,
    /// Transient `systemd-run` units running in `app.slice`, largest first.
    pub transient_units: Vec<TransientUnit>,
    /// Why the transient units could not be listed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transient_error: Option<String>,
    /// The live ledger entries, grouped by the blut that wrote them.
    pub deciders: Vec<DeciderGroup>,
    /// Why the ledger could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deciders_error: Option<String>,
    /// Engine-linked binaries found.
    pub binaries: Vec<BinaryView>,
    /// The install manifest.
    pub install_manifest: ManifestView,
}

/// The parts of `broker.toml` the findings need.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ConfigView {
    /// The file read; `None` when there is none.
    pub path: Option<PathBuf>,
    /// Why it could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// `[queue.slices]`: class → slice.
    pub slices: BTreeMap<String, String>,
    /// `[queue.class.<class>] oom_score_adjust`: class → value.
    pub oom_score_adjust: BTreeMap<String, u16>,
}

impl ConfigView {
    fn load() -> Self {
        match crate::config::broker::load() {
            Ok(cfg) => {
                let mut view = Self {
                    path: cfg.source.clone(),
                    ..Self::default()
                };
                for class in [QueueClass::Interactive, QueueClass::Ci, QueueClass::Batch] {
                    if let Some(slice) = cfg.queue.slices().for_class(class) {
                        view.slices.insert(class.to_string(), slice.to_string());
                    }
                    if let Some(oom) = cfg
                        .queue
                        .class_settings(class)
                        .and_then(|s| s.oom_score_adjust)
                    {
                        view.oom_score_adjust.insert(class.to_string(), oom);
                    }
                }
                view
            }
            Err(e) => Self {
                path: crate::paths::broker_config_path(),
                error: Some(e.to_string()),
                ..Self::default()
            },
        }
    }

    /// The classes `[queue.slices]` maps to `unit`.
    fn classes_of(&self, unit: &str) -> Vec<String> {
        self.slices
            .iter()
            .filter(|(_, slice)| slice.as_str() == unit)
            .map(|(class, _)| class.clone())
            .collect()
    }
}

/// One slice of the user manager.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct SliceView {
    /// The unit name.
    pub unit: String,
    /// The classes `[queue.slices]` maps to it.
    pub classes: Vec<String>,
    /// One of [`STANDARD_SLICES`].
    pub standard: bool,
    /// The properties as `systemctl --user show` printed them; empty when
    /// unread.
    pub properties: BTreeMap<String, String>,
    /// Why it was not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl SliceView {
    /// A property as printed, when read.
    pub(crate) fn prop(&self, key: &str) -> Option<&str> {
        self.properties.get(key).map(String::as_str)
    }

    /// Why this unit is not a slice with settings of its own: not loaded,
    /// or loaded with neither a unit file nor a drop-in of its own. systemd
    /// then creates it empty, which is what a typo gets. `None` when it
    /// exists or was not read.
    fn missing(&self) -> Option<String> {
        if self.properties.is_empty() {
            return None;
        }
        let load = self.prop("LoadState").unwrap_or("unknown");
        if load != "loaded" {
            return Some(format!("LoadState={load}"));
        }
        let fragment = self.prop("FragmentPath").unwrap_or("");
        let own_dir = format!("{}.d", self.unit);
        let own_drop_in = self
            .prop("DropInPaths")
            .unwrap_or("")
            .split_whitespace()
            .any(|path| {
                Path::new(path)
                    .parent()
                    .and_then(Path::file_name)
                    .is_some_and(|dir| dir == own_dir.as_str())
            });
        (fragment.is_empty() && !own_drop_in)
            .then(|| "no unit file and no drop-in of its own".to_string())
    }
}

/// The user manager's place in the system manager.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct UserManagerView {
    /// The user manager's `ControlGroup`, such as
    /// `/user.slice/user-1000.slice/user@1000.service`.
    pub cgroup: Option<String>,
    /// Each unit on that path, outermost first, as `systemctl show` printed
    /// it.
    pub units: Vec<UnitView>,
    /// Why it was not read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl UserManagerView {
    /// The user manager's own service (`user@<uid>.service`), when read.
    fn service(&self) -> Option<&UnitView> {
        self.units
            .iter()
            .rev()
            .find(|u| u.unit.ends_with(".service"))
    }

    /// The floor of every `OOMScoreAdjust` the user manager can set: its own.
    pub(crate) fn oom_floor(&self) -> Option<i32> {
        self.service()?
            .properties
            .get("OOMScoreAdjust")?
            .parse()
            .ok()
    }
}

/// One unit and the properties read of it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct UnitView {
    /// The unit name.
    pub unit: String,
    /// The properties as printed.
    pub properties: BTreeMap<String, String>,
}

/// IO schedulers and iocost.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct IoView {
    /// `/sys/fs/cgroup/io.cost.qos`: `empty`, `set` or `unknown`.
    pub cost_qos: String,
    /// Its non-empty lines.
    pub cost_qos_lines: Vec<String>,
    /// The drives under `/sys/block`, by name.
    pub devices: Vec<BlockDevice>,
    /// Why `/sys/block` could not be listed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub devices_error: Option<String>,
}

/// One drive.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct BlockDevice {
    /// `nvme0n1`.
    pub name: String,
    /// `MAJ:MIN`, from `/sys/block/<name>/dev`.
    pub dev: Option<String>,
    /// The active IO scheduler, or `unknown`.
    pub scheduler: String,
    /// iocost on this device: `on`, `off` or `unknown`.
    pub iocost: String,
    /// Whether `IOWeight=` acts here: `effective`, `inert` or `unknown`.
    pub io_weight: String,
}

/// A transient `systemd-run` unit in `app.slice`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct TransientUnit {
    /// The unit name.
    pub unit: String,
    /// `MemoryCurrent`, bytes; `None` when not set.
    pub memory_current_bytes: Option<u64>,
    /// `ActiveState`.
    pub active_state: String,
    /// `Description` (`[systemd-run] <command line>`).
    pub description: String,
}

/// The live ledger entries one blut wrote.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct DeciderGroup {
    /// `<version> <code identity>`; `None` for entries without one, which a
    /// blut before 0.4 wrote.
    pub engine: Option<String>,
    /// Waiting tickets.
    pub tickets: u32,
    /// Leases.
    pub leases: u32,
    /// Each entry: `ticket|lease <job>/<node> pid <pid>`.
    pub entries: Vec<String>,
}

/// An engine-linked binary found on this host.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct BinaryView {
    /// `blut`, `blut-tui` or `blut-web`.
    pub name: String,
    /// Where it was found.
    pub path: PathBuf,
    /// Its sha256; `None` when it could not be read.
    pub sha256: Option<String>,
    /// Against the install manifest: `match` (a recorded build), `absent`
    /// (no record has its sha256), `differs` (the record for this path has
    /// another sha256) or `unknown` (unreadable).
    pub manifest: String,
}

/// The install manifest.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct ManifestView {
    /// Where it is read from.
    pub path: Option<PathBuf>,
    /// `present`, `missing` or `unreadable`.
    pub state: String,
    /// How many binaries it records.
    pub entries: usize,
    /// Why it could not be read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The install manifest, as far as `host show` reads it. Other fields are
/// ignored, so the H packages may record more.
#[derive(Debug, Deserialize)]
struct Manifest {
    #[serde(default)]
    schema: Option<String>,
    binaries: Vec<ManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct ManifestEntry {
    #[serde(default)]
    path: Option<PathBuf>,
    sha256: String,
}

/// Read everything `blut host show` reports. Never fails: what cannot be
/// read is recorded as such.
pub(crate) async fn collect(inputs: &ProbeInputs) -> HostProbe {
    let broker_config = ConfigView::load();
    let slices = read_slices(&broker_config).await;
    let user_manager = read_user_manager().await;
    let oomd = read_oomd().await;
    let (transient_units, transient_error) = match read_transient_units().await {
        Ok(units) => (units, None),
        Err(e) => (Vec::new(), Some(e)),
    };
    let sysfs = inputs.sysfs_root.clone();
    let io = tokio::task::spawn_blocking(move || read_io(&sysfs))
        .await
        .unwrap_or_else(|e| IoView {
            cost_qos: "unknown".into(),
            devices_error: Some(e.to_string()),
            ..IoView::default()
        });
    let (deciders, deciders_error) =
        match tokio::task::spawn_blocking(crate::broker::ledger::queue_entries).await {
            Ok(Ok(entries)) => (decider_census(&entries), None),
            Ok(Err(e)) => (Vec::new(), Some(e.to_string())),
            Err(e) => (Vec::new(), Some(e.to_string())),
        };
    let bin_dirs = inputs.bin_dirs.clone();
    let manifest_path = inputs.manifest.clone();
    let (binaries, install_manifest) =
        tokio::task::spawn_blocking(move || read_binaries(&bin_dirs, manifest_path))
            .await
            .unwrap_or_default();
    HostProbe {
        systemd_version: systemd_version().await,
        broker_config,
        slices,
        user_manager,
        oomd,
        io,
        transient_units,
        transient_error,
        deciders,
        deciders_error,
        binaries,
        install_manifest,
    }
}

#[cfg(target_os = "linux")]
async fn systemd_version() -> Option<u32> {
    tokio::task::spawn_blocking(crate::containment::systemd::systemd_run_version)
        .await
        .ok()
        .flatten()
}

#[cfg(not(target_os = "linux"))]
async fn systemd_version() -> Option<u32> {
    None
}

// ── systemctl show ─────────────────────────────────────────────────────────

/// `systemctl [--user] show --property=<properties> [-- <units>]`, parsed
/// into one map per unit, in output order.
async fn systemctl_show(
    user: bool,
    properties: &[&str],
    units: &[String],
) -> Result<Vec<BTreeMap<String, String>>, String> {
    let mut cmd = tokio::process::Command::from(crate::jobs::systemctl_command());
    if user {
        cmd.arg("--user");
    }
    cmd.arg("show")
        .arg(format!("--property={}", properties.join(",")));
    if !units.is_empty() {
        cmd.arg("--").args(units);
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let what = if user {
        "systemctl --user show"
    } else {
        "systemctl show"
    };
    let out = tokio::time::timeout(CALL_TIMEOUT, cmd.output())
        .await
        .map_err(|_| format!("{what}: no answer within {}s", CALL_TIMEOUT.as_secs()))?
        .map_err(|e| format!("{what}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "{what}: exit {}: {}",
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(parse_show(&String::from_utf8_lossy(&out.stdout)))
}

/// The blocks of `systemctl show` output: `Key=Value` lines, one block per
/// unit, blocks separated by an empty line.
fn parse_show(text: &str) -> Vec<BTreeMap<String, String>> {
    let mut blocks = Vec::new();
    let mut block = BTreeMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !block.is_empty() {
                blocks.push(std::mem::take(&mut block));
            }
        } else if let Some((key, value)) = line.split_once('=') {
            block.insert(key.to_string(), value.to_string());
        }
    }
    if !block.is_empty() {
        blocks.push(block);
    }
    blocks
}

/// The block of each of `units`: positional when `systemctl` printed one
/// block per unit (it prints them in the order asked), else by `Id`.
fn blocks_by_unit(
    units: &[String],
    blocks: Vec<BTreeMap<String, String>>,
) -> Vec<BTreeMap<String, String>> {
    if blocks.len() == units.len() {
        return blocks;
    }
    units
        .iter()
        .map(|unit| {
            blocks
                .iter()
                .find(|b| b.get("Id").is_some_and(|id| id == unit))
                .cloned()
                .unwrap_or_default()
        })
        .collect()
}

/// Whether `unit` is a well-formed slice name, safe to hand to `systemctl`.
fn is_slice_name(unit: &str) -> bool {
    unit.strip_suffix(".slice").is_some_and(|stem| {
        !stem.is_empty()
            && stem
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, ':' | '-' | '_' | '.' | '\\'))
    })
}

async fn read_slices(config: &ConfigView) -> Vec<SliceView> {
    let mut views: Vec<SliceView> = STANDARD_SLICES
        .iter()
        .map(|unit| SliceView {
            unit: unit.to_string(),
            classes: config.classes_of(unit),
            standard: true,
            ..SliceView::default()
        })
        .collect();
    for unit in config.slices.values() {
        if !views.iter().any(|v| &v.unit == unit) {
            views.push(SliceView {
                unit: unit.clone(),
                classes: config.classes_of(unit),
                ..SliceView::default()
            });
        }
    }
    let mut asked = Vec::new();
    for view in &mut views {
        if is_slice_name(&view.unit) {
            asked.push(view.unit.clone());
        } else {
            view.error = Some("not a slice unit name".into());
        }
    }
    match systemctl_show(true, &SLICE_PROPERTIES, &asked).await {
        Ok(blocks) => {
            for (unit, mut block) in asked.iter().zip(blocks_by_unit(&asked, blocks)) {
                if let Some(view) = views.iter_mut().find(|v| &v.unit == unit) {
                    if block.is_empty() {
                        view.error = Some("not in systemctl's answer".into());
                    }
                    block.remove("Id");
                    view.properties = block;
                }
            }
        }
        Err(e) => {
            for view in views.iter_mut().filter(|v| v.error.is_none()) {
                view.error = Some(e.clone());
            }
        }
    }
    views
}

async fn read_user_manager() -> UserManagerView {
    let cgroup = match systemctl_show(true, &["ControlGroup"], &[]).await {
        Ok(blocks) => blocks
            .into_iter()
            .next()
            .and_then(|mut b| b.remove("ControlGroup"))
            .filter(|cg| !cg.is_empty()),
        Err(e) => {
            return UserManagerView {
                error: Some(e),
                ..UserManagerView::default()
            };
        }
    };
    let Some(cgroup) = cgroup else {
        return UserManagerView {
            error: Some("the user manager shows no ControlGroup".into()),
            ..UserManagerView::default()
        };
    };
    let units: Vec<String> = cgroup
        .split('/')
        .filter(|part| part.ends_with(".slice") || part.ends_with(".service"))
        .map(str::to_string)
        .collect();
    if units.is_empty() {
        return UserManagerView {
            cgroup: Some(cgroup),
            error: Some("no slice or service on the user manager's cgroup path".into()),
            ..UserManagerView::default()
        };
    }
    match systemctl_show(false, &ANCESTOR_PROPERTIES, &units).await {
        Ok(blocks) => UserManagerView {
            cgroup: Some(cgroup),
            units: units
                .iter()
                .zip(blocks_by_unit(&units, blocks))
                .map(|(unit, mut properties)| {
                    properties.remove("Id");
                    UnitView {
                        unit: unit.clone(),
                        properties,
                    }
                })
                .collect(),
            error: None,
        },
        Err(e) => UserManagerView {
            cgroup: Some(cgroup),
            error: Some(e),
            ..UserManagerView::default()
        },
    }
}

async fn read_oomd() -> String {
    let unit = ["systemd-oomd.service".to_string()];
    systemctl_show(false, &["Id", "ActiveState"], &unit)
        .await
        .ok()
        .and_then(|blocks| blocks.into_iter().next())
        .and_then(|mut b| b.remove("ActiveState"))
        .filter(|state| !state.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

/// Whether a unit in `state` is running, starting or stopping.
fn is_running(state: &str) -> bool {
    matches!(
        state,
        "active" | "activating" | "deactivating" | "reloading" | "refreshing"
    )
}

async fn read_transient_units() -> Result<Vec<TransientUnit>, String> {
    let patterns = ["*.service".to_string(), "*.scope".to_string()];
    let blocks = systemctl_show(true, &TRANSIENT_PROPERTIES, &patterns).await?;
    let mut units: Vec<TransientUnit> = blocks
        .into_iter()
        .filter(|b| {
            b.get("Slice").is_some_and(|s| s == "app.slice")
                && b.get("Transient").is_some_and(|t| t == "yes")
                && b.get("Description")
                    .is_some_and(|d| d.starts_with("[systemd-run]"))
                && b.get("ActiveState").is_some_and(|s| is_running(s))
        })
        .map(|mut b| TransientUnit {
            unit: b.remove("Id").unwrap_or_default(),
            memory_current_bytes: b.get("MemoryCurrent").and_then(|m| m.parse().ok()),
            active_state: b.remove("ActiveState").unwrap_or_default(),
            description: b.remove("Description").unwrap_or_default(),
        })
        .collect();
    units.sort_by(|a, b| {
        b.memory_current_bytes
            .cmp(&a.memory_current_bytes)
            .then_with(|| a.unit.cmp(&b.unit))
    });
    Ok(units)
}

// ── sysfs ──────────────────────────────────────────────────────────────────

/// The active scheduler in a `queue/scheduler` file: the bracketed one, or
/// the only one listed.
fn parse_scheduler(text: &str) -> Option<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if let Some(active) = words
        .iter()
        .find_map(|w| w.strip_prefix('[').and_then(|w| w.strip_suffix(']')))
    {
        return Some(active.to_string());
    }
    match words.as_slice() {
        [only] => Some((*only).to_string()),
        _ => None,
    }
}

/// iocost on device `dev` (`MAJ:MIN`) per the lines of `io.cost.qos`.
fn iocost_of(dev: Option<&str>, cost_qos: &str, lines: &[String]) -> &'static str {
    let Some(dev) = dev.filter(|_| cost_qos != "unknown") else {
        return "unknown";
    };
    let enabled = lines.iter().any(|line| {
        let mut words = line.split_whitespace();
        words.next() == Some(dev) && words.any(|w| w == "enable=1")
    });
    if enabled { "on" } else { "off" }
}

/// Whether `IOWeight=` acts on a device: BFQ or iocost makes it effective;
/// another scheduler with iocost off makes it inert; anything unread leaves
/// it unknown.
fn io_weight_of(scheduler: &str, iocost: &str) -> &'static str {
    if scheduler == "bfq" || iocost == "on" {
        "effective"
    } else if scheduler == "unknown" || iocost == "unknown" {
        "unknown"
    } else {
        "inert"
    }
}

fn read_io(sysfs: &Path) -> IoView {
    let mut io = IoView::default();
    match std::fs::read_to_string(sysfs.join("fs").join("cgroup").join("io.cost.qos")) {
        Ok(text) => {
            io.cost_qos_lines = text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string)
                .collect();
            io.cost_qos = if io.cost_qos_lines.is_empty() {
                "empty".into()
            } else {
                "set".into()
            };
        }
        Err(_) => io.cost_qos = "unknown".into(),
    }
    let block = sysfs.join("block");
    let names = match std::fs::read_dir(&block) {
        Ok(entries) => {
            let mut names: Vec<String> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|name| !VIRTUAL_DEVICES.iter().any(|p| name.starts_with(p)))
                .collect();
            names.sort();
            names
        }
        Err(e) => {
            io.devices_error = Some(format!("/sys/block: {e}"));
            return io;
        }
    };
    for name in names {
        let dir = block.join(&name);
        let scheduler = std::fs::read_to_string(dir.join("queue").join("scheduler"))
            .ok()
            .and_then(|text| parse_scheduler(&text))
            .unwrap_or_else(|| "unknown".into());
        let dev = std::fs::read_to_string(dir.join("dev"))
            .ok()
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty());
        let iocost = iocost_of(dev.as_deref(), &io.cost_qos, &io.cost_qos_lines);
        io.devices.push(BlockDevice {
            io_weight: io_weight_of(&scheduler, iocost).into(),
            iocost: iocost.into(),
            name,
            dev,
            scheduler,
        });
    }
    io
}

// ── The ledger ─────────────────────────────────────────────────────────────

/// The live ledger entries grouped by the blut that wrote them, entries
/// without an engine (before 0.4) first.
fn decider_census(entries: &[QueueEntry]) -> Vec<DeciderGroup> {
    let mut groups: BTreeMap<Option<String>, DeciderGroup> = BTreeMap::new();
    for entry in entries {
        let group = groups
            .entry(entry.engine.clone())
            .or_insert_with(|| DeciderGroup {
                engine: entry.engine.clone(),
                ..DeciderGroup::default()
            });
        let kind = match entry.state {
            QueueEntryState::Leased => {
                group.leases += 1;
                "lease"
            }
            _ => {
                group.tickets += 1;
                "ticket"
            }
        };
        let pid = entry.pid.map_or_else(|| "?".into(), |p| p.to_string());
        group.entries.push(format!(
            "{kind} {}/{} pid {pid}",
            entry.job_id, entry.node_idx
        ));
    }
    groups.into_values().collect()
}

// ── Binaries ───────────────────────────────────────────────────────────────

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(faster_hex::hex_string(&hasher.finalize()))
}

fn read_manifest(path: Option<PathBuf>) -> (ManifestView, Vec<ManifestEntry>) {
    let view = |path: Option<PathBuf>, state: &str, error: Option<String>| ManifestView {
        path,
        state: state.into(),
        entries: 0,
        error,
    };
    let Some(path) = path else {
        return (
            view(None, "missing", Some("no home directory".into())),
            Vec::new(),
        );
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return (view(Some(path), "missing", None), Vec::new());
        }
        Err(e) => {
            return (
                view(Some(path), "unreadable", Some(e.to_string())),
                Vec::new(),
            );
        }
    };
    let parsed = serde_json::from_str::<Manifest>(&text)
        .map_err(|e| e.to_string())
        .and_then(|m| match m.schema.as_deref() {
            None | Some(MANIFEST_SCHEMA) => Ok(m),
            Some(other) => Err(format!("schema {other}, expected {MANIFEST_SCHEMA}")),
        });
    match parsed {
        Ok(manifest) => {
            let mut present = view(Some(path), "present", None);
            present.entries = manifest.binaries.len();
            (present, manifest.binaries)
        }
        Err(e) => (view(Some(path), "unreadable", Some(e)), Vec::new()),
    }
}

fn read_binaries(
    bin_dirs: &[PathBuf],
    manifest_path: Option<PathBuf>,
) -> (Vec<BinaryView>, ManifestView) {
    let (manifest, recorded) = read_manifest(manifest_path);
    let mut binaries: Vec<BinaryView> = Vec::new();
    for name in ENGINE_BINARIES {
        let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
        for dir in bin_dirs {
            let path = dir.join(&file);
            if !is_executable(&path) || binaries.iter().any(|b| b.path == path) {
                continue;
            }
            let sha256 = sha256_file(&path).ok();
            let status = match &sha256 {
                None => "unknown",
                Some(sum) if recorded.iter().any(|r| r.sha256.eq_ignore_ascii_case(sum)) => "match",
                Some(_) if recorded.iter().any(|r| r.path.as_ref() == Some(&path)) => "differs",
                Some(_) => "absent",
            };
            binaries.push(BinaryView {
                name: name.to_string(),
                path,
                sha256,
                manifest: status.into(),
            });
        }
    }
    (binaries, manifest)
}

// ── Findings ───────────────────────────────────────────────────────────────

/// How much a finding matters. Any `error` makes `blut host show` exit 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Severity {
    /// A fact.
    Info,
    /// A control that does nothing, a state that could not be read, or a
    /// build that may decide differently.
    Warn,
    /// A mapping or setting that cannot work as configured.
    Error,
}

impl Severity {
    /// `info`, `warn` or `error`.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warn => "warn",
            Severity::Error => "error",
        }
    }
}

/// One conclusion, with what it rests on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Finding {
    /// A stable id, such as `slice.missing`.
    pub id: String,
    /// How much it matters.
    pub severity: Severity,
    /// What it means.
    pub message: String,
    /// What was read, as `<source>: <value>`.
    pub evidence: Vec<String>,
}

fn finding(id: &str, severity: Severity, message: String, evidence: Vec<String>) -> Finding {
    Finding {
        id: id.to_string(),
        severity,
        message,
        evidence,
    }
}

/// `blut host show --json`: the probe and its findings.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct Report {
    /// [`SCHEMA`].
    pub schema: &'static str,
    /// What was read.
    #[serde(flatten)]
    pub probe: HostProbe,
    /// What it means.
    pub findings: Vec<Finding>,
}

impl Report {
    /// The report of `probe`.
    pub(crate) fn of(probe: HostProbe) -> Self {
        let findings = findings(&probe);
        Self {
            schema: SCHEMA,
            probe,
            findings,
        }
    }

    /// How many findings have `severity`.
    pub(crate) fn count(&self, severity: Severity) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == severity)
            .count()
    }
}

/// `a`, `a and b`, `a, b and c`.
fn and_list(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [init @ .., last] => format!("{} and {last}", init.join(", ")),
    }
}

/// What `blut doctor` asks of the user manager: whether it answers at all
/// (`Err` with why not), and the findings about the standard slices and
/// every `[queue.slices]` target. Reads only, as [`collect`] does.
pub(crate) async fn slice_check() -> Result<Vec<Finding>, String> {
    systemctl_show(true, &["Version"], &[]).await?;
    let broker_config = ConfigView::load();
    let slices = read_slices(&broker_config).await;
    let probe = HostProbe {
        broker_config,
        slices,
        ..HostProbe::default()
    };
    let mut out = Vec::new();
    slice_findings(&probe, &mut out);
    Ok(out)
}

/// Everything `probe` shows, in a fixed order: the config, systemd, the
/// slices, memory protection, OOM, IO, transient units, deciders, binaries.
pub(crate) fn findings(probe: &HostProbe) -> Vec<Finding> {
    let mut out = Vec::new();
    config_findings(probe, &mut out);
    match probe.systemd_version {
        Some(v) => out.push(finding(
            "systemd.version",
            Severity::Info,
            format!("systemd {v}"),
            vec![format!("systemd-run --version: systemd {v}")],
        )),
        None => out.push(finding(
            "systemd.version",
            Severity::Warn,
            "systemd version unknown: systemd-run --version gave none".into(),
            Vec::new(),
        )),
    }
    slice_findings(probe, &mut out);
    memory_low_findings(probe, &mut out);
    oom_findings(probe, &mut out);
    io_findings(probe, &mut out);
    transient_findings(probe, &mut out);
    decider_findings(probe, &mut out);
    binary_findings(probe, &mut out);
    out
}

fn config_findings(probe: &HostProbe, out: &mut Vec<Finding>) {
    let cfg = &probe.broker_config;
    let path = cfg
        .path
        .as_ref()
        .map_or_else(|| "broker.toml".to_string(), |p| p.display().to_string());
    if let Some(error) = &cfg.error {
        out.push(finding(
            "config.unreadable",
            Severity::Error,
            format!("{path} cannot be read: the slice mapping and class settings are unknown"),
            vec![error.clone()],
        ));
    } else if cfg.path.is_none() {
        out.push(finding(
            "config.none",
            Severity::Info,
            "no broker.toml: host admission is off, and only the standard slices are read".into(),
            Vec::new(),
        ));
    }
}

fn slice_findings(probe: &HostProbe, out: &mut Vec<Finding>) {
    for slice in &probe.slices {
        let mapped = !slice.classes.is_empty();
        let mut evidence: Vec<String> = slice
            .classes
            .iter()
            .map(|class| format!("broker.toml [queue.slices] {class} = \"{}\"", slice.unit))
            .collect();
        if let Some(error) = &slice.error {
            let (severity, what) = if mapped {
                (Severity::Error, "where its classes run is unknown")
            } else {
                (Severity::Warn, "its settings are unknown")
            };
            evidence.push(format!("systemctl --user show {}: {error}", slice.unit));
            out.push(finding(
                "slice.unreadable",
                severity,
                format!("{} could not be read: {what}", slice.unit),
                evidence,
            ));
            continue;
        }
        let Some(why) = slice.missing() else {
            continue;
        };
        evidence.push(format!(
            "systemctl --user show {}: LoadState={}, FragmentPath={}, DropInPaths={}",
            slice.unit,
            slice.prop("LoadState").unwrap_or(""),
            slice.prop("FragmentPath").unwrap_or(""),
            slice.prop("DropInPaths").unwrap_or(""),
        ));
        if mapped {
            out.push(finding(
                "slice.missing",
                Severity::Error,
                format!(
                    "{} (class {}) does not exist ({why}): a typo? systemd-run would create it empty, without settings",
                    slice.unit,
                    slice.classes.join(", ")
                ),
                evidence,
            ));
        } else {
            // ci.slice is the owner's own; the other three come with systemd.
            let severity = if slice.unit == "ci.slice" {
                Severity::Info
            } else {
                Severity::Warn
            };
            out.push(finding(
                "slice.absent",
                severity,
                format!("{} does not exist in the user manager ({why})", slice.unit),
                evidence,
            ));
        }
    }
}

fn memory_low_findings(probe: &HostProbe, out: &mut Vec<Finding>) {
    let manager = &probe.user_manager;
    if let Some(error) = &manager.error {
        out.push(finding(
            "memory_low.unknown",
            Severity::Warn,
            "whether MemoryLow on user slices acts is unknown: the user manager's ancestors could not be read".into(),
            vec![error.clone()],
        ));
        return;
    }
    let mut zero = Vec::new();
    let mut unread = Vec::new();
    let mut evidence = Vec::new();
    for unit in &manager.units {
        let low = unit.properties.get("MemoryLow").map(String::as_str);
        evidence.push(format!(
            "systemctl show {}: MemoryLow={}",
            unit.unit,
            low.unwrap_or("unknown")
        ));
        match low {
            Some("0") => zero.push(unit.unit.clone()),
            Some(v) if v == "infinity" || v.parse::<u64>().is_ok() => {}
            _ => unread.push(unit.unit.clone()),
        }
    }
    let protected: Vec<String> = probe
        .slices
        .iter()
        .filter(|s| {
            s.prop("MemoryLow")
                .and_then(|v| v.parse::<u64>().ok())
                .is_some_and(|v| v > 0)
        })
        .map(|s| s.unit.clone())
        .collect();
    if !zero.is_empty() {
        // Protection is bounded by every ancestor's: one 0 voids it below.
        let (severity, subject) = if protected.is_empty() {
            (Severity::Info, "MemoryLow on user slices".to_string())
        } else {
            (
                Severity::Warn,
                format!("MemoryLow on {}", and_list(&protected)),
            )
        };
        out.push(finding(
            "memory_low.inert",
            severity,
            format!(
                "{subject} has no effect: {} {} MemoryLow=0",
                and_list(&zero),
                if zero.len() == 1 { "has" } else { "have" }
            ),
            evidence,
        ));
    } else if !unread.is_empty() || manager.units.is_empty() {
        out.push(finding(
            "memory_low.unknown",
            Severity::Warn,
            format!(
                "whether MemoryLow on user slices acts is unknown: MemoryLow of {} unread",
                if unread.is_empty() {
                    "the ancestors".to_string()
                } else {
                    and_list(&unread)
                }
            ),
            evidence,
        ));
    } else {
        out.push(finding(
            "memory_low.ancestors",
            Severity::Info,
            "every ancestor of the user manager has MemoryLow above 0".into(),
            evidence,
        ));
    }
}

fn oom_findings(probe: &HostProbe, out: &mut Vec<Finding>) {
    let manager = &probe.user_manager;
    let service = manager.service().map(|s| s.unit.clone());
    match (manager.oom_floor(), service) {
        (Some(floor), Some(service)) => {
            let read = format!("systemctl show {service}: OOMScoreAdjust={floor}");
            out.push(finding(
                "oom.floor",
                Severity::Info,
                format!(
                    "{service} OOMScoreAdjust={floor}: no unit this user manager starts can go below it"
                ),
                vec![read.clone()],
            ));
            for (class, value) in &probe.broker_config.oom_score_adjust {
                if i32::from(*value) < floor {
                    out.push(finding(
                        "oom.below_floor",
                        Severity::Error,
                        format!(
                            "class {class} asks for OOMScoreAdjust={value}, below the user manager's floor {floor}: an unprivileged user manager cannot set it"
                        ),
                        vec![
                            format!("broker.toml [queue.class.{class}] oom_score_adjust = {value}"),
                            read.clone(),
                        ],
                    ));
                }
            }
        }
        _ => out.push(finding(
            "oom.floor",
            Severity::Warn,
            "the user manager's OOMScoreAdjust floor is unknown".into(),
            manager.error.iter().cloned().collect(),
        )),
    }
    let managed: Vec<String> = probe
        .slices
        .iter()
        .filter(|s| {
            ["ManagedOOMSwap", "ManagedOOMMemoryPressure"]
                .iter()
                .any(|key| s.prop(key) == Some("kill"))
        })
        .map(|s| s.unit.clone())
        .collect();
    let evidence = vec![format!(
        "systemctl show systemd-oomd.service: ActiveState={}",
        probe.oomd
    )];
    let (id, severity, message) = match probe.oomd.as_str() {
        "active" => (
            "oomd.active",
            Severity::Info,
            "systemd-oomd is active: ManagedOOM* settings act".to_string(),
        ),
        "unknown" => (
            "oomd.unknown",
            Severity::Warn,
            "systemd-oomd's state is unknown, so whether ManagedOOM* settings act is unknown"
                .to_string(),
        ),
        state if managed.is_empty() => (
            "oomd.inactive",
            Severity::Info,
            format!("systemd-oomd is {state}: ManagedOOM* settings would have no effect"),
        ),
        state => (
            "oomd.inactive",
            Severity::Warn,
            format!(
                "ManagedOOM* on {} has no effect: systemd-oomd is {state}",
                and_list(&managed)
            ),
        ),
    };
    out.push(finding(id, severity, message, evidence));
}

fn io_findings(probe: &HostProbe, out: &mut Vec<Finding>) {
    let io = &probe.io;
    let qos = match io.cost_qos.as_str() {
        "unknown" => "/sys/fs/cgroup/io.cost.qos: unknown (unreadable)".to_string(),
        "empty" => "/sys/fs/cgroup/io.cost.qos: empty".to_string(),
        _ => format!(
            "/sys/fs/cgroup/io.cost.qos: {}",
            io.cost_qos_lines.join("; ")
        ),
    };
    if let Some(error) = &io.devices_error {
        out.push(finding(
            "io.weight_unknown",
            Severity::Warn,
            "whether IOWeight acts is unknown: the drives could not be listed".into(),
            vec![error.clone(), qos],
        ));
        return;
    }
    if io.devices.is_empty() {
        out.push(finding(
            "io.weight_unknown",
            Severity::Warn,
            "whether IOWeight acts is unknown: no drive under /sys/block".into(),
            vec![qos],
        ));
        return;
    }
    let read = |d: &BlockDevice| {
        let scheduler = if d.scheduler == "unknown" {
            "unknown (unreadable)"
        } else {
            d.scheduler.as_str()
        };
        format!("/sys/block/{}/queue/scheduler: {scheduler}", d.name)
    };
    let with = |verdict: &str| -> Vec<&BlockDevice> {
        io.devices
            .iter()
            .filter(|d| d.io_weight == verdict)
            .collect()
    };
    let evidence = |devices: &[&BlockDevice]| -> Vec<String> {
        devices
            .iter()
            .map(|d| read(d))
            .chain(std::iter::once(qos.clone()))
            .collect()
    };
    let inert = with("inert");
    if !inert.is_empty() {
        let names: Vec<String> = inert.iter().map(|d| d.name.clone()).collect();
        let schedulers: BTreeSet<&str> = inert.iter().map(|d| d.scheduler.as_str()).collect();
        out.push(finding(
            "io.weight_inert",
            Severity::Warn,
            format!(
                "IOWeight has no effect on {}: scheduler {} and iocost off",
                and_list(&names),
                schedulers.into_iter().collect::<Vec<_>>().join("/")
            ),
            evidence(&inert),
        ));
    }
    let unknown = with("unknown");
    if !unknown.is_empty() {
        let names: Vec<String> = unknown.iter().map(|d| d.name.clone()).collect();
        out.push(finding(
            "io.weight_unknown",
            Severity::Warn,
            format!(
                "whether IOWeight acts on {} is unknown: a sysfs file could not be read",
                and_list(&names)
            ),
            evidence(&unknown),
        ));
    }
    let effective = with("effective");
    if !effective.is_empty() {
        let names: Vec<String> = effective
            .iter()
            .map(|d| {
                let by = if d.iocost == "on" { "iocost" } else { "bfq" };
                format!("{} ({by})", d.name)
            })
            .collect();
        out.push(finding(
            "io.weight_effective",
            Severity::Info,
            format!("IOWeight acts on {}", and_list(&names)),
            evidence(&effective),
        ));
    }
}

fn transient_findings(probe: &HostProbe, out: &mut Vec<Finding>) {
    if let Some(error) = &probe.transient_error {
        out.push(finding(
            "app_slice.unknown",
            Severity::Warn,
            "the transient units in app.slice could not be listed".into(),
            vec![error.clone()],
        ));
        return;
    }
    let units = &probe.transient_units;
    let Some(largest) = units.first() else {
        return;
    };
    out.push(finding(
        "app_slice.transient",
        Severity::Info,
        format!(
            "{} systemd-run unit{} in app.slice, outside every queue class; the largest is {} ({})",
            units.len(),
            if units.len() == 1 { "" } else { "s" },
            largest.unit,
            largest
                .memory_current_bytes
                .map_or_else(|| "memory unknown".into(), approx_bytes)
        ),
        units
            .iter()
            .map(|u| {
                let memory = u
                    .memory_current_bytes
                    .map_or_else(|| "[not set]".into(), |m| m.to_string());
                format!("systemctl --user show {}: MemoryCurrent={memory}", u.unit)
            })
            .collect(),
    ));
}

fn decider_findings(probe: &HostProbe, out: &mut Vec<Finding>) {
    if let Some(error) = &probe.deciders_error {
        out.push(finding(
            "decider.unreadable",
            Severity::Error,
            "the host ledger could not be read, so which blut decides is unknown".into(),
            vec![error.clone()],
        ));
        return;
    }
    let groups = &probe.deciders;
    let plural = |n: u32, word: &str| format!("{n} {word}{}", if n == 1 { "" } else { "s" });
    let census = if groups.is_empty() {
        "no live ledger entries".to_string()
    } else {
        format!(
            "live ledger entries by engine: {}",
            groups
                .iter()
                .map(|g| format!(
                    "{} ({}, {})",
                    g.engine.as_deref().unwrap_or("no engine"),
                    plural(g.tickets, "ticket"),
                    plural(g.leases, "lease"),
                ))
                .collect::<Vec<_>>()
                .join("; ")
        )
    };
    out.push(finding(
        "decider.census",
        Severity::Info,
        census,
        Vec::new(),
    ));
    for group in groups.iter().filter(|g| g.engine.is_none()) {
        out.push(finding(
            "decider.pre_0_4",
            Severity::Warn,
            "pre-0.4 decider active (ignores [queue.class|policy] and [presence])".into(),
            group
                .entries
                .iter()
                .map(|e| format!("ledger {e}: no engine"))
                .collect(),
        ));
    }
}

fn binary_findings(probe: &HostProbe, out: &mut Vec<Finding>) {
    let manifest = &probe.install_manifest;
    let manifest_path = manifest.path.as_ref().map_or_else(
        || "install manifest".to_string(),
        |p| p.display().to_string(),
    );
    let state = format!(
        "{manifest_path}: {}",
        manifest.error.as_deref().unwrap_or(&manifest.state)
    );
    match manifest.state.as_str() {
        "missing" => out.push(finding(
            "manifest.missing",
            Severity::Info,
            "no install manifest: no engine-linked binary here is a recorded build".into(),
            vec![state.clone()],
        )),
        "unreadable" => out.push(finding(
            "manifest.unreadable",
            Severity::Warn,
            "the install manifest cannot be read: no engine-linked binary here is a recorded build"
                .into(),
            vec![state.clone()],
        )),
        _ => {}
    }
    if probe.binaries.is_empty() {
        out.push(finding(
            "binary.none",
            Severity::Info,
            "no engine-linked binary (blut, blut-tui, blut-web) on PATH or in ~/.cargo/bin".into(),
            Vec::new(),
        ));
    }
    for binary in &probe.binaries {
        let path = binary.path.display().to_string();
        let sha = binary.sha256.as_deref().unwrap_or("unreadable");
        let evidence = vec![format!("{path}: sha256 {sha}"), state.clone()];
        let (id, severity, message) = match binary.manifest.as_str() {
            "match" => (
                "binary.known",
                Severity::Info,
                format!("{path}: a build the install manifest records"),
            ),
            "differs" => (
                "binary.unknown_build",
                Severity::Warn,
                format!(
                    "{path}: unknown build (may be pre-0.4); the install manifest records another sha256 at this path"
                ),
            ),
            "absent" => (
                "binary.unknown_build",
                Severity::Warn,
                format!("{path}: unknown build (may be pre-0.4)"),
            ),
            _ => (
                "binary.unreadable",
                Severity::Warn,
                format!("{path} could not be read: its build is unknown"),
            ),
        };
        out.push(finding(id, severity, message, evidence));
    }
}

/// `1.7G`, `819M`, `12K`, `512B`: about two significant digits, for
/// display only.
pub(crate) fn approx_bytes(bytes: u64) -> String {
    const UNITS: [(u64, &str); 3] = [(1 << 30, "G"), (1 << 20, "M"), (1 << 10, "K")];
    for (size, unit) in UNITS {
        if bytes >= size {
            let whole = bytes / size;
            let tenth = (bytes % size) * 10 / size;
            return if tenth == 0 || whole >= 10 {
                format!("{whole}{unit}")
            } else {
                format!("{whole}.{tenth}{unit}")
            };
        }
    }
    format!("{bytes}B")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn show_output_parses_into_one_block_per_unit() {
        let text = "Id=a.slice\nLoadState=loaded\nDropInPaths=/x/a.slice.d/1.conf /y/slice.d/2.conf\n\nId=b.slice\nLoadState=not-found\n";
        let blocks = parse_show(text);
        assert_eq!(blocks.len(), 2);
        assert_eq!(
            blocks[0]["DropInPaths"],
            "/x/a.slice.d/1.conf /y/slice.d/2.conf"
        );
        assert_eq!(blocks[1]["LoadState"], "not-found");
        let units = vec!["b.slice".to_string(), "a.slice".into(), "c.slice".into()];
        let matched = blocks_by_unit(&units, blocks);
        assert_eq!(matched[0]["Id"], "b.slice", "by Id when the count differs");
        assert!(matched[2].is_empty(), "a unit systemctl left out");
    }

    #[test]
    fn the_active_scheduler_is_the_bracketed_or_only_one() {
        assert_eq!(
            parse_scheduler("[none] mq-deadline kyber adios bfq\n").as_deref(),
            Some("none")
        );
        assert_eq!(
            parse_scheduler("none mq-deadline [bfq]").as_deref(),
            Some("bfq")
        );
        assert_eq!(parse_scheduler("none\n").as_deref(), Some("none"));
        assert_eq!(parse_scheduler("none bfq"), None, "two and no brackets");
        assert_eq!(parse_scheduler(""), None);
    }

    #[test]
    fn io_weight_is_unknown_unless_every_input_was_read() {
        let lines = vec!["259:0 enable=1 ctrl=user".to_string()];
        assert_eq!(iocost_of(Some("259:0"), "set", &lines), "on");
        assert_eq!(iocost_of(Some("259:3"), "set", &lines), "off");
        assert_eq!(iocost_of(Some("259:3"), "empty", &[]), "off");
        assert_eq!(iocost_of(Some("259:3"), "unknown", &[]), "unknown");
        assert_eq!(iocost_of(None, "empty", &[]), "unknown");
        assert_eq!(io_weight_of("none", "off"), "inert");
        assert_eq!(io_weight_of("bfq", "unknown"), "effective");
        assert_eq!(io_weight_of("none", "on"), "effective");
        assert_eq!(io_weight_of("unknown", "off"), "unknown");
        assert_eq!(io_weight_of("none", "unknown"), "unknown");
    }

    #[test]
    fn a_slice_without_a_file_of_its_own_is_missing() {
        let slice = |props: &[(&str, &str)]| SliceView {
            unit: "ci.slice".into(),
            properties: props
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            ..SliceView::default()
        };
        let generator = "/run/user/1000/systemd/generator/slice.d/10-oomd-per-slice-defaults.conf";
        assert!(
            slice(&[
                ("LoadState", "loaded"),
                ("FragmentPath", ""),
                ("DropInPaths", generator)
            ])
            .missing()
            .is_some(),
            "a typo loads, with only the generic drop-ins"
        );
        assert!(slice(&[("LoadState", "not-found")]).missing().is_some());
        assert!(
            slice(&[
                ("LoadState", "loaded"),
                ("FragmentPath", "/home/u/.config/systemd/user/ci.slice"),
            ])
            .missing()
            .is_none()
        );
        assert!(
            slice(&[
                ("LoadState", "loaded"),
                ("FragmentPath", ""),
                (
                    "DropInPaths",
                    "/home/u/.config/systemd/user/ci.slice.d/50.conf"
                ),
            ])
            .missing()
            .is_none(),
            "a drop-in of its own defines it"
        );
        assert!(slice(&[]).missing().is_none(), "unread is not missing");
    }

    #[test]
    fn slice_names_are_checked_before_systemctl_sees_them() {
        assert!(is_slice_name("ci.slice"));
        assert!(is_slice_name("ci-batch.slice"));
        assert!(!is_slice_name("ci-slice"));
        assert!(!is_slice_name(".slice"));
        assert!(!is_slice_name("ci slice.slice"));
    }

    #[test]
    fn approximate_sizes_read_well() {
        assert_eq!(approx_bytes(42_949_672_960), "40G");
        assert_eq!(approx_bytes(1_818_624), "1.7M");
        assert_eq!(approx_bytes(858_841_088), "819M");
        assert_eq!(approx_bytes(512), "512B");
    }
}
