// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The changes `blut host setup` would make, as a plan it prints before
//! anything is written (docs/HOST_SCHEDULING.md, S1c-host-setup).
//!
//! [`plan`] is pure: the same probe, `[protect]` and files on disk always give
//! the same plan, byte for byte, and the same `plan sha256`. For each
//! `[protect."<unit>.slice"]` it renders the drop-in
//! `<unit dir>/<unit>.d/50-blut-host.conf`, its unified diff against the file
//! on disk and a before/after property table, then the warnings `blut host
//! show` gives about controls that would not act, and the root layer: the
//! system-manager drop-ins that make `MemoryLow` act, printed as text and
//! never run.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::probe::{self, HostProbe};
use crate::config::broker::protect::ProtectConfig;

/// The drop-in file name, in every `<unit>.d` directory the setup writes.
pub(crate) const DROP_IN: &str = "50-blut-host.conf";

/// The schema tag of `blut host setup --json`.
pub(crate) const SCHEMA: &str = "blut.host-setup-plan/v1";

/// Where the system manager's drop-ins go.
const SYSTEM_UNIT_DIR: &str = "/etc/systemd/system";

/// The undo command every written file names.
pub(crate) const UNDO: &str = "blut host setup --undo";

/// The drop-in of `unit` under `unit_dir`.
pub(crate) fn drop_in_path(unit_dir: &Path, unit: &str) -> PathBuf {
    unit_dir.join(format!("{unit}.d")).join(DROP_IN)
}

/// What is on disk now: the user unit directory and the current text of each
/// drop-in the plan would write. A path without an entry has no file.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct OnDisk {
    /// `~/.config/systemd/user` (`$XDG_CONFIG_HOME/systemd/user`).
    pub unit_dir: PathBuf,
    /// Path → current text.
    pub current: BTreeMap<PathBuf, String>,
}

impl OnDisk {
    /// Read the current drop-in of every slice `cfg` protects.
    pub(crate) fn read(unit_dir: &Path, cfg: &ProtectConfig) -> anyhow::Result<Self> {
        let mut current = BTreeMap::new();
        for (unit, _) in cfg.slices() {
            let path = drop_in_path(unit_dir, unit);
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    current.insert(path, text);
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => anyhow::bail!("read {}: {e}", path.display()),
            }
        }
        Ok(Self {
            unit_dir: unit_dir.to_path_buf(),
            current,
        })
    }
}

/// What `--apply` would do to one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Change {
    /// No file there yet.
    Create,
    /// A file with other text is there.
    Replace,
    /// The file already has this text.
    Unchanged,
}

impl Change {
    fn as_str(self) -> &'static str {
        match self {
            Change::Create => "create",
            Change::Replace => "replace",
            Change::Unchanged => "unchanged",
        }
    }
}

/// One drop-in of the user manager.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct FilePlan {
    /// The slice.
    pub unit: String,
    /// `<unit dir>/<unit>.d/50-blut-host.conf`.
    pub path: PathBuf,
    /// What `--apply` does to it.
    pub change: Change,
    /// The text it would hold.
    pub text: String,
    /// Its sha256.
    pub sha256: String,
    /// The text on disk now; `None` when there is no file.
    #[serde(skip)]
    pub current: Option<String>,
    /// The sha256 of the text on disk now.
    pub current_sha256: Option<String>,
    /// The unified diff from the file on disk; empty when unchanged.
    pub diff: String,
    /// Each property: as `systemctl --user show` read it, and as planned.
    pub properties: Vec<PropertyRow>,
}

/// One row of a property table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct PropertyRow {
    /// The property.
    pub property: String,
    /// The value now: `-` when not set, `?` when not read.
    pub before: String,
    /// The value planned.
    pub after: String,
}

/// A control the plan sets that would not act (or might not), from the
/// findings of `blut host show` or the plan itself.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Warning {
    /// The finding id.
    pub id: String,
    /// What it means.
    pub message: String,
}

/// The system manager's part, printed and never run.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(crate) struct RootLayer {
    /// The `MemoryLow` the root drop-ins set: the exact sum of the user-level
    /// `MemoryLow` values. `None` when no slice sets `MemoryLow`.
    pub memory_low: Option<String>,
    /// The drop-ins.
    pub files: Vec<RootFile>,
    /// The commands that install them, for the owner to run.
    pub commands: Vec<String>,
    /// Optional items, each with its risk.
    pub optional: Vec<RootItem>,
    /// Why part of it could not be planned.
    pub notes: Vec<String>,
}

/// One drop-in of the system manager.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct RootFile {
    /// The unit it applies to.
    pub unit: String,
    /// `/etc/systemd/system/<unit>.d/50-blut-host.conf`.
    pub path: String,
    /// Its text.
    pub text: String,
}

/// An optional root item.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct RootItem {
    /// A stable id: `oomd` or `iocost`.
    pub id: String,
    /// What it does.
    pub what: String,
    /// The commands.
    pub commands: Vec<String>,
    /// What can go wrong.
    pub risk: String,
}

/// Everything `blut host setup` would do.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Plan {
    /// [`SCHEMA`].
    pub schema: &'static str,
    /// The user manager's drop-ins, by slice name.
    pub files: Vec<FilePlan>,
    /// Controls that would not act.
    pub warnings: Vec<Warning>,
    /// The system manager's part.
    pub root_layer: RootLayer,
    /// The sha256 of everything above, as JSON.
    pub sha256: String,
}

impl Plan {
    /// Whether `--apply` would write anything.
    pub(crate) fn has_changes(&self) -> bool {
        self.files.iter().any(|f| f.change != Change::Unchanged)
    }
}

/// The hex sha256 of `bytes`.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    faster_hex::hex_string(&Sha256::digest(bytes))
}

/// The text of the drop-in for `unit`.
fn render_drop_in(unit: &str, props: &[(&'static str, String)]) -> String {
    let mut text = format!(
        "# Written by `blut host setup` for {unit} (docs/HOST_SCHEDULING.md, S1c-host-setup).\n\
         # The policy is README-ci.md beside the user units: CPU policy is CPUWeight,\n\
         # never CPUQuota or AllowedCPUs. Change [protect] in broker.toml, not this file:\n\
         # `blut host show` reports an edit here as drift.\n\
         # Undo: {UNDO}\n\
         [Slice]\n"
    );
    for (key, value) in props {
        let _ = writeln!(text, "{key}={value}");
    }
    text
}

/// A property as `systemctl show` printed it, in the units it is configured.
fn before_value(key: &str, raw: Option<&str>) -> String {
    let Some(raw) = raw else {
        return "?".into();
    };
    match raw {
        "" | "[not set]" => "-".into(),
        "infinity" => raw.into(),
        _ if key.starts_with("Memory") => raw.parse::<u64>().map_or_else(
            |_| raw.into(),
            crate::containment::memsize::fmt_bytes_as_memsize,
        ),
        // systemd prints the limit as a fraction of 2^32.
        "0" if key == "ManagedOOMMemoryPressureLimit" => "-".into(),
        _ if key == "ManagedOOMMemoryPressureLimit" => raw.parse::<u64>().map_or_else(
            |_| raw.into(),
            |v| {
                let pct = format!("{:.2}", v as f64 * 100.0 / 4_294_967_296.0);
                format!("{}%", pct.trim_end_matches('0').trim_end_matches('.'))
            },
        ),
        _ => raw.into(),
    }
}

/// A unified diff from `old` to `new`, one hunk spanning the file: the
/// files are a few lines long.
pub(crate) fn unified_diff(path: &Path, old: Option<&str>, new: &str) -> String {
    let a: Vec<&str> = old.map(|t| t.lines().collect()).unwrap_or_default();
    let b: Vec<&str> = new.lines().collect();
    if old == Some(new) {
        return String::new();
    }
    // Longest common subsequence, by dynamic programming from the end.
    let mut lcs = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            lcs[i][j] = if a[i] == b[j] {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    let mut body = String::new();
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if i < a.len() && j < b.len() && a[i] == b[j] {
            let _ = writeln!(body, " {}", a[i]);
            i += 1;
            j += 1;
        } else if j < b.len() && (i == a.len() || lcs[i][j + 1] >= lcs[i + 1][j]) {
            let _ = writeln!(body, "+{}", b[j]);
            j += 1;
        } else {
            let _ = writeln!(body, "-{}", a[i]);
            i += 1;
        }
    }
    let range = |n: usize| {
        if n == 0 {
            "0,0".to_string()
        } else {
            format!("1,{n}")
        }
    };
    let from = if old.is_some() {
        format!("a{}", path.display())
    } else {
        "/dev/null".into()
    };
    format!(
        "--- {from}\n+++ b{}\n@@ -{} +{} @@\n{body}",
        path.display(),
        range(a.len()),
        range(b.len())
    )
}

/// The plan for `cfg` on the host `probe` read, against the files `disk`
/// holds. Pure.
pub(crate) fn plan(probe: &HostProbe, cfg: &ProtectConfig, disk: &OnDisk) -> Plan {
    let mut files = Vec::new();
    for (unit, props) in cfg.slices() {
        let path = drop_in_path(&disk.unit_dir, unit);
        let text = render_drop_in(unit, props);
        let current = disk.current.get(&path).cloned();
        let change = match &current {
            None => Change::Create,
            Some(c) if *c == text => Change::Unchanged,
            Some(_) => Change::Replace,
        };
        let slice = probe.slices.iter().find(|s| s.unit == unit);
        let properties = props
            .iter()
            .map(|(key, value)| PropertyRow {
                property: (*key).to_string(),
                before: before_value(key, slice.and_then(|s| s.prop(key))),
                after: value.clone(),
            })
            .collect();
        files.push(FilePlan {
            unit: unit.to_string(),
            diff: unified_diff(&path, current.as_deref(), &text),
            current_sha256: current.as_deref().map(|c| sha256_hex(c.as_bytes())),
            sha256: sha256_hex(text.as_bytes()),
            path,
            change,
            text,
            current,
            properties,
        });
    }
    let mut plan = Plan {
        schema: SCHEMA,
        files,
        warnings: warnings(probe, cfg),
        root_layer: root_layer(probe, cfg),
        sha256: String::new(),
    };
    let json = serde_json::to_vec(&plan).expect("a plan serializes");
    plan.sha256 = sha256_hex(&json);
    plan
}

/// Whether any protected slice sets one of `keys`.
fn sets_any(cfg: &ProtectConfig, keys: &[&str]) -> bool {
    cfg.slices()
        .any(|(_, props)| props.iter().any(|(k, _)| keys.contains(k)))
}

/// The findings of `blut host show` about what the plan sets, then the
/// plan's own.
fn warnings(probe: &HostProbe, cfg: &ProtectConfig) -> Vec<Warning> {
    let memory = sets_any(cfg, &["MemoryLow", "MemoryMin"]);
    let io = sets_any(cfg, &["IOWeight"]);
    let oom = sets_any(
        cfg,
        &["ManagedOOMPreference", "ManagedOOMMemoryPressureLimit"],
    );
    let units: Vec<&str> = cfg.slices().map(|(u, _)| u).collect();
    let mut out: Vec<Warning> = probe::findings(probe)
        .into_iter()
        .filter(|f| match f.id.as_str() {
            "memory_low.inert" | "memory_low.unknown" => memory,
            "io.weight_inert" | "io.weight_unknown" => io,
            "oomd.inactive" | "oomd.unknown" => oom,
            "slice.missing" | "slice.absent" | "slice.unreadable" => units
                .iter()
                .any(|u| f.message.starts_with(&format!("{u} "))),
            _ => false,
        })
        .map(|f| Warning {
            id: f.id,
            message: f.message,
        })
        .collect();
    for (unit, props) in cfg.slices() {
        if !probe.slices.iter().any(|s| s.unit == unit) {
            out.push(Warning {
                id: "protect.unread".into(),
                message: format!(
                    "{unit} is not a standard or [queue.slices] slice, so `blut host show` did not read it: its current values are unknown (?)"
                ),
            });
        }
        for (key, value) in props {
            if *key == "MemoryMin" {
                out.push(Warning {
                    id: "protect.memory_min".into(),
                    message: format!(
                        "MemoryMin on {unit} acts only within its ancestors' protection, and the root layer sets MemoryLow only"
                    ),
                });
            }
            if *key == "IODeviceLatencyTargetSec" {
                let dev = value.split_whitespace().next().unwrap_or("");
                let name = dev.trim_start_matches("/dev/");
                if !probe.io.devices.iter().any(|d| d.name == name) {
                    out.push(Warning {
                        id: "protect.io_latency_device".into(),
                        message: format!(
                            "IODeviceLatencyTargetSec on {unit} names {dev}, which is not a drive under /sys/block: systemd ignores it"
                        ),
                    });
                }
            }
        }
    }
    out
}

/// The system manager's drop-ins and the optional items.
fn root_layer(probe: &HostProbe, cfg: &ProtectConfig) -> RootLayer {
    let mut layer = RootLayer::default();
    if let Some(sum) = cfg.memory_low_sum().filter(|s| *s > 0) {
        let value = crate::containment::memsize::fmt_bytes_as_memsize(sum);
        layer.memory_low = Some(value.clone());
        let ancestors = &probe.user_manager.units;
        if ancestors.is_empty() {
            layer.notes.push(
                "the user manager's ancestors could not be read (see `blut host show`): their drop-ins are not planned".into(),
            );
        }
        for unit in ancestors {
            let section = if unit.unit.ends_with(".service") {
                "Service"
            } else {
                "Slice"
            };
            let dir = format!("{SYSTEM_UNIT_DIR}/{}.d", unit.unit);
            let path = format!("{dir}/{DROP_IN}");
            let text = format!(
                "# From `blut host setup` (docs/HOST_SCHEDULING.md, S1c-host-setup): MemoryLow\n\
                 # is the sum of the user slices' MemoryLow, so their protection can act.\n\
                 [{section}]\n\
                 MemoryLow={value}\n"
            );
            layer.commands.push(format!(
                "sudo mkdir -p {dir} && sudo tee {path} >/dev/null <<'EOF'\n{text}EOF"
            ));
            layer.files.push(RootFile {
                unit: unit.unit.clone(),
                path,
                text,
            });
        }
        if !layer.files.is_empty() {
            layer.commands.push("sudo systemctl daemon-reload".into());
        }
    }
    let oom = sets_any(
        cfg,
        &["ManagedOOMPreference", "ManagedOOMMemoryPressureLimit"],
    );
    if oom && probe.oomd != "active" {
        let killing: Vec<String> = probe
            .slices
            .iter()
            .filter(|s| {
                ["ManagedOOMSwap", "ManagedOOMMemoryPressure"]
                    .iter()
                    .any(|k| s.prop(k) == Some("kill"))
            })
            .map(|s| s.unit.clone())
            .collect();
        let on = if killing.is_empty() {
            "every slice with ManagedOOM*=kill".to_string()
        } else {
            killing.join(", ")
        };
        layer.optional.push(RootItem {
            id: "oomd".into(),
            what: format!(
                "start systemd-oomd (now {}) so ManagedOOMPreference and ManagedOOMMemoryPressureLimit act",
                probe.oomd
            ),
            commands: vec!["sudo systemctl enable --now systemd-oomd.service".into()],
            risk: format!(
                "systemd-oomd then acts on {on}: under swap or memory pressure it kills the whole cgroup, such as a browser, an editor or a build. ManagedOOMPreference only steers which one"
            ),
        });
    }
    if sets_any(cfg, &["IOWeight"]) {
        let inert: Vec<&probe::BlockDevice> = probe
            .io
            .devices
            .iter()
            .filter(|d| d.io_weight == "inert" && d.dev.is_some())
            .collect();
        if !inert.is_empty() {
            layer.optional.push(RootItem {
                id: "iocost".into(),
                what: format!(
                    "enable iocost on {} so IOWeight acts",
                    inert
                        .iter()
                        .map(|d| d.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                commands: inert
                    .iter()
                    .map(|d| {
                        format!(
                            "echo '{} enable=1' | sudo tee /sys/fs/cgroup/io.cost.qos",
                            d.dev.as_deref().unwrap_or("?")
                        )
                    })
                    .collect(),
                risk: "iocost's default cost model is not calibrated for these drives and can cap their throughput below what they do now; the setting is lost at reboot. Measure first (S6, P3) and persist it only then".into(),
            });
        }
    }
    layer
}

/// The table form of `plan`: what the dry run prints and the consent prompt
/// shows again.
pub(crate) fn render(plan: &Plan) -> String {
    let mut out = String::new();
    if plan.files.is_empty() {
        out.push_str("No [protect] in broker.toml: nothing to set up.\n");
    }
    for f in &plan.files {
        let _ = writeln!(out, "{} ({})", f.path.display(), f.change.as_str());
        let width = f
            .properties
            .iter()
            .map(|r| r.property.len())
            .max()
            .unwrap_or(0)
            .max("PROPERTY".len());
        let before_w = f
            .properties
            .iter()
            .map(|r| r.before.chars().count())
            .max()
            .unwrap_or(0)
            .max("BEFORE".len());
        let _ = writeln!(
            out,
            "  {:<width$}  {:<before_w$}  AFTER",
            "PROPERTY", "BEFORE"
        );
        for r in &f.properties {
            let _ = writeln!(
                out,
                "  {:<width$}  {:<before_w$}  {}",
                r.property, r.before, r.after
            );
        }
        for line in f.diff.lines() {
            let _ = writeln!(out, "  {line}");
        }
        out.push('\n');
    }
    if !plan.warnings.is_empty() {
        out.push_str("Warnings\n");
        for w in &plan.warnings {
            let _ = writeln!(out, "  {}: {}", w.id, w.message);
        }
        out.push('\n');
    }
    let root = &plan.root_layer;
    if root.memory_low.is_some() || !root.optional.is_empty() || !root.notes.is_empty() {
        out.push_str(
            "Root layer (printed only: blut never runs sudo; run it yourself if you agree)\n",
        );
        if let Some(low) = &root.memory_low {
            let _ = writeln!(
                out,
                "  MemoryLow={low} on each ancestor of the user manager: the sum of the user slices' MemoryLow"
            );
        }
        for note in &root.notes {
            let _ = writeln!(out, "  note: {note}");
        }
        for cmd in &root.commands {
            for line in cmd.lines() {
                let _ = writeln!(out, "    {line}");
            }
        }
        for item in &root.optional {
            let _ = writeln!(out, "  optional, {}: {}", item.id, item.what);
            for cmd in &item.commands {
                let _ = writeln!(out, "    {cmd}");
            }
            let _ = writeln!(out, "    risk: {}", item.risk);
        }
        out.push('\n');
    }
    let _ = writeln!(out, "plan sha256:{}", plan.sha256);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The probe of the owner's desktop as measured on 2026-12-10 (S1b's
    /// golden: `blut host show --json`).
    const MEASURED: &str = include_str!("../../tests/fixtures/host/measured.json");
    /// The `[protect]` the golden plans.
    const BROKER: &str = include_str!("../../tests/fixtures/host_setup/broker.toml");
    /// `render(plan(..))` of the measured host.
    #[cfg(target_os = "linux")]
    const GOLDEN: &str = include_str!("../../tests/fixtures/host_setup/plan.txt");
    /// The sha256 of [`GOLDEN`]: it cannot change unnoticed.
    #[cfg(target_os = "linux")]
    const GOLDEN_SHA256: &str = "8439576d3905baef9b93e6b93a011cf42c2a494eed33522d004654a6cc98386f";
    /// The plan's own sha256 for the measured host.
    #[cfg(target_os = "linux")]
    const PLAN_SHA256: &str = "d109481a52e06a4e8149a2f78234509702efc666ecdd30c191debdc72eb341e7";

    const UNIT_DIR: &str = "/home/owner/.config/systemd/user";

    fn measured() -> HostProbe {
        serde_json::from_str(MEASURED).unwrap()
    }

    fn protect(text: &str) -> ProtectConfig {
        toml::from_str::<crate::config::broker::BrokerConfig>(text)
            .unwrap()
            .protect
    }

    fn empty_disk() -> OnDisk {
        OnDisk {
            unit_dir: PathBuf::from(UNIT_DIR),
            current: BTreeMap::new(),
        }
    }

    /// Linux only: the golden's paths are POSIX paths.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_measured_host_plan_matches_its_golden() {
        let cfg = protect(BROKER);
        let plan = plan(&measured(), &cfg, &empty_disk());
        let actual = render(&plan);
        if std::env::var_os("BLUT_UPDATE_GOLDENS").is_some() {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/host_setup/plan.txt"
            );
            std::fs::write(path, &actual).unwrap();
            eprintln!(
                "golden sha256 {} plan sha256 {}",
                sha256_hex(actual.as_bytes()),
                plan.sha256
            );
        }
        let golden = GOLDEN.replace("\r\n", "\n");
        assert!(
            golden == actual,
            "the plan differs from tests/fixtures/host_setup/plan.txt; update it only if the \
             change is intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
        );
        assert_eq!(
            sha256_hex(golden.as_bytes()),
            GOLDEN_SHA256,
            "the golden's sha256"
        );
        assert_eq!(plan.sha256, PLAN_SHA256, "the plan's sha256");

        // Pure: the same inputs give the same plan.
        assert_eq!(plan, super::plan(&measured(), &cfg, &empty_disk()));

        // The root MemoryLow is the exact sum of the user-level values.
        let sum: u64 = cfg
            .slices()
            .flat_map(|(_, p)| p.iter())
            .filter(|(k, _)| *k == "MemoryLow")
            .map(|(_, v)| crate::config::broker::protect::exact_size(v).unwrap())
            .sum();
        let low = plan.root_layer.memory_low.as_deref().unwrap();
        assert_eq!(crate::containment::memsize::parse_memsize(low), Some(sum));
        let units: Vec<&str> = plan
            .root_layer
            .files
            .iter()
            .map(|f| f.unit.as_str())
            .collect();
        assert_eq!(
            units,
            ["user.slice", "user-1000.slice", "user@1000.service"]
        );
        for f in &plan.root_layer.files {
            assert!(
                f.text.contains(&format!("\nMemoryLow={low}\n")),
                "{}",
                f.text
            );
            assert!(f.path.starts_with("/etc/systemd/system/"));
        }
        assert_eq!(
            plan.root_layer.commands.last().map(String::as_str),
            Some("sudo systemctl daemon-reload")
        );
        // The inert-control warnings of `host show` come along.
        let ids: Vec<&str> = plan.warnings.iter().map(|w| w.id.as_str()).collect();
        for id in ["memory_low.inert", "io.weight_inert", "oomd.inactive"] {
            assert!(ids.contains(&id), "{id} in {ids:?}");
        }
        // Every drop-in names blut, README-ci.md and the undo command.
        for f in &plan.files {
            assert!(f.text.contains("blut host setup"));
            assert!(f.text.contains("README-ci.md"));
            assert!(f.text.contains(UNDO));
            assert!(!f.text.contains("CPUQuota=") && !f.text.contains("AllowedCPUs="));
            assert_eq!(f.change, Change::Create);
        }
    }

    #[test]
    fn an_unchanged_file_has_no_diff_and_an_edited_one_a_replace() {
        let cfg = protect(BROKER);
        let first = plan(&measured(), &cfg, &empty_disk());
        assert!(first.has_changes());
        let mut disk = empty_disk();
        for f in &first.files {
            disk.current.insert(f.path.clone(), f.text.clone());
        }
        let again = plan(&measured(), &cfg, &disk);
        assert!(!again.has_changes());
        assert!(again.files.iter().all(|f| f.diff.is_empty()));
        assert_ne!(
            again.sha256, first.sha256,
            "the state on disk is part of the plan"
        );

        let edited = &first.files[0];
        disk.current.insert(
            edited.path.clone(),
            edited.text.replace("[Slice]\n", "[Slice]\nCPUWeight=1\n"),
        );
        let replan = plan(&measured(), &cfg, &disk);
        assert_eq!(replan.files[0].change, Change::Replace);
        assert!(
            replan.files[0].diff.contains("\n-CPUWeight=1\n"),
            "{}",
            replan.files[0].diff
        );
    }

    #[test]
    fn no_protect_plans_nothing() {
        let plan = plan(&measured(), &ProtectConfig::default(), &empty_disk());
        assert!(plan.files.is_empty() && !plan.has_changes());
        assert_eq!(plan.root_layer, RootLayer::default());
        assert!(render(&plan).starts_with("No [protect]"));
    }

    #[test]
    fn diff_marks_added_and_removed_lines() {
        let path = Path::new("/x/50-blut-host.conf");
        assert_eq!(
            unified_diff(path, None, "a\nb\n"),
            "--- /dev/null\n+++ b/x/50-blut-host.conf\n@@ -0,0 +1,2 @@\n+a\n+b\n"
        );
        assert_eq!(
            unified_diff(path, Some("a\nx\nb\n"), "a\nb\nc\n"),
            "--- a/x/50-blut-host.conf\n+++ b/x/50-blut-host.conf\n@@ -1,3 +1,3 @@\n a\n-x\n b\n+c\n"
        );
        assert_eq!(unified_diff(path, Some("a\n"), "a\n"), "");
    }
}
