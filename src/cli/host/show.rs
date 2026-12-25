// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host show [--json]`: what this host offers the queue, read-only
//! (docs/HOST_SCHEDULING.md, S1b-host-show; S1c-host-setup takes it over in
//! its wave). It prints the slices, the user manager's ancestors, systemd-oomd,
//! the IO schedulers, the transient units in `app.slice`, the blut builds
//! deciding in the host ledger and the engine-linked binaries, then the
//! findings. It exits 1 when any finding is an error.
//!
//! When `blut host setup --apply` has written drop-ins, each is compared
//! with the sha256 its manifest recorded: a file edited or deleted since is
//! an error (`setup.drift`, `setup.missing`), so a gate on `host show` fails
//! until it is re-applied or undone (S1c-host-setup).
//!
//! While `[presence]` is configured, or participation caps are applied, it
//! also prints the participation profile in force, the slice its caps go on,
//! what the profile wants and what the presence tick applied (PT-CAP,
//! docs/PARTICIPATION.md); in `--json` that is the `participation` object.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use crate::cli::exit::CliExit;
use crate::host_setup::apply;
use crate::host_setup::probe::{self, Finding, HostProbe, Report, Severity};

/// Arguments of `blut host show`.
#[derive(clap::Args, Debug)]
pub(crate) struct ShowArgs {
    /// Print JSON (schema `blut.host/v1`).
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run(_reg: &crate::framework::Catalog, args: ShowArgs) -> anyhow::Result<()> {
    // Boxed, as `host setup` is: the probe's future would otherwise grow
    // every CLI future that can reach this arm.
    Box::pin(run_boxed(args)).await
}

async fn run_boxed(args: ShowArgs) -> anyhow::Result<()> {
    let mut inputs = probe::ProbeInputs::host();
    // A test seam (docs/HOST_SCHEDULING.md, "Test seams"): `host show` is a
    // read-only CLI entry, so it may read /sys from elsewhere.
    if let Some(root) = std::env::var_os("BLUT_SYSFS_ROOT").filter(|v| !v.is_empty()) {
        inputs = inputs.with_sysfs_root(PathBuf::from(root));
    }
    let mut report = Report::of(probe::collect(&inputs).await);
    match super::setup::host_paths() {
        Ok(host) => report
            .findings
            .extend(setup_findings(&host.manifest_path())),
        Err(e) => report.findings.push(Finding {
            id: "setup.unreadable".into(),
            severity: Severity::Warn,
            message: "whether `blut host setup` drop-ins drifted is unknown".into(),
            evidence: vec![e.to_string()],
        }),
    }
    let participation = participation_view();
    if let Some(e) = participation
        .as_ref()
        .and_then(|p| p.get("slice_error"))
        .and_then(serde_json::Value::as_str)
    {
        report.findings.push(Finding {
            id: "participation.slice".into(),
            severity: Severity::Warn,
            message: "the participation caps of [presence] cannot be applied".into(),
            evidence: vec![e.to_string()],
        });
    }
    if let Some(finding) = participation.as_ref().and_then(cpuset_finding) {
        report.findings.push(finding);
    }
    if args.json {
        /// The report with `participation` last, keys in the report's order.
        #[derive(serde::Serialize)]
        struct WithParticipation<'a> {
            #[serde(flatten)]
            report: &'a Report,
            #[serde(skip_serializing_if = "Option::is_none")]
            participation: Option<&'a serde_json::Value>,
        }
        let out = WithParticipation {
            report: &report,
            participation: participation.as_ref(),
        };
        // The report carries its own schema, `blut.host/v1`.
        println!("{}", serde_json::to_string_pretty(&out)?);
        crate::cli::error_report::note_stdout_json();
    } else {
        print!("{}", render_with(&report, participation.as_ref()));
    }
    match report.count(Severity::Error) {
        0 => Ok(()),
        n => Err(CliExit::new(
            1,
            format!(
                "blut host show: {n} error finding{}",
                if n == 1 { "" } else { "s" }
            ),
        )),
    }
}

/// The drop-ins `blut host setup` recorded in `manifest`, against the disk:
/// nothing without a manifest, an error for each file edited or deleted
/// since it was written.
pub(crate) fn setup_findings(manifest: &Path) -> Vec<Finding> {
    let read = format!("{}", manifest.display());
    let m = match apply::read_manifest(manifest) {
        Ok(None) => return Vec::new(),
        Ok(Some(m)) => m,
        Err(e) => {
            return vec![Finding {
                id: "setup.unreadable".into(),
                severity: Severity::Warn,
                message: "the host-setup manifest cannot be read: whether its drop-ins drifted is unknown".into(),
                evidence: vec![format!("{e:#}")],
            }];
        }
    };
    let mut out = Vec::new();
    let mut unchanged = Vec::new();
    for d in apply::drift(&m) {
        let recorded = format!("{read}: {} sha256 {}", d.path.display(), d.recorded);
        let (id, severity, message) = match d.state {
            "match" => {
                unchanged.push(d.path.display().to_string());
                continue;
            }
            "edited" => (
                "setup.drift",
                Severity::Error,
                format!(
                    "{} ({}) was edited after `blut host setup` wrote it: [protect] no longer describes this host. `blut host setup` shows the diff; --apply restores it, --undo keeps the edit",
                    d.path.display(),
                    d.unit
                ),
            ),
            "missing" => (
                "setup.missing",
                Severity::Error,
                format!(
                    "{} ({}) was deleted after `blut host setup` wrote it: `blut host setup --apply` writes it again",
                    d.path.display(),
                    d.unit
                ),
            ),
            _ => (
                "setup.unreadable",
                Severity::Warn,
                format!(
                    "{} ({}) cannot be read: whether it drifted is unknown",
                    d.path.display(),
                    d.unit
                ),
            ),
        };
        let mut evidence = vec![recorded];
        evidence.push(match &d.found {
            Some(found) if d.state == "edited" => format!("{}: sha256 {found}", d.path.display()),
            Some(why) => format!("{}: {why}", d.path.display()),
            None => format!("{}: no such file", d.path.display()),
        });
        out.push(Finding {
            id: id.into(),
            severity,
            message,
            evidence,
        });
    }
    if !unchanged.is_empty() {
        out.push(Finding {
            id: "setup.applied".into(),
            severity: Severity::Info,
            message: format!(
                "{} drop-in{} written by `blut host setup` (plan sha256:{}) unchanged",
                unchanged.len(),
                if unchanged.len() == 1 { "" } else { "s" },
                m.plan_sha256
            ),
            evidence: unchanged
                .iter()
                .map(|p| format!("{p}: sha256 as recorded"))
                .collect(),
        });
    }
    out
}

/// The participation view of this host, when `[presence]` is configured or
/// caps are applied. Reads `broker.toml`, the admission state files and the
/// host files the CPU pin reads (PT-PIN) only; a read-only CLI entry, so
/// the test seams hold.
fn participation_view() -> Option<serde_json::Value> {
    let _seams = crate::broker::probe::allow_seams();
    crate::broker::participation_view()
}

/// `participation.cpuset` (PT-PIN): the profile in force asks for a CPU pin
/// that is not set. A warning when the user manager lacks the cpuset
/// controller, which the owner can delegate; a fact otherwise (no E-cores
/// on this CPU).
fn cpuset_finding(p: &serde_json::Value) -> Option<Finding> {
    let pin = p.get("cpuset")?;
    if pin.get("cpus").is_some_and(|c| !c.is_null()) && pin.get("note").is_none() {
        return None;
    }
    let note = pin.get("note")?.as_str()?.to_string();
    let (severity, message) = if pin.get("controller").and_then(serde_json::Value::as_str)
        == Some(crate::broker::presence_caps::NOT_DELEGATED)
    {
        (
            Severity::Warn,
            "BLUT's work is not kept off the desktop's cores: the user manager lacks the \
                 cpuset controller",
        )
    } else {
        (
            Severity::Info,
            "the CPU pin of the profile in force (cpuset) is not what it asks for",
        )
    };
    Some(Finding {
        id: "participation.cpuset".into(),
        severity,
        message: message.into(),
        evidence: vec![note],
    })
}

/// The participation section of the table form.
fn render_participation(p: &serde_json::Value) -> String {
    let text = |v: &serde_json::Value| v.as_str().unwrap_or("-").to_string();
    let mut out = String::new();
    let state = match p["state"].as_str() {
        Some(state) => format!(" ({state}, {})", text(&p["source"])),
        None => String::new(),
    };
    let _ = writeln!(
        out,
        "\nParticipation: profile {}{state}, slice {}",
        text(&p["profile"]),
        text(&p["slice"])
    );
    if let Some(e) = p["slice_error"].as_str() {
        let _ = writeln!(out, "  slice: {e}");
    }
    let props = |v: &serde_json::Value| -> String {
        match v.as_object() {
            Some(map) if !map.is_empty() => map
                .iter()
                .map(|(k, v)| format!("{k}={}", v.as_str().unwrap_or("?")))
                .collect::<Vec<_>>()
                .join(" "),
            Some(_) => "no cap".into(),
            None => "nothing applied".into(),
        }
    };
    let _ = writeln!(out, "  wanted   {}", props(&p["wanted"]));
    let applied_by = match (p["applied_profile"].as_str(), p["applied_slice"].as_str()) {
        (Some(profile), Some(slice)) => format!(" (profile {profile} on {slice})"),
        (Some(profile), None) => format!(" (profile {profile})"),
        _ => String::new(),
    };
    let _ = writeln!(out, "  applied  {}{applied_by}", props(&p["applied"]));
    if p["live"].as_object().is_some_and(|m| !m.is_empty()) {
        let _ = writeln!(out, "  in force {}", props(&p["live"]));
    }
    if let Some(pin) = p["cpuset"].as_object() {
        let wanted = pin.get("wanted").and_then(|v| v.as_str()).unwrap_or("?");
        let cpus = pin
            .get("cpus")
            .and_then(|v| v.as_str())
            .map_or_else(|| "no pin".to_string(), |c| format!("CPUs {c}"));
        let _ = writeln!(out, "  cpuset   {cpus} (cpuset = \"{wanted}\")");
        if let Some(note) = pin.get("note").and_then(|v| v.as_str()) {
            let _ = writeln!(out, "  cpuset   {note}");
        }
    }
    if p["reload_pending"].as_bool() == Some(true) {
        let _ = writeln!(
            out,
            "  pending  a daemon-reload: BLUT's drop-ins are not all in force yet"
        );
    }
    if let Some(foreign) = p["foreign"].as_array() {
        for f in foreign {
            let _ = writeln!(out, "  foreign  {} (not BLUT's; beats its cap)", text(f));
        }
    }
    if let Some(others) = p["others"].as_array() {
        for o in others {
            let _ = writeln!(out, "  other    {}", text(o));
        }
    }
    if let Some(cap) = p["pending_memory_max"].as_u64() {
        let current = p["memory_current"]
            .as_u64()
            .map_or_else(|| "?".into(), probe::approx_bytes);
        let _ = writeln!(
            out,
            "  pending  MemoryMax={}: the slice uses {current}; batch work is frozen until it fits",
            crate::containment::memsize::fmt_bytes_as_memsize(cap)
        );
    }
    if let Some(errors) = p["errors"].as_array() {
        for e in errors {
            let _ = writeln!(out, "  error    {}", text(e));
        }
    }
    out
}

/// `-` for a property that is unset or unread.
fn value(raw: Option<&str>) -> String {
    match raw {
        None | Some("") | Some("[not set]") => "-".into(),
        Some(v) => v.to_string(),
    }
}

/// A memory property, in the units systemd takes (`40G`).
fn memory(raw: Option<&str>) -> String {
    match raw.and_then(|v| v.parse::<u64>().ok()) {
        Some(bytes) => crate::containment::memsize::fmt_bytes_as_memsize(bytes),
        None => value(raw),
    }
}

/// Rows padded into columns, two spaces apart, each line indented by two.
fn table(rows: &[Vec<String>]) -> String {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0);
    let widths: Vec<usize> = (0..columns)
        .map(|c| {
            rows.iter()
                .filter_map(|r| r.get(c))
                .map(|cell| cell.chars().count())
                .max()
                .unwrap_or(0)
        })
        .collect();
    let mut out = String::new();
    for row in rows {
        let mut line = String::from("  ");
        for (c, cell) in row.iter().enumerate() {
            if c + 1 == row.len() {
                line.push_str(cell);
            } else {
                let _ = write!(line, "{cell:<width$}  ", width = widths[c]);
            }
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

/// `text` cut to `max` characters, marked with `…`.
fn cut(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let mut short: String = text.chars().take(max.saturating_sub(1)).collect();
        short.push('…');
        short
    }
}

/// The table form of `report`, with the participation section when given.
pub(crate) fn render_with(report: &Report, participation: Option<&serde_json::Value>) -> String {
    let p: &HostProbe = &report.probe;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "systemd {}",
        p.systemd_version
            .map_or_else(|| "unknown".into(), |v| v.to_string())
    );
    let _ = writeln!(
        out,
        "broker.toml: {}",
        p.broker_config
            .path
            .as_ref()
            .map_or_else(|| "none".into(), |path| path.display().to_string())
    );

    out.push_str("\nSlices (systemctl --user show)\n");
    let mut rows = vec![
        [
            "UNIT",
            "CLASSES",
            "LOAD",
            "CPUWeight",
            "IOWeight",
            "MemoryLow",
            "MemoryHigh",
            "MemorySwapMax",
            "ManagedOOM swap/pressure",
        ]
        .map(String::from)
        .to_vec(),
    ];
    for s in &p.slices {
        let classes = if s.classes.is_empty() {
            "-".to_string()
        } else {
            s.classes.join(",")
        };
        if s.error.is_some() {
            rows.push(vec![s.unit.clone(), classes, "unknown".into()]);
            continue;
        }
        rows.push(vec![
            s.unit.clone(),
            classes,
            value(s.prop("LoadState")),
            value(s.prop("CPUWeight")),
            value(s.prop("IOWeight")),
            memory(s.prop("MemoryLow")),
            memory(s.prop("MemoryHigh")),
            memory(s.prop("MemorySwapMax")),
            format!(
                "{}/{}",
                value(s.prop("ManagedOOMSwap")),
                value(s.prop("ManagedOOMMemoryPressure"))
            ),
        ]);
    }
    out.push_str(&table(&rows));

    let manager = &p.user_manager;
    let _ = writeln!(
        out,
        "\nUser manager: {}",
        manager.cgroup.as_deref().unwrap_or("unknown")
    );
    let mut rows = Vec::new();
    for unit in &manager.units {
        let mut row = vec![
            unit.unit.clone(),
            format!(
                "MemoryLow {}",
                memory(unit.properties.get("MemoryLow").map(String::as_str))
            ),
        ];
        if let Some(oom) = unit.properties.get("OOMScoreAdjust") {
            row.push(format!("OOMScoreAdjust {oom}"));
        }
        rows.push(row);
    }
    out.push_str(&table(&rows));
    let _ = writeln!(out, "systemd-oomd: {}", p.oomd);

    let _ = writeln!(out, "\nIO (io.cost.qos: {})", p.io.cost_qos);
    let rows: Vec<Vec<String>> =
        p.io.devices
            .iter()
            .map(|d| {
                vec![
                    d.name.clone(),
                    d.dev.clone().unwrap_or_else(|| "?".into()),
                    format!("scheduler {}", d.scheduler),
                    format!("iocost {}", d.iocost),
                    format!("IOWeight {}", d.io_weight),
                ]
            })
            .collect();
    if rows.is_empty() {
        out.push_str("  no drives read\n");
    }
    out.push_str(&table(&rows));

    out.push_str("\nsystemd-run units in app.slice, by memory\n");
    let rows: Vec<Vec<String>> = p
        .transient_units
        .iter()
        .map(|u| {
            vec![
                u.memory_current_bytes
                    .map_or_else(|| "?".into(), probe::approx_bytes),
                u.unit.clone(),
                cut(&u.description, 72),
            ]
        })
        .collect();
    if rows.is_empty() {
        out.push_str(if p.transient_error.is_some() {
            "  unknown\n"
        } else {
            "  none\n"
        });
    }
    out.push_str(&table(&rows));

    out.push_str("\nDeciders (live ledger entries by engine)\n");
    let rows: Vec<Vec<String>> = p
        .deciders
        .iter()
        .map(|g| {
            vec![
                g.engine
                    .clone()
                    .unwrap_or_else(|| "no engine (pre-0.4)".into()),
                format!("tickets {}", g.tickets),
                format!("leases {}", g.leases),
            ]
        })
        .collect();
    if rows.is_empty() {
        out.push_str(if p.deciders_error.is_some() {
            "  unknown\n"
        } else {
            "  none\n"
        });
    }
    out.push_str(&table(&rows));

    let manifest = &p.install_manifest;
    let _ = writeln!(
        out,
        "\nEngine binaries (install manifest: {}, {})",
        manifest.state,
        manifest
            .path
            .as_ref()
            .map_or_else(|| "?".into(), |path| path.display().to_string())
    );
    let rows: Vec<Vec<String>> = p
        .binaries
        .iter()
        .map(|b| {
            vec![
                b.path.display().to_string(),
                b.sha256
                    .as_deref()
                    .map_or_else(|| "unreadable".into(), |s| cut(s, 13)),
                format!("manifest {}", b.manifest),
            ]
        })
        .collect();
    if rows.is_empty() {
        out.push_str("  none\n");
    }
    out.push_str(&table(&rows));

    if let Some(p) = participation {
        out.push_str(&render_participation(p));
    }

    out.push_str("\nFindings\n");
    let mut findings: Vec<&probe::Finding> = report.findings.iter().collect();
    findings.sort_by_key(|f| std::cmp::Reverse(f.severity));
    for f in findings {
        let _ = writeln!(out, "  {:<5}  {}: {}", f.severity.as_str(), f.id, f.message);
        for e in &f.evidence {
            let _ = writeln!(out, "         {e}");
        }
    }
    let _ = writeln!(
        out,
        "\n{} errors, {} warnings, {} notes",
        report.count(Severity::Error),
        report.count(Severity::Warn),
        report.count(Severity::Info)
    );
    out
}
