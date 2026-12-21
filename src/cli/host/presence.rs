// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host presence show | set | clear` (0.4 scheduling track,
//! docs/HOST_SCHEDULING.md, S2b-presence-state). Hidden until release.
//!
//! - `show` prints the state admission uses now (an override, a fresh
//!   `presence.json`, else unknown) and what the next tick would conclude
//!   from the readings, without writing anything. `--readings FILE` (or
//!   `$BLUT_ADMISSION_READINGS`) replaces the host's readings, and the
//!   output of `--explain --json` is itself a readings file.
//! - `set present|away --for DUR` writes `presence_override.json`; `--for`
//!   is mandatory and at most 24h, so an override always ends.
//! - `clear` removes the override.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, anyhow};
use blut_types::sched::PresenceState;
use serde_json::json;

use crate::broker::presence::{self, Effective, MAX_OVERRIDE_MS, PresenceOverride, Step};
use crate::broker::rules::{self, FixedReadings, LiveReadings, Readings};
use crate::cli::exit::{CliExit, EXIT_USAGE};
use crate::config::broker::pools::CapacityConfig;
use crate::config::broker::presence::{PresenceConfig, PresenceProfile};

/// `blut host presence` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum PresenceCommand {
    /// Presence now, and why.
    Show(ShowArgs),
    /// Override presence for a while.
    Set(SetArgs),
    /// Drop the override.
    Clear(ClearArgs),
}

/// Arguments of `blut host presence clear`.
#[derive(clap::Args, Debug)]
pub(crate) struct ClearArgs {
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

/// Arguments of `blut host presence show`.
#[derive(clap::Args, Debug)]
pub(crate) struct ShowArgs {
    /// Show each reading and rule behind the state.
    #[arg(long)]
    explain: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
    /// Read the readings from this JSON file instead of the host.
    #[arg(long, value_name = "FILE")]
    readings: Option<PathBuf>,
}

/// Arguments of `blut host presence set`.
#[derive(clap::Args, Debug)]
pub(crate) struct SetArgs {
    /// `present` or `away`.
    #[arg(value_parser = ["present", "away"])]
    state: String,
    /// For how long (the override always ends).
    #[arg(long = "for", value_name = "DURATION")]
    for_: String,
    /// Why, for the record.
    #[arg(long)]
    reason: Option<String>,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

pub(crate) async fn run(
    _reg: &crate::framework::Catalog,
    cmd: PresenceCommand,
) -> anyhow::Result<()> {
    match cmd {
        PresenceCommand::Show(args) => show(args).await,
        PresenceCommand::Set(args) => set(args),
        PresenceCommand::Clear(args) => clear(args),
    }
}

/// Where the broker config is, for messages.
fn config_name(source: Option<&Path>) -> String {
    match source {
        Some(path) => path.display().to_string(),
        None => "the broker config (there is none)".to_string(),
    }
}

// ── show ────────────────────────────────────────────────────────────────

/// `blut host presence show --json`.
const PRESENCE_SHOW_SCHEMA: &str = "blut.presence-show/v1";

async fn show(args: ShowArgs) -> anyhow::Result<()> {
    let cfg = crate::config::broker::load()?;
    if !cfg.presence.is_enabled() {
        if args.json {
            crate::cli::json_out::emit(PRESENCE_SHOW_SCHEMA, json!({ "configured": false }))?;
        } else {
            println!(
                "presence is off: no [presence] in {}",
                config_name(cfg.source.as_deref())
            );
        }
        return Ok(());
    }
    let file = args.readings.clone().or_else(|| {
        std::env::var_os(rules::READINGS_ENV)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from)
    });
    let readings: Box<dyn Readings> = match file {
        Some(path) => Box::new(load_readings(&path)?),
        None => Box::new(LiveReadings::new(Duration::ZERO)),
    };
    let dir = crate::paths::locate_admission_state_dir()?;
    let presence_cfg = cfg.presence.clone();
    let now = presence::now_unix_ms();
    let (eff, next) = tokio::task::spawn_blocking(move || {
        let prev = presence::previous(&dir, &presence_cfg, now);
        let mut next = presence::step(&prev, readings.as_ref(), &presence_cfg, now);
        next.record = next.record.with_seams(presence::current_seams());
        let eff = presence::effective(&dir, &presence_cfg, now);
        (eff, next)
    })
    .await
    .context("reading presence")?;
    let report = Report {
        cfg: &cfg.presence,
        eff: &eff,
        next: &next,
        now,
    };
    if args.json {
        crate::cli::json_out::emit(PRESENCE_SHOW_SCHEMA, report.json(args.explain))?;
    } else {
        print!("{}", report.text(args.explain));
    }
    Ok(())
}

/// A readings file: a readings object, or the output of `show --explain
/// --json` (its `readings` member).
fn load_readings(path: &Path) -> anyhow::Result<FixedReadings> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let value: serde_json::Value =
        serde_json::from_str(&text).with_context(|| format!("{}: not JSON", path.display()))?;
    let object = match value.get("readings") {
        Some(inner) if inner.is_object() => inner.clone(),
        _ => value,
    };
    FixedReadings::from_json(&object.to_string()).map_err(|e| anyhow!("{}: {e}", path.display()))
}

struct Report<'a> {
    cfg: &'a PresenceConfig,
    eff: &'a Effective,
    next: &'a Step,
    now: u64,
}

impl Report<'_> {
    fn profile_name(&self) -> &str {
        self.eff.profile(self.cfg).0
    }

    fn json(&self, explain: bool) -> serde_json::Value {
        let next = &self.next.record;
        let mut out = json!({
            "configured": true,
            "state": self.eff.state,
            "source": self.eff.source,
            "since_unix_ms": self.eff.since_unix_ms,
            "profile": self.profile_name(),
            "why": self.eff.why,
            "frozen": self.eff.frozen,
            "next": {
                "state": next.state,
                "why": next.why,
                "source": next.source,
                "active_ticks": next.active_ticks,
                "hot_ticks": next.hot_ticks,
                "calm_ticks": next.calm_ticks,
                "want_freeze": self.next.want_freeze,
                "want_thaw": self.next.want_thaw,
            },
        });
        if let Some(until) = self.eff.override_until_unix_ms {
            out["override_until_unix_ms"] = json!(until);
        }
        if let Some(t) = &self.eff.trigger {
            out["trigger"] = json!(t);
        }
        if let Some(t) = &next.trigger {
            out["next"]["trigger"] = json!(t);
        }
        if explain {
            out["readings"] = serde_json::Value::Object(next.readings.clone());
        }
        out
    }

    fn text(&self, explain: bool) -> String {
        let eff = self.eff;
        let next = &self.next.record;
        let mut out = String::new();
        let since = if eff.since_unix_ms == 0 {
            String::new()
        } else {
            format!(
                " for {}",
                crate::human_duration::format_secs(
                    self.now.saturating_sub(eff.since_unix_ms) / 1000
                )
            )
        };
        out.push_str(&format!(
            "presence   {} ({}){since}: {}\n",
            eff.state, eff.source, eff.why
        ));
        if let Some(until) = eff.override_until_unix_ms {
            out.push_str(&format!(
                "override   ends in {} (`blut host presence clear` ends it now)\n",
                crate::human_duration::format_secs(until.saturating_sub(self.now) / 1000)
            ));
        }
        out.push_str(&format!(
            "profile    {}: {}\n",
            self.profile_name(),
            describe_profile(eff.profile(self.cfg).1)
        ));
        if let Some(t) = &eff.trigger {
            out.push_str(&format!(
                "trigger    {} selects {}: {}\n",
                t.trigger, t.profile, t.why
            ));
        }
        if eff.frozen > 0 {
            out.push_str(&format!("frozen     {} node(s)\n", eff.frozen));
        }
        out.push_str(&format!("next tick  {}: {}\n", next.state, next.why));
        if !explain {
            return out;
        }
        out.push_str("readings\n");
        let width = next.readings.keys().map(String::len).max().unwrap_or(0);
        for (key, reading) in &next.readings {
            out.push_str(&format!("  {key:<width$}  {}\n", fmt_reading(reading)));
        }
        let pressure = &self.cfg.pressure;
        out.push_str(&format!(
            "counters   active {} of {}, hot {} of {}, calm {} of {}\n",
            next.active_ticks,
            self.cfg.confirm_ticks,
            next.hot_ticks,
            pressure.hot_ticks,
            next.calm_ticks,
            pressure.calm_ticks
        ));
        out.push_str(&format!(
            "wants      freeze {}, thaw {}\n",
            yes_no(self.next.want_freeze),
            yes_no(self.next.want_thaw)
        ));
        out.push_str(&format!(
            "thresholds busy below {}s, away at {}s idle or {}s locked, confirm {} tick(s)\n",
            self.cfg.busy_idle_secs,
            self.cfg.away_idle_secs,
            self.cfg.lock_away_secs,
            self.cfg.confirm_ticks
        ));
        out.push_str(&format!(
            "profiles   present: {}\n           away: {}\n",
            describe_profile(&self.cfg.present),
            describe_profile(&self.cfg.away)
        ));
        out
    }
}

fn yes_no(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn fmt_reading(value: &serde_json::Value) -> String {
    if let Some(v) = value.as_f64() {
        return v.to_string();
    }
    match value.as_object().and_then(|o| o.iter().next()) {
        Some((kind, why)) => format!("{kind}: {}", why.as_str().unwrap_or_default()),
        None => value.to_string(),
    }
}

fn describe_caps(caps: &CapacityConfig) -> Vec<String> {
    let mut parts = Vec::new();
    if let Some(cpu) = caps.cpu_millis {
        parts.push(format!("cpu {}", f64::from(cpu) / 1000.0));
    }
    if let Some(ram) = caps.ram_bytes {
        parts.push(format!("ram {}G", ram as f64 / (1u64 << 30) as f64));
    }
    if let Some(gpu) = caps.gpu {
        parts.push(format!("gpu {gpu}"));
    }
    parts
}

pub(crate) fn describe_profile(profile: &PresenceProfile) -> String {
    if profile.classes.is_empty() {
        return "caps nothing".to_string();
    }
    let classes: Vec<&str> = profile.classes.iter().map(|c| c.as_str()).collect();
    let mut caps = describe_caps(&profile.caps);
    if caps.is_empty() {
        caps.push("no total cap".to_string());
    }
    let mut out = format!("caps {} at {}", classes.join(", "), caps.join(", "));
    for (class, sub) in &profile.class_caps {
        out.push_str(&format!(
            "; {class} alone at {}",
            describe_caps(sub).join(", ")
        ));
    }
    if let Some(hold) = &profile.gpu_hold {
        out.push_str(&format!(
            "; GPU work waits while {} is above {}",
            hold.metric.label(),
            hold.above
        ));
    }
    if profile.freeze_batch {
        out.push_str("; freezes freezable batch work");
    }
    out
}

// ── set and clear ───────────────────────────────────────────────────────

/// `user@host` of whoever runs this.
fn who() -> String {
    let user = ["USER", "USERNAME", "LOGNAME"]
        .iter()
        .find_map(|key| std::env::var(key).ok().filter(|v| !v.trim().is_empty()))
        .unwrap_or_else(|| "unknown".into());
    format!("{}@{}", user.trim(), crate::host_identity::hostname())
}

fn set(args: SetArgs) -> anyhow::Result<()> {
    let state: PresenceState = args
        .state
        .parse()
        .map_err(|e: String| CliExit::new(EXIT_USAGE, e))?;
    let duration = crate::human_duration::parse(&args.for_)
        .map_err(|e| CliExit::new(EXIT_USAGE, format!("--for {}: {e}", args.for_)))?;
    let for_ms = u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
    if for_ms == 0 {
        return Err(CliExit::new(EXIT_USAGE, "--for must be longer than 0s"));
    }
    if for_ms > MAX_OVERRIDE_MS {
        return Err(CliExit::new(
            EXIT_USAGE,
            format!(
                "--for {} is refused: an override lasts at most 24h, so it always ends",
                args.for_
            ),
        ));
    }
    let cfg = crate::config::broker::load()?;
    if !cfg.presence.is_enabled() {
        anyhow::bail!(
            "presence is off (no [presence] in {}): an override would change nothing",
            config_name(cfg.source.as_deref())
        );
    }
    let dir = crate::paths::admission_state_dir()?;
    let now = presence::now_unix_ms();
    let ov = PresenceOverride::new(state, now, for_ms, who(), args.reason);
    presence::store_override(&dir, &ov)?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.presence-set-result/v1",
            json!({
                "state": state,
                "since_unix_ms": now,
                "until_unix_ms": ov.until_unix_ms,
            }),
        );
    }
    println!(
        "presence: {state} for {} (until unix ms {}); `blut host presence clear` ends it",
        crate::human_duration::format_secs(for_ms / 1000),
        ov.until_unix_ms
    );
    Ok(())
}

fn clear(args: ClearArgs) -> anyhow::Result<()> {
    let dir = crate::paths::locate_admission_state_dir()?;
    let cleared = presence::clear_override(&dir)?;
    if args.json {
        return crate::cli::json_out::emit(
            "blut.presence-clear-result/v1",
            json!({ "cleared": cleared }),
        );
    }
    if cleared {
        println!("presence override cleared");
    } else {
        println!("no presence override");
    }
    Ok(())
}
