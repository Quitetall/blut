// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut host presence show | set | clear` (0.4 scheduling track,
//! docs/HOST_SCHEDULING.md, S2b-presence-state).
//!
//! - `show` prints the state admission uses now (an override, a fresh
//!   `presence.json`, else unknown), the profile, the release mode and the
//!   local GPU jobs in force (`gpu_jobs`, docs/PARTICIPATION.md P12), and
//!   what the next tick would conclude from the readings, without writing
//!   anything. `--readings FILE` (or `$BLUT_ADMISSION_READINGS`) replaces
//!   the host's readings, and the output of `--explain --json` is itself a
//!   readings file.
//! - `set present|away --for DUR [--profile NAME] [--release MODE]` writes
//!   `presence_override.json`; `--for` is mandatory and at most 24h, so an
//!   override always ends. `--profile` must name a profile of the config.
//! - `clear` removes the override.
//! - `mode auto|responsive|background [--paused|--limited] [--for DUR]`
//!   writes `presence_mode.json`, the participation mode in force instead
//!   of `[presence] mode` (docs/PARTICIPATION.md P16); `mode --reset`
//!   removes it.
//!
//! What decides the profile in force, first match first:
//! [`presence::PRECEDENCE`].

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context as _, anyhow};
use blut_types::sched::{PresenceState, ReleaseMode};
use serde_json::json;

use crate::broker::presence::{
    self, Effective, MAX_OVERRIDE_MS, ModeSetting, PresenceOverride, Step,
};
use crate::broker::rules::{self, FixedReadings, LiveReadings, Readings};
use crate::cli::exit::{CliExit, EXIT_USAGE};
use crate::config::broker::pools::CapacityConfig;
use crate::config::broker::presence::{
    ParticipationMode, PresenceConfig, PresenceProfile, Responsive,
};

/// `blut host presence` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum PresenceCommand {
    /// Presence now, why, and the GPU jobs it can stop.
    Show(ShowArgs),
    /// Override presence for a while, and choose how the GPU is taken back.
    Set(SetArgs),
    /// Drop the override.
    Clear(ClearArgs),
    /// Set how much BLUT takes: auto, responsive or background.
    ///
    /// Live, instead of `[presence] mode`: `auto` (presence decides),
    /// `responsive` (the desktop first) or `background` (finish jobs while
    /// present).
    Mode(ModeArgs),
}

/// Arguments of `blut host presence mode`.
#[derive(clap::Args, Debug)]
pub(crate) struct ModeArgs {
    /// `auto`, `responsive` or `background`.
    #[arg(
        value_parser = ["auto", "responsive", "background"],
        required_unless_present = "reset",
        conflicts_with = "reset"
    )]
    mode: Option<String>,
    /// `responsive`: run the responsive profile and start nothing new of
    /// its classes (freezable batch work is frozen).
    #[arg(long, conflicts_with = "limited")]
    paused: bool,
    /// `responsive`: run the responsive profile; work starts within its
    /// caps.
    #[arg(long)]
    limited: bool,
    /// For how long; without it the mode lasts until it is reset.
    #[arg(long = "for", value_name = "DURATION")]
    for_: Option<String>,
    /// Why, for the record.
    #[arg(long)]
    reason: Option<String>,
    /// Drop the live mode: `[presence] mode` of the broker config applies.
    #[arg(long)]
    reset: bool,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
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
    /// Use this profile from the config instead of the state's (for
    /// example `game`).
    #[arg(long, value_name = "NAME")]
    profile: Option<String>,
    /// How a training job gives the GPU back: `next-checkpoint` (when it
    /// next saves, losing nothing), `graceful` (save now and stop) or `now`
    /// (stop at once, losing the work since its last save).
    #[arg(long, value_name = "MODE", value_parser = ["next-checkpoint", "graceful", "now"])]
    release: Option<String>,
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
        PresenceCommand::Mode(args) => mode(args),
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
    let (eff, next, gpu_jobs) = tokio::task::spawn_blocking(move || {
        let prev = presence::previous(&dir, &presence_cfg, now);
        let mut next = presence::step(&prev, readings.as_ref(), &presence_cfg, now);
        next.record = next.record.with_seams(presence::current_seams());
        let eff = presence::effective(&dir, &presence_cfg, now);
        let gpu_jobs = local_gpu_jobs(&dir, &presence_cfg, now);
        (eff, next, gpu_jobs)
    })
    .await
    .context("reading presence")?;
    let participation = crate::broker::participation_view();
    let report = Report {
        cfg: &cfg.presence,
        eff: &eff,
        next: &next,
        now,
        gpu_jobs: &gpu_jobs,
        participation: participation.as_ref(),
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

/// The local GPU jobs a profile switch can stop, with their releases and
/// checkpoints. Empty when the ledger cannot be read.
fn local_gpu_jobs(
    dir: &Path,
    cfg: &PresenceConfig,
    now: u64,
) -> Vec<crate::broker::preempt::GpuJob> {
    let entries = crate::broker::ledger::queue_entries().unwrap_or_else(|e| {
        tracing::debug!("presence show: read the ledger: {e}");
        Vec::new()
    });
    crate::broker::preempt::gpu_jobs(
        dir,
        &entries,
        &crate::host_identity::hostname(),
        cfg.drain_max_secs.saturating_mul(1000),
        now,
    )
}

struct Report<'a> {
    cfg: &'a PresenceConfig,
    eff: &'a Effective,
    next: &'a Step,
    now: u64,
    gpu_jobs: &'a [crate::broker::preempt::GpuJob],
    participation: Option<&'a serde_json::Value>,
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
        out["rule"] = self.eff.choice.json();
        out["precedence"] = json!(presence::PRECEDENCE);
        // What a control panel needs (P12): the override as a whole, the
        // release mode in force, every profile, the caps applied and the
        // GPU jobs a switch would stop.
        // Absent, not null, when there is none (docs/CLI_STANDARD.md); so
        // are its own optional keys.
        if let Some(ov) = &self.eff.overridden {
            let mut o = json!({
                "state": ov.state,
                "since_unix_ms": ov.set_unix_ms,
                "until_unix_ms": ov.until_unix_ms,
                "by": ov.by,
            });
            if let Some(profile) = &ov.profile {
                o["profile"] = json!(profile);
            }
            if let Some(release) = ov.release {
                o["release"] = json!(release);
            }
            if let Some(reason) = &ov.reason {
                o["reason"] = json!(reason);
            }
            out["override"] = o;
        }
        let (mode, source) = self.eff.release(self.cfg);
        out["release"] = json!({ "mode": mode, "source": source.as_str() });
        out["profiles"] = self
            .cfg
            .profiles()
            .map(|(name, p)| {
                let mut profile = json!({
                    "name": name,
                    "caps_gpu": p.caps_gpu(),
                    "summary": describe_profile(p),
                });
                if let Some(release) = p.release {
                    profile["release"] = json!(release);
                }
                profile
            })
            .collect();
        out["drain_max_secs"] = json!(self.cfg.drain_max_secs);
        out["preempt_grace_secs"] = json!(self.cfg.preempt_grace_secs);
        if let Some(participation) = self.participation {
            out["participation"] = participation.clone();
        }
        out["gpu_jobs"] = json!(self.gpu_jobs);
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
        out.push_str(&format!("rule       {}\n", describe_rule(&eff.choice)));
        if let Some(t) = &eff.trigger {
            out.push_str(&format!(
                "trigger    {} selects {}: {}\n",
                t.trigger, t.profile, t.why
            ));
        }
        let (mode, source) = eff.release(self.cfg);
        out.push_str(&format!(
            "release    {mode} ({}): {}\n",
            source.as_str(),
            describe_release(mode)
        ));
        for job in self.gpu_jobs {
            out.push_str(&format!("gpu job    {}\n", describe_gpu_job(job)));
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

/// What a release mode does, in words.
fn describe_release(mode: ReleaseMode) -> &'static str {
    match mode {
        ReleaseMode::NextCheckpoint => {
            "a training job stops when it next saves a checkpoint, and loses nothing"
        }
        ReleaseMode::Graceful => "a training job saves now and stops",
        _ => "a training job stops at once, and loses the work since its last save",
    }
}

/// One GPU job, in words.
fn describe_gpu_job(job: &crate::broker::preempt::GpuJob) -> String {
    let mut out = format!(
        "{}/{} ({} GPU, {}): {}",
        job.job, job.node, job.gpus, job.class, job.state
    );
    if let Some(release) = job.release {
        out.push_str(&format!(", {release}"));
    }
    if let Some(why) = &job.release_fallback {
        out.push_str(&format!(" ({why})"));
    }
    if let Some(secs) = job.lose_if_now_secs {
        out.push_str(&format!(
            ", `now` loses {}",
            crate::human_duration::format_secs(secs)
        ));
    }
    if let Some(secs) = job.next_checkpoint_in_secs {
        out.push_str(&format!(
            ", next save in {}",
            crate::human_duration::format_secs(secs)
        ));
    }
    if !job.preemptible {
        out.push_str(", cannot give the GPU back");
    } else if !job.drain {
        out.push_str(", cannot wait for its next save");
    }
    out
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
    if let Some(ram) = profile.slice_caps.ram_bytes {
        out.push_str(&format!(
            "; their slice at ram {}G",
            ram as f64 / (1u64 << 30) as f64
        ));
    }
    if let Some(reserve) = profile.free_ram_reserve {
        out.push_str(&format!(
            "; their jobs use what memory is free less {}G for the desktop",
            reserve as f64 / (1u64 << 30) as f64
        ));
    }
    if let Some(release) = profile.release {
        out.push_str(&format!("; takes the GPU back with {release}"));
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
    if let Some(name) = &args.profile
        && cfg.presence.profile_named(name).is_none()
    {
        let known: Vec<&str> = cfg.presence.profiles().map(|(n, _)| n).collect();
        return Err(CliExit::new(
            EXIT_USAGE,
            format!(
                "--profile {name}: there is no such profile in {}; the profiles are {}",
                config_name(cfg.source.as_deref()),
                known.join(", ")
            ),
        ));
    }
    let release = args
        .release
        .as_deref()
        .map(str::parse::<ReleaseMode>)
        .transpose()
        .map_err(|e| CliExit::new(EXIT_USAGE, e))?;
    let dir = crate::paths::admission_state_dir()?;
    let now = presence::now_unix_ms();
    let ov = PresenceOverride::new(state, now, for_ms, who(), args.reason)
        .with_profile(args.profile)
        .with_release(release);
    presence::store_override(&dir, &ov)?;
    let profile = cfg
        .presence
        .profile_for(state, ov.profile.as_deref())
        .0
        .to_string();
    if args.json {
        return crate::cli::json_out::emit("blut.presence-set-result/v1", {
            let mut result = json!({
                "state": state,
                "since_unix_ms": now,
                "until_unix_ms": ov.until_unix_ms,
                "profile": profile,
                "by": ov.by,
            });
            if let Some(release) = ov.release {
                result["release"] = json!(release);
            }
            if let Some(reason) = &ov.reason {
                result["reason"] = json!(reason);
            }
            result
        });
    }
    let release = match ov.release {
        Some(mode) => format!(", GPU taken back with {mode}"),
        None => String::new(),
    };
    println!(
        "presence: {state} (profile {profile}{release}) for {} (until unix ms {}); \
         `blut host presence clear` ends it",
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

/// `by mode: mode responsive (set by me@host): the desktop first (present
/// profile, paused) (mode responsive, set live)` as `show` prints it.
pub(crate) fn describe_rule(choice: &presence::Choice) -> String {
    let mode = choice.mode.as_str();
    let source = if choice.mode_source == "set" {
        "set live"
    } else {
        "broker.toml"
    };
    format!(
        "by {}: {} (mode {mode}, {source})",
        choice.rule.as_str(),
        choice.why
    )
}

/// `blut host presence mode --json`.
const MODE_RESULT_SCHEMA: &str = "blut.presence-mode-result/v1";

fn mode(args: ModeArgs) -> anyhow::Result<()> {
    let cfg = crate::config::broker::load()?;
    if !cfg.presence.is_enabled() {
        anyhow::bail!(
            "presence is off (no [presence] in {}): a mode would change nothing",
            config_name(cfg.source.as_deref())
        );
    }
    let configured = cfg.presence.mode.as_str();
    if args.reset {
        let dir = crate::paths::locate_admission_state_dir()?;
        let cleared = presence::clear_mode(&dir)?;
        if args.json {
            return crate::cli::json_out::emit(
                MODE_RESULT_SCHEMA,
                json!({ "reset": cleared, "mode": configured, "source": "broker.toml" }),
            );
        }
        println!(
            "presence mode: {configured} (broker.toml){}",
            if cleared {
                ""
            } else {
                "; no live mode was set"
            }
        );
        return Ok(());
    }
    let mode: ParticipationMode = args
        .mode
        .as_deref()
        .unwrap_or("auto")
        .parse()
        .map_err(|e: String| CliExit::new(EXIT_USAGE, e))?;
    let responsive = match (args.paused, args.limited) {
        (true, _) => Some(Responsive::Paused),
        (_, true) => Some(Responsive::Limited),
        _ => None,
    };
    if responsive.is_some() && mode != ParticipationMode::Responsive {
        return Err(CliExit::new(
            EXIT_USAGE,
            "--paused and --limited go with responsive",
        ));
    }
    let now = presence::now_unix_ms();
    let until = match &args.for_ {
        None => None,
        Some(text) => {
            let duration = crate::human_duration::parse(text)
                .map_err(|e| CliExit::new(EXIT_USAGE, format!("--for {text}: {e}")))?;
            let for_ms = u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
            if for_ms == 0 {
                return Err(CliExit::new(EXIT_USAGE, "--for must be longer than 0s"));
            }
            Some(now.saturating_add(for_ms))
        }
    };
    let setting = ModeSetting {
        schema: presence::MODE_SCHEMA.to_string(),
        mode,
        responsive,
        set_unix_ms: now,
        until_unix_ms: until,
        by: who(),
        reason: args.reason,
    };
    let dir = crate::paths::admission_state_dir()?;
    presence::store_mode(&dir, &setting)?;
    let flavour = (mode == ParticipationMode::Responsive)
        .then(|| responsive.unwrap_or(cfg.presence.responsive).as_str());
    if args.json {
        let mut result = json!({
            "mode": mode,
            "source": "set",
            "since_unix_ms": now,
            "by": setting.by,
        });
        if let Some(flavour) = flavour {
            result["responsive"] = json!(flavour);
        }
        if let Some(until) = until {
            result["until_unix_ms"] = json!(until);
        }
        if let Some(reason) = &setting.reason {
            result["reason"] = json!(reason);
        }
        return crate::cli::json_out::emit(MODE_RESULT_SCHEMA, result);
    }
    let flavour = flavour.map(|f| format!(" ({f})")).unwrap_or_default();
    let lasts = match until {
        Some(until) => format!(
            "for {}",
            crate::human_duration::format_secs(until.saturating_sub(now) / 1000)
        ),
        None => "until it is reset".to_string(),
    };
    println!(
        "presence mode: {}{flavour} {lasts}; `blut host presence mode --reset` returns to \
         broker.toml's mode ({configured}). An override or a time window still comes first.",
        mode.as_str()
    );
    Ok(())
}
