// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Presence (0.4 scheduling track, docs/HOST_SCHEDULING.md, S2b): whether
//! the owner is at the machine, and the admission envelope that keeps the
//! classes they name within the profile in force (HTCondor's START). Nothing
//! is frozen here; the presence tick (S2c-tick-freeze) acts on running work.
//!
//! - [`step`] is the pure state machine: the previous record, the readings
//!   and the config give the next record and whether a freeze or a thaw is
//!   wanted.
//! - `presence.json` ([`PresenceRecord`]) and `presence_override.json`
//!   ([`PresenceOverride`]) live in the admission state directory and are
//!   written atomically. A record written under test seams
//!   (`source = "seam"`) reads as unknown in any process without the same
//!   seam variables.
//! - [`effective`] is the state admission uses: a valid override, else a
//!   record fresher than three ticks, else unknown (which uses the present
//!   profile).
//! - [`envelope_holds`] holds a ticket of a capped class when the live leases
//!   of those classes plus the ticket exceed the profile's caps. Nested
//!   tickets and interactive work are never held.
//! - [`view`] is read-only: it reads `presence.json` and
//!   `presence_override.json` only. No probes, no `loginctl`, no
//!   `readings.json` refresh, no lock waits, and nothing created. It returns
//!   `None` when `[presence]` is absent.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use blut_types::admission::{HoldKind, HoldNumbers, HoldReason, QueueClass, ResourceNeeds};
use blut_types::sched::{
    PRESENCE_SOURCE_LIVE, PRESENCE_SOURCE_OVERRIDE, PRESENCE_SOURCE_SEAM, PresenceState,
    PresenceView, ReleaseMode,
};
use serde::{Deserialize, Serialize};

use super::presence_triggers::TriggerHit;
use super::queue_policy::{LeaseView, Waiting};
use super::rules::{Metric, Reading, Readings};
use crate::config::broker::BrokerConfig;
use crate::config::broker::pools::CapacityConfig;
use crate::config::broker::presence::{
    NoSession, ParticipationMode, PresenceConfig, Responsive, Window,
};
use crate::error::{Result, TrainError};

/// The state file, in the admission state directory.
pub(crate) const PRESENCE_FILE: &str = "presence.json";
/// The override file, in the admission state directory.
pub(crate) const OVERRIDE_FILE: &str = "presence_override.json";
/// `schema` of `presence.json`.
pub(crate) const PRESENCE_SCHEMA: &str = "blut.presence/v1";
/// `schema` of `presence_override.json`.
pub(crate) const OVERRIDE_SCHEMA: &str = "blut.presence-override/v1";
/// The longest override: an override always ends.
pub(crate) const MAX_OVERRIDE_MS: u64 = 24 * 3600 * 1000;
/// `presence.json` older than this many ticks reads as unknown.
pub(crate) const STALE_TICKS: u64 = 3;
/// The test seams (docs/HOST_SCHEDULING.md, Test seams). A record written
/// while any is set carries them, and only a process with the same values
/// believes it.
pub(crate) const SEAM_VARS: [&str; 7] = [
    "BLUT_LOGINCTL",
    "BLUT_PROC_PRESSURE",
    "BLUT_CGROUP_ROOT",
    "BLUT_SYSFS_ROOT",
    "BLUT_BUSCTL",
    "BLUT_XPROP",
    "BLUT_PROC_ROOT",
];

/// The seam variables set in this process, by name.
pub(crate) fn current_seams() -> BTreeMap<String, String> {
    SEAM_VARS
        .iter()
        .filter_map(|key| {
            std::env::var(key)
                .ok()
                .filter(|v| !v.is_empty())
                .map(|v| (key.to_string(), v))
        })
        .collect()
}

pub(crate) fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

// ── presence.json ───────────────────────────────────────────────────────

/// `presence.json`: the state the last tick saw, its hysteresis counters and
/// the readings behind it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct PresenceRecord {
    pub(crate) schema: String,
    pub(crate) state: PresenceState,
    /// Since when the state holds (unix ms).
    pub(crate) since_unix_ms: u64,
    /// When the tick that wrote this ran (unix ms).
    pub(crate) tick_unix_ms: u64,
    /// `live` or `seam` (`override` is accepted).
    pub(crate) source: String,
    /// The seam variables of the writer, when `source` is `seam`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) seams: BTreeMap<String, String>,
    /// The rule that decided the state.
    pub(crate) why: String,
    /// Ticks of unlocked activity in a row.
    pub(crate) active_ticks: u32,
    /// Ticks in a row with a pressure signal above its threshold.
    pub(crate) hot_ticks: u32,
    /// Ticks in a row with every pressure signal at or below its threshold.
    pub(crate) calm_ticks: u32,
    /// Since when pressure has been calm (unix ms).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) calm_since_unix_ms: Option<u64>,
    /// The present profile's `gpu_hold` reading, when it was readable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_reading: Option<f64>,
    /// Nodes frozen for presence (kept by the presence tick).
    pub(crate) frozen: u32,
    /// The last presence freeze (kept by the presence tick).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) last_freeze_unix_ms: Option<u64>,
    /// Every reading the step took, in the readings-file form.
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub(crate) readings: serde_json::Map<String, serde_json::Value>,
    /// The trigger in force and the profile it selects (PT-GAME).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) trigger: Option<TriggerHit>,
}

impl Default for PresenceRecord {
    fn default() -> Self {
        Self {
            schema: PRESENCE_SCHEMA.to_string(),
            state: PresenceState::Unknown,
            since_unix_ms: 0,
            tick_unix_ms: 0,
            source: PRESENCE_SOURCE_LIVE.to_string(),
            seams: BTreeMap::new(),
            why: String::new(),
            active_ticks: 0,
            hot_ticks: 0,
            calm_ticks: 0,
            calm_since_unix_ms: None,
            gpu_reading: None,
            frozen: 0,
            last_freeze_unix_ms: None,
            readings: serde_json::Map::new(),
            trigger: None,
        }
    }
}

impl PresenceRecord {
    /// Mark where the readings came from: `seam` with `seams` when any seam
    /// variable is set, `live` otherwise.
    pub(crate) fn with_seams(mut self, seams: BTreeMap<String, String>) -> Self {
        self.source = if seams.is_empty() {
            PRESENCE_SOURCE_LIVE
        } else {
            PRESENCE_SOURCE_SEAM
        }
        .to_string();
        self.seams = seams;
        self
    }

    /// Whether a process with `seams` may believe the record: a seam record
    /// only under exactly the same seams.
    pub(crate) fn trusted(&self, seams: &BTreeMap<String, String>) -> bool {
        match self.source.as_str() {
            PRESENCE_SOURCE_LIVE | PRESENCE_SOURCE_OVERRIDE => true,
            PRESENCE_SOURCE_SEAM => !self.seams.is_empty() && &self.seams == seams,
            _ => false,
        }
    }

    /// Whether the record is at most [`STALE_TICKS`] ticks old at `now_ms`.
    pub(crate) fn fresh(&self, cfg: &PresenceConfig, now_ms: u64) -> bool {
        now_ms.saturating_sub(self.tick_unix_ms) <= stale_after_ms(cfg)
    }
}

fn stale_after_ms(cfg: &PresenceConfig) -> u64 {
    cfg.tick_secs
        .saturating_mul(STALE_TICKS)
        .saturating_mul(1000)
}

/// Read `presence.json`. `None` when it is missing or does not parse.
/// Creates nothing.
pub(crate) fn load_record(dir: &Path) -> Option<PresenceRecord> {
    let bytes = std::fs::read(dir.join(PRESENCE_FILE)).ok()?;
    let record: PresenceRecord = serde_json::from_slice(&bytes).ok()?;
    (record.schema == PRESENCE_SCHEMA).then_some(record)
}

/// The record a tick or `presence show` steps from: the stored one when this
/// process believes it and it is fresh, else a blank unknown one.
///
/// A believed record that is stale still gives its trigger: the trigger's
/// profile was really applied (its caps stay on the slice until a tick
/// lifts them), so its end is logged and its linger timed from when its
/// source was last seen, however late the next tick comes.
pub(crate) fn previous(dir: &Path, cfg: &PresenceConfig, now_ms: u64) -> PresenceRecord {
    let seams = current_seams();
    match load_record(dir).filter(|r| r.trusted(&seams)) {
        Some(record) if record.fresh(cfg, now_ms) => record,
        Some(stale) => PresenceRecord {
            trigger: stale.trigger,
            ..PresenceRecord::default()
        },
        None => PresenceRecord::default(),
    }
}

/// Write `presence.json` atomically, creating the directory.
#[allow(dead_code)] // the presence tick (S2c-tick-freeze) writes through it
pub(crate) fn store_record(dir: &Path, record: &PresenceRecord) -> Result<()> {
    write_json_atomic(dir, PRESENCE_FILE, record)
}

// ── presence_override.json ──────────────────────────────────────────────

/// `presence_override.json`, written by `blut host presence set`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PresenceOverride {
    #[serde(default)]
    pub(crate) schema: String,
    pub(crate) state: PresenceState,
    #[serde(default)]
    pub(crate) set_unix_ms: u64,
    /// Mandatory: an override always ends.
    pub(crate) until_unix_ms: u64,
    #[serde(default)]
    pub(crate) by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<String>,
    #[serde(default)]
    pub(crate) source: String,
    /// The profile in force while the override lasts (`--profile`), instead
    /// of the state's; `None` keeps the state's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) profile: Option<String>,
    /// How the profile takes the GPU back while the override lasts
    /// (`--release`, docs/PARTICIPATION.md P12); `None` leaves it to the
    /// profile and `[presence] release`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) release: Option<ReleaseMode>,
}

impl PresenceOverride {
    /// `state` from `now_ms` for `for_ms`, set by `by`.
    pub(crate) fn new(
        state: PresenceState,
        now_ms: u64,
        for_ms: u64,
        by: impl Into<String>,
        reason: Option<String>,
    ) -> Self {
        Self {
            schema: OVERRIDE_SCHEMA.to_string(),
            state,
            set_unix_ms: now_ms,
            until_unix_ms: now_ms.saturating_add(for_ms),
            by: by.into(),
            reason,
            source: PRESENCE_SOURCE_OVERRIDE.to_string(),
            profile: None,
            release: None,
        }
    }

    /// Select `profile` while the override lasts.
    pub(crate) fn with_profile(mut self, profile: Option<String>) -> Self {
        self.profile = profile;
        self
    }

    /// Take the GPU back with `release` while the override lasts.
    pub(crate) fn with_release(mut self, release: Option<ReleaseMode>) -> Self {
        self.release = release;
        self
    }

    /// Whether the override is in force at `now_ms`: present or away, not
    /// ended, and ending within [`MAX_OVERRIDE_MS`].
    pub(crate) fn valid_at(&self, now_ms: u64) -> bool {
        self.schema == OVERRIDE_SCHEMA
            && self.state != PresenceState::Unknown
            && self.until_unix_ms > now_ms
            && self.until_unix_ms - now_ms <= MAX_OVERRIDE_MS
    }
}

/// The override in force at `now_ms`. An expired, unreadable or malformed
/// override is ignored. Creates nothing.
pub(crate) fn load_override(dir: &Path, now_ms: u64) -> Option<PresenceOverride> {
    let bytes = std::fs::read(dir.join(OVERRIDE_FILE)).ok()?;
    let ov: PresenceOverride = serde_json::from_slice(&bytes).ok()?;
    ov.valid_at(now_ms).then_some(ov)
}

/// Write `presence_override.json` atomically, creating the directory.
pub(crate) fn store_override(dir: &Path, ov: &PresenceOverride) -> Result<()> {
    write_json_atomic(dir, OVERRIDE_FILE, ov)
}

/// Remove `presence_override.json`. `true` when there was one.
pub(crate) fn clear_override(dir: &Path) -> Result<bool> {
    let path = dir.join(OVERRIDE_FILE);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Write `value` as `dir/name` through a temp file and a rename.
fn write_json_atomic(dir: &Path, name: &str, value: &impl Serialize) -> Result<()> {
    std::fs::create_dir_all(dir).map_err(|source| TrainError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let body = serde_json::to_vec_pretty(value)
        .map_err(|e| TrainError::other(format!("serialize {name}: {e}")))?;
    let path = dir.join(name);
    let tmp = dir.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, body).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    std::fs::rename(&tmp, &path).map_err(|source| {
        let _ = std::fs::remove_file(&tmp);
        TrainError::Io { path, source }
    })
}

// ── The state machine ───────────────────────────────────────────────────

/// What one [`step`] concluded.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Step {
    /// The next record (`source` live; mark seams with
    /// [`PresenceRecord::with_seams`]).
    pub(crate) record: PresenceRecord,
    /// Present, and a pressure signal hot for `hot_ticks` ticks: the tick may
    /// freeze one victim.
    pub(crate) want_freeze: bool,
    /// Away, or present with pressure calm for `calm_ticks` ticks and
    /// `continue_idle_secs`: the tick may thaw.
    pub(crate) want_thaw: bool,
}

/// A reading's value: `Ok(None)` when missing, `Err` when it failed or is
/// not a number.
fn value(reading: &Reading) -> std::result::Result<Option<f64>, String> {
    match reading {
        Reading::Value(v) if v.is_finite() => Ok(Some(*v)),
        Reading::Value(v) => Err(format!("{v} is not a number")),
        Reading::Missing(_) => Ok(None),
        Reading::Error(why) => Err(why.clone()),
    }
}

fn secs(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}s", v as i64)
    } else {
        format!("{v:.1}s")
    }
}

/// The next presence record from `prev`, the `readings` and `cfg` at
/// `now_ms`. Pure apart from what `readings` does.
///
/// - Present at once on an active remote session that saw input within
///   `remote_idle_secs` (`remote_is_present`), or on any `present_if`
///   reading above its threshold. An idle remote session (an SSH shell left
///   open) does not count, nor does one that shows no activity at all.
/// - A reading error gives unknown.
/// - No graphical session (idle and lock both missing) gives `no_session`.
/// - Away when locked for at least `lock_away_secs` or idle for at least
///   `away_idle_secs`.
/// - Unlocked activity (idle below `busy_idle_secs`) gives present at once
///   from present or unknown; from away only after `confirm_ticks` ticks in a
///   row that each saw new input (idle shorter than the time since the
///   previous tick), so one bump of the mouse is not a return.
/// - Anything between keeps the previous state.
pub(crate) fn step(
    prev: &PresenceRecord,
    readings: &dyn Readings,
    cfg: &PresenceConfig,
    now_ms: u64,
) -> Step {
    let mut seen: BTreeMap<String, Reading> = BTreeMap::new();
    let mut read = |metric: &Metric| {
        let reading = readings.read(metric);
        seen.insert(metric.key(), reading.clone());
        reading
    };
    let idle = read(&Metric::SessionIdleSecs);
    let locked = read(&Metric::SessionLockedSecs);
    let remote = cfg.remote_is_present.then(|| read(&Metric::RemoteSessions));
    let remote_idle = cfg
        .remote_is_present
        .then(|| read(&Metric::RemoteSessionIdleSecs));
    let present_if: Vec<(String, Reading, f64)> = cfg
        .present_if
        .iter()
        .map(|p| (p.metric.key(), read(&p.metric), p.above))
        .collect();
    let signals: Vec<(Reading, f64)> = cfg
        .pressure
        .signals
        .iter()
        .map(|s| (read(&s.metric), s.above))
        .collect();
    let gpu = cfg.present.gpu_hold.as_ref().map(|h| read(&h.metric));
    let trigger_readings: Vec<Reading> = cfg
        .triggers
        .iter()
        .map(|t| read(&t.source.metric()))
        .collect();
    let trigger =
        super::presence_triggers::evaluate(prev.trigger.as_ref(), cfg, &trigger_readings, now_ms);

    let (state, why, active_ticks) = decide(
        prev,
        cfg,
        now_ms,
        &idle,
        &locked,
        remote.as_ref().zip(remote_idle.as_ref()),
        &present_if,
    );

    let hot = signals
        .iter()
        .any(|(r, above)| matches!(value(r), Ok(Some(v)) if v > *above));
    let calm = !signals.is_empty()
        && signals
            .iter()
            .all(|(r, above)| matches!(value(r), Ok(Some(v)) if v <= *above));
    let (hot_ticks, calm_ticks, calm_since) = if hot {
        (prev.hot_ticks.saturating_add(1), 0, None)
    } else if calm {
        (
            0,
            prev.calm_ticks.saturating_add(1),
            Some(prev.calm_since_unix_ms.unwrap_or(now_ms)),
        )
    } else {
        (0, 0, None)
    };
    let want_freeze = state == PresenceState::Present && hot_ticks >= cfg.pressure.hot_ticks;
    let want_thaw = match state {
        PresenceState::Away => true,
        PresenceState::Present => {
            calm_ticks >= cfg.pressure.calm_ticks
                && calm_since.is_some_and(|since| {
                    now_ms.saturating_sub(since)
                        >= cfg.freeze.continue_idle_secs.saturating_mul(1000)
                })
        }
        _ => false,
    };

    let since = if state == prev.state && prev.since_unix_ms != 0 {
        prev.since_unix_ms
    } else {
        now_ms
    };
    let record = PresenceRecord {
        schema: PRESENCE_SCHEMA.to_string(),
        state,
        since_unix_ms: since,
        tick_unix_ms: now_ms,
        source: PRESENCE_SOURCE_LIVE.to_string(),
        seams: BTreeMap::new(),
        why,
        active_ticks,
        hot_ticks,
        calm_ticks,
        calm_since_unix_ms: calm_since,
        gpu_reading: gpu.and_then(|r| value(&r).ok().flatten()),
        frozen: prev.frozen,
        last_freeze_unix_ms: prev.last_freeze_unix_ms,
        readings: seen
            .into_iter()
            .map(|(k, r)| (k, serde_json::to_value(&r).unwrap_or_default()))
            .collect(),
        trigger,
    };
    Step {
        record,
        want_freeze,
        want_thaw,
    }
}

/// Whether the session saw input since the previous tick: idle shorter than
/// the time since that tick (at least `tick_secs`).
fn fresh_input(prev: &PresenceRecord, cfg: &PresenceConfig, now_ms: u64, idle: f64) -> bool {
    let tick_ms = cfg.tick_secs.saturating_mul(1000);
    let since_prev = if prev.tick_unix_ms == 0 {
        tick_ms
    } else {
        now_ms.saturating_sub(prev.tick_unix_ms).max(tick_ms)
    };
    idle * 1000.0 < since_prev as f64
}

/// The state, why, and the activity count.
fn decide(
    prev: &PresenceRecord,
    cfg: &PresenceConfig,
    now_ms: u64,
    idle: &Reading,
    locked: &Reading,
    remote: Option<(&Reading, &Reading)>,
    present_if: &[(String, Reading, f64)],
) -> (PresenceState, String, u32) {
    use PresenceState::{Away, Present, Unknown};
    // A remote session counts only with recent input: a shell left open is
    // not a person (an error or a missing idle time is no input).
    if let Some((sessions, idle)) = remote
        && let Ok(Some(n)) = value(sessions)
        && n >= 1.0
        && let Ok(Some(idle)) = value(idle)
        && idle < cfg.remote_idle_secs as f64
    {
        return (
            Present,
            format!(
                "{n} remote session(s), input {} ago (remote_idle_secs {})",
                secs(idle),
                cfg.remote_idle_secs
            ),
            0,
        );
    }
    let remote = remote.map(|(sessions, _)| sessions);
    for (key, reading, above) in present_if {
        if let Ok(Some(v)) = value(reading)
            && v > *above
        {
            return (
                Present,
                format!("present_if {key} = {v} (above {above})"),
                0,
            );
        }
    }
    let mut errors = Vec::new();
    let named = [("session_idle_secs", idle), ("session_locked_secs", locked)];
    for (key, reading) in named
        .into_iter()
        .chain(remote.map(|r| ("remote_sessions", r)))
        .chain(present_if.iter().map(|(k, r, _)| (k.as_str(), r)))
    {
        if let Err(why) = value(reading) {
            errors.push(format!("{key}: {why}"));
        }
    }
    if !errors.is_empty() {
        return (Unknown, format!("unreadable: {}", errors.join("; ")), 0);
    }
    let idle = value(idle).ok().flatten();
    let locked = value(locked).ok().flatten();
    if idle.is_none() && locked.is_none() {
        return match cfg.no_session {
            NoSession::Away => (Away, "no graphical session (no_session = away)".into(), 0),
            _ => (Unknown, "no graphical session".into(), 0),
        };
    }
    let locked = locked.unwrap_or(0.0);
    if locked > 0.0 && locked >= cfg.lock_away_secs as f64 {
        return (
            Away,
            format!(
                "locked for {} (lock_away_secs {})",
                secs(locked),
                cfg.lock_away_secs
            ),
            0,
        );
    }
    if let Some(idle) = idle
        && idle >= cfg.away_idle_secs as f64
    {
        return (
            Away,
            format!(
                "idle for {} (away_idle_secs {})",
                secs(idle),
                cfg.away_idle_secs
            ),
            0,
        );
    }
    if locked <= 0.0
        && let Some(idle) = idle
        && idle < cfg.busy_idle_secs as f64
    {
        if prev.state != Away {
            return (
                Present,
                format!(
                    "active: idle {} (busy_idle_secs {})",
                    secs(idle),
                    cfg.busy_idle_secs
                ),
                prev.active_ticks.saturating_add(1),
            );
        }
        // From away, only ticks that each saw new input count: one bump of
        // the mouse leaves idle short for a while, but it is one tick.
        if fresh_input(prev, cfg, now_ms, idle) {
            let ticks = prev.active_ticks.saturating_add(1);
            if ticks >= cfg.confirm_ticks {
                return (
                    Present,
                    format!(
                        "back: input in {ticks} ticks in a row (confirm_ticks {})",
                        cfg.confirm_ticks
                    ),
                    ticks,
                );
            }
            return (
                Away,
                format!(
                    "input in {ticks} of confirm_ticks {} while away",
                    cfg.confirm_ticks
                ),
                ticks,
            );
        }
    }
    (
        prev.state,
        format!("between the thresholds: keeps {}", prev.state),
        0,
    )
}

// ── presence_mode.json and the rule in force (P16) ─────────────────────

/// The live mode setting, in the admission state directory.
pub(crate) const MODE_FILE: &str = "presence_mode.json";
/// `schema` of `presence_mode.json`.
pub(crate) const MODE_SCHEMA: &str = "blut.presence-mode/v1";

/// What decides the profile in force, first match first (P16). Printed by
/// `blut host presence --help` and the docs.
pub(crate) const PRECEDENCE: &str = "an override (`blut host presence set`) > a time window \
     ([[presence.windows]]) > the mode (`blut host presence mode`, else [presence] mode) > \
     presence detection (triggers, idle and the lock)";

/// [`PRECEDENCE`] as `blut host presence --help` prints it.
pub(crate) const PRECEDENCE_HELP: &str = "What decides the profile in force, first match first: \
     an override (`blut host presence set`) > a time window ([[presence.windows]]) > the mode \
     (`blut host presence mode`, else [presence] mode) > presence detection (triggers, idle and \
     the lock).";

/// `presence_mode.json`, written by `blut host presence mode`: the mode in
/// force instead of `[presence] mode`, until it is reset (or ends, with
/// `--for`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ModeSetting {
    #[serde(default)]
    pub(crate) schema: String,
    pub(crate) mode: ParticipationMode,
    /// Limited or paused, for `responsive`; `None` is `[presence]
    /// responsive`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) responsive: Option<Responsive>,
    #[serde(default)]
    pub(crate) set_unix_ms: u64,
    /// When it ends; `None` lasts until it is reset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) until_unix_ms: Option<u64>,
    #[serde(default)]
    pub(crate) by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<String>,
}

impl ModeSetting {
    /// Whether it is in force at `now_ms`: this schema, and not ended.
    pub(crate) fn valid_at(&self, now_ms: u64) -> bool {
        self.schema == MODE_SCHEMA && self.until_unix_ms.is_none_or(|until| until > now_ms)
    }
}

/// The live mode setting in force at `now_ms`. An ended, unreadable or
/// malformed one is ignored. Creates nothing.
pub(crate) fn load_mode(dir: &Path, now_ms: u64) -> Option<ModeSetting> {
    let bytes = std::fs::read(dir.join(MODE_FILE)).ok()?;
    let setting: ModeSetting = serde_json::from_slice(&bytes).ok()?;
    setting.valid_at(now_ms).then_some(setting)
}

/// Write `presence_mode.json` atomically, creating the directory.
pub(crate) fn store_mode(dir: &Path, setting: &ModeSetting) -> Result<()> {
    write_json_atomic(dir, MODE_FILE, setting)
}

/// Remove `presence_mode.json`. `true` when there was one.
pub(crate) fn clear_mode(dir: &Path) -> Result<bool> {
    let path = dir.join(MODE_FILE);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// The mode in force: the live setting, else `[presence] mode`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ModeInForce {
    pub(crate) mode: ParticipationMode,
    pub(crate) responsive: Responsive,
    /// `set` (the live setting) or `broker.toml`.
    pub(crate) source: &'static str,
    /// The live setting, when it is in force.
    pub(crate) setting: Option<ModeSetting>,
}

impl ModeInForce {
    /// `[presence] mode`, with no live setting.
    pub(crate) fn configured(cfg: &PresenceConfig) -> Self {
        Self {
            mode: cfg.mode,
            responsive: cfg.responsive,
            source: "broker.toml",
            setting: None,
        }
    }
}

/// The mode in force at `now_ms`. Reads one file and creates nothing.
pub(crate) fn mode_in_force(dir: &Path, cfg: &PresenceConfig, now_ms: u64) -> ModeInForce {
    match load_mode(dir, now_ms) {
        Some(setting) => ModeInForce {
            mode: setting.mode,
            responsive: setting.responsive.unwrap_or(cfg.responsive),
            source: "set",
            setting: Some(setting),
        },
        None => ModeInForce::configured(cfg),
    }
}

/// The day (0 is Monday) and the minute after midnight of `now_ms` in the
/// host's local time zone; `None` when it cannot be told.
pub(crate) fn local_minute(now_ms: u64) -> Option<(usize, u32)> {
    let at = jiff::Timestamp::from_millisecond(i64::try_from(now_ms).ok()?).ok()?;
    let local = at.to_zoned_datetime(jiff::tz::TimeZone::system());
    let day = usize::try_from(local.weekday().to_monday_zero_offset()).ok()?;
    let minute = u32::try_from(i32::from(local.hour()) * 60 + i32::from(local.minute())).ok()?;
    Some((day, minute))
}

/// The first window of `cfg` covering the local `(day, minute)`.
pub(crate) fn window_covering(cfg: &PresenceConfig, at: Option<(usize, u32)>) -> Option<&Window> {
    let (day, minute) = at?;
    cfg.windows.iter().find(|w| w.covers(day, minute))
}

/// Which rule chose the profile in force (P16), in precedence order.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Rule {
    /// `blut host presence set`.
    Override,
    /// A `[[presence.windows]]` entry.
    Window,
    /// The mode: `blut host presence mode`, else `[presence] mode`.
    Mode,
    /// A `[[presence.triggers]]` entry (mode `auto`).
    Trigger,
    /// Presence detection: idle, the lock, the session (mode `auto`).
    #[default]
    Detection,
}

impl Rule {
    /// The name the reports print.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Rule::Override => "override",
            Rule::Window => "window",
            Rule::Mode => "mode",
            Rule::Trigger => "trigger",
            Rule::Detection => "detection",
        }
    }
}

/// The profile in force and why (P16): what [`choose`] picked.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Choice {
    /// The profile it selects; `None` is the state's (present, or away).
    pub(crate) profile: Option<String>,
    /// Responsive and paused: nothing new of the profile's classes starts.
    pub(crate) paused: bool,
    pub(crate) rule: Rule,
    pub(crate) why: String,
    /// The mode in force and where it came from.
    pub(crate) mode: ParticipationMode,
    pub(crate) mode_source: &'static str,
    /// The window in force, by name.
    pub(crate) window: Option<String>,
}

impl Choice {
    /// What the reports print under `rule`.
    pub(crate) fn json(&self) -> serde_json::Value {
        let mut out = serde_json::json!({
            "by": self.rule,
            "why": self.why,
            "mode": self.mode,
            "mode_source": self.mode_source,
            "paused": self.paused,
        });
        if let Some(window) = &self.window {
            out["window"] = serde_json::json!(window);
        }
        out
    }
}

/// The profile in force (P16), first match first: an override (its
/// `--profile`, else its state's), a time window (the responsive
/// profile), the mode (`responsive`: the responsive profile, limited or
/// paused; `background`: the background profile while present, away once
/// away and `idle_takes_over`), then presence detection (mode `auto`: a
/// trigger's profile, else the state's; with `idle_takes_over = false`,
/// away keeps the present profile). `state_why` is why the state is what
/// it is.
pub(crate) fn choose(
    cfg: &PresenceConfig,
    state: PresenceState,
    state_why: &str,
    ov: Option<&PresenceOverride>,
    trigger: Option<&TriggerHit>,
    mode: &ModeInForce,
    window: Option<&Window>,
) -> Choice {
    let base = Choice {
        mode: mode.mode,
        mode_source: mode.source,
        ..Choice::default()
    };
    let responsive = |flavour: Responsive, rule: Rule, why: String| Choice {
        profile: Some(cfg.responsive_profile.clone()),
        paused: flavour == Responsive::Paused,
        rule,
        why: format!(
            "{why}: the desktop first ({} profile, {})",
            cfg.responsive_profile,
            flavour.as_str()
        ),
        window: window.map(|w| w.name.clone()),
        ..base.clone()
    };
    if let Some(ov) = ov {
        return Choice {
            profile: ov.profile.clone(),
            rule: Rule::Override,
            why: state_why.to_string(),
            ..base
        };
    }
    if let Some(w) = window {
        return responsive(
            w.responsive.unwrap_or(mode.responsive),
            Rule::Window,
            format!("window {} ({})", w.name, w.describe()),
        );
    }
    let set_by = match &mode.setting {
        Some(setting) if setting.by.is_empty() => " (set)".to_string(),
        Some(setting) => format!(" (set by {})", setting.by),
        None => String::new(),
    };
    match mode.mode {
        ParticipationMode::Responsive => {
            return responsive(
                mode.responsive,
                Rule::Mode,
                format!("mode responsive{set_by}"),
            );
        }
        ParticipationMode::Background if !(state == PresenceState::Away && cfg.idle_takes_over) => {
            return Choice {
                profile: Some(cfg.background_profile.clone()),
                rule: Rule::Mode,
                why: format!(
                    "mode background{set_by}: jobs finish in the background ({} profile)",
                    cfg.background_profile
                ),
                ..base
            };
        }
        _ => {}
    }
    if let Some(t) = trigger
        && mode.mode == ParticipationMode::Auto
    {
        return Choice {
            profile: Some(t.profile.clone()),
            rule: Rule::Trigger,
            why: format!("trigger {}: {}", t.trigger, t.why),
            ..base
        };
    }
    if state == PresenceState::Away && !cfg.idle_takes_over {
        return Choice {
            profile: Some("present".to_string()),
            rule: Rule::Detection,
            why: format!(
                "{state_why}; idle_takes_over = false keeps the present profile while away"
            ),
            ..base
        };
    }
    Choice {
        why: state_why.to_string(),
        ..base
    }
}

// ── What admission uses ─────────────────────────────────────────────────

/// The state admission uses at one moment, and where it came from.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Effective {
    pub(crate) state: PresenceState,
    pub(crate) since_unix_ms: u64,
    /// `live`, `override` or `seam`.
    pub(crate) source: String,
    pub(crate) override_until_unix_ms: Option<u64>,
    pub(crate) frozen: u32,
    /// The `gpu_hold` reading of a fresh record this process believes.
    pub(crate) gpu_reading: Option<f64>,
    pub(crate) why: String,
    /// The trigger of a fresh record this process believes, unless an
    /// override is in force (PT-GAME).
    pub(crate) trigger: Option<TriggerHit>,
    /// The override in force, when one is.
    pub(crate) overridden: Option<PresenceOverride>,
    /// The profile in force and the rule that chose it (P16).
    pub(crate) choice: Choice,
}

impl Effective {
    /// The profile in force and its name, as [`choose`] picked it: an
    /// override's `--profile`, a window's or the mode's, a trigger's, else
    /// the state's.
    pub(crate) fn profile<'a>(
        &'a self,
        cfg: &'a PresenceConfig,
    ) -> (
        &'a str,
        &'a crate::config::broker::presence::PresenceProfile,
    ) {
        cfg.profile_for(self.state, self.choice.profile.as_deref())
    }

    /// The release mode in force and where it came from (P12).
    pub(crate) fn release(
        &self,
        cfg: &PresenceConfig,
    ) -> (ReleaseMode, crate::config::broker::presence::ReleaseSource) {
        let (_, profile) = self.profile(cfg);
        cfg.release_mode(
            self.overridden.as_ref().and_then(|ov| ov.release),
            self.trigger
                .as_ref()
                .filter(|_| self.choice.rule == Rule::Trigger)
                .map(|t| (t.trigger.as_str(), t.profile.as_str())),
            profile,
        )
    }
}

/// The state and the profile in force after a tick that wrote `record`,
/// by the precedence of [`choose`] (P16): a valid override wins and ends
/// any trigger's say (its `--profile`, else its state's), then a window,
/// the mode, the record's trigger and its state.
pub(crate) fn in_force(
    dir: &Path,
    cfg: &PresenceConfig,
    record: &PresenceRecord,
    ov: Option<&PresenceOverride>,
    now_ms: u64,
) -> (PresenceState, Choice) {
    let state = ov.map_or(record.state, |ov| ov.state);
    let why = match ov {
        Some(ov) => format!("override by {}", ov.by),
        None => record.why.clone(),
    };
    let choice = choose(
        cfg,
        state,
        &why,
        ov,
        record.trigger.as_ref(),
        &mode_in_force(dir, cfg, now_ms),
        window_covering(cfg, local_minute(now_ms)),
    );
    (state, choice)
}

/// The state in force at `now_ms`: a valid override, else a `presence.json`
/// fresher than [`STALE_TICKS`] ticks that this process believes, else
/// unknown. Reads two files and creates nothing.
pub(crate) fn effective(dir: &Path, cfg: &PresenceConfig, now_ms: u64) -> Effective {
    let seams = current_seams();
    let record = load_record(dir);
    let mut out = match &record {
        None => Effective {
            state: PresenceState::Unknown,
            since_unix_ms: 0,
            source: PRESENCE_SOURCE_LIVE.to_string(),
            override_until_unix_ms: None,
            frozen: 0,
            gpu_reading: None,
            why: "no presence.json yet".into(),
            trigger: None,
            overridden: None,
            choice: Choice::default(),
        },
        Some(r) if !r.trusted(&seams) => Effective {
            state: PresenceState::Unknown,
            since_unix_ms: r.since_unix_ms,
            source: r.source.clone(),
            override_until_unix_ms: None,
            frozen: 0,
            gpu_reading: None,
            why: "presence.json was written under test seams this process does not have".into(),
            trigger: None,
            overridden: None,
            choice: Choice::default(),
        },
        Some(r) if !r.fresh(cfg, now_ms) => Effective {
            state: PresenceState::Unknown,
            since_unix_ms: r.tick_unix_ms.saturating_add(stale_after_ms(cfg)),
            source: r.source.clone(),
            override_until_unix_ms: None,
            frozen: r.frozen,
            gpu_reading: None,
            why: format!(
                "presence.json is stale: last tick {}s ago",
                now_ms.saturating_sub(r.tick_unix_ms) / 1000
            ),
            trigger: None,
            overridden: None,
            choice: Choice::default(),
        },
        Some(r) => Effective {
            state: r.state,
            since_unix_ms: r.since_unix_ms,
            source: r.source.clone(),
            override_until_unix_ms: None,
            frozen: r.frozen,
            gpu_reading: r.gpu_reading,
            why: r.why.clone(),
            trigger: r.trigger.clone(),
            overridden: None,
            choice: Choice::default(),
        },
    };
    if let Some(ov) = load_override(dir, now_ms) {
        out.state = ov.state;
        out.since_unix_ms = ov.set_unix_ms;
        out.source = PRESENCE_SOURCE_OVERRIDE.to_string();
        out.override_until_unix_ms = Some(ov.until_unix_ms);
        out.trigger = None;
        out.why = match &ov.reason {
            Some(reason) => format!("override by {}: {reason}", ov.by),
            None => format!("override by {}", ov.by),
        };
        out.overridden = Some(ov);
    }
    out.choice = choose(
        cfg,
        out.state,
        &out.why,
        out.overridden.as_ref(),
        out.trigger.as_ref(),
        &mode_in_force(dir, cfg, now_ms),
        window_covering(cfg, local_minute(now_ms)),
    );
    out
}

fn fmt_amount(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// A `presence.gpu` hold when `used` plus `need` exceeds the GPU cap of
/// `caps`, unless GPU is already in `held`. CPU is no admission resource of
/// the envelope (RAM is, [`ram_cap_hold`]): it is a participation cap on BLUT's slice
/// (PT-CAP, `broker::presence_caps`), which the kernel enforces.
fn cap_holds(
    out: &mut Vec<HoldReason>,
    held: &mut BTreeSet<&'static str>,
    caps: &CapacityConfig,
    used: &[&ResourceNeeds],
    need: &ResourceNeeds,
    scope: &str,
) {
    let Some(cap) = caps.gpu.map(u64::from) else {
        return;
    };
    let in_use = used
        .iter()
        .fold(0u64, |acc, n| acc.saturating_add(u64::from(n.gpu.count)));
    let mine = u64::from(need.gpu.count);
    if mine == 0 || in_use.saturating_add(mine) <= cap || held.contains("gpu") {
        return;
    }
    held.insert("gpu");
    out.push(
        HoldReason::new("presence.gpu", HoldKind::Presence)
            .with_resource("gpu")
            .with_current(in_use as f64)
            .with_limit("<=", cap as f64)
            .with_unit("")
            // The cap is the profile's; the reading sums the leases.
            .with_numbers(HoldNumbers::Cap)
            .with_reason(format!("needs {}; {scope}", fmt_amount(mine as f64))),
    );
}

/// A `presence.ram` hold when the leases of the capped classes plus `need`
/// would not fit the profile's RAM cap `cap` (P14, the 2026-12-24 decision:
/// while present, BLUT's jobs fit the profile's `ram`). A lease counts the
/// larger of its footprint and what its units use now. The cap is the
/// slice's `MemoryMax=` (PT-CAP), so a node started over it would be killed
/// for memory there; it waits instead, until a lease ends or the owner
/// leaves.
fn ram_cap_hold(
    out: &mut Vec<HoldReason>,
    cap: u64,
    leases: &[&LeaseView],
    need: u64,
    scope: &str,
) {
    let in_use = leases.iter().fold(0u64, |acc, l| {
        acc.saturating_add(l.needs.ram_bytes.max(l.ram_actual.unwrap_or(0)))
    });
    if need == 0 || in_use.saturating_add(need) <= cap {
        return;
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let round = |v: f64| (v * 100.0).round() / 100.0;
    out.push(
        HoldReason::new("presence.ram", HoldKind::Presence)
            .with_resource("ram")
            .with_current(round(gib(in_use)))
            .with_limit("<=", round(gib(cap)))
            .with_unit("G")
            .with_numbers(HoldNumbers::Cap)
            .with_reason(format!(
                "needs {}G; {scope}, and its jobs fit that profile's ram",
                fmt_amount(round(gib(need)))
            )),
    );
}

/// A `presence.ram` hold when what is in use plus `need` would leave less
/// than `reserve` of the host's memory free (owner decision of 2027-01-01,
/// docs/PARTICIPATION.md P15): the free-memory budget of a profile with
/// `ram = "free"`. In use is every BLUT lease at the larger of its
/// footprint and what its units use now, and everything outside BLUT (the
/// `memory` reading of this admission). Read afresh at every poll, so a
/// desktop that grows shrinks the budget at once, and one that shrinks
/// gives it back; it never touches a running job.
fn free_ram_hold(
    out: &mut Vec<HoldReason>,
    memory: &super::mem_admit::LiveMemory,
    reserve: u64,
    leases: &[LeaseView],
    need: u64,
    scope: &str,
) {
    let jobs = leases.iter().filter(|l| !l.outside).fold(0u64, |acc, l| {
        acc.saturating_add(l.needs.ram_bytes.max(l.ram_actual.unwrap_or(0)))
    });
    let in_use = jobs.saturating_add(memory.outside);
    let budget = memory.total.saturating_sub(reserve);
    if need == 0 || in_use.saturating_add(need) <= budget {
        return;
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let round = |v: f64| (v * 100.0).round() / 100.0;
    out.push(
        HoldReason::new("presence.ram", HoldKind::Presence)
            .with_resource("ram")
            .with_current(round(gib(in_use)))
            .with_limit("<=", round(gib(budget)))
            .with_unit("G")
            .with_numbers(HoldNumbers::Cap)
            .with_reason(format!(
                "needs {}G; {scope}, and its jobs use only what is free less its {}G \
                 ram_reserve; {}G of it is in use outside BLUT's jobs",
                fmt_amount(round(gib(need))),
                fmt_amount(round(gib(reserve))),
                fmt_amount(round(gib(memory.outside)))
            )),
    );
}

/// The presence holds of `t` at `now_ms`, given the live `leases` and the
/// `memory` reading of this admission (`None`: none could be taken): for a
/// ticket of a class the profile in force caps, `presence.gpu` where the
/// leases of those classes plus the ticket exceed the profile's GPU cap (or
/// the class's own sub-cap), `presence.ram` where their RAM would not fit
/// the profile's fixed `ram` (P14) or its free-memory budget (`ram =
/// "free"`, P15; a missing reading bounds nothing, as for the box), or for
/// GPU work while present and `gpu_hold` reads high. CPU is never held here
/// (PT-CAP). Nested tickets and interactive work are never held. A
/// presence hold is external: the ticket keeps its place and reserves
/// nothing.
pub(crate) fn envelope_holds(
    dir: &Path,
    cfg: &BrokerConfig,
    t: &Waiting,
    leases: &[LeaseView],
    memory: Option<&super::mem_admit::LiveMemory>,
    now_ms: u64,
) -> Vec<HoldReason> {
    let presence = &cfg.presence;
    if !presence.is_enabled() || t.nested || t.class == QueueClass::Interactive {
        return Vec::new();
    }
    let eff = effective(dir, presence, now_ms);
    let (name, profile) = eff.profile(presence);
    if !profile.caps_class(t.class) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut held = BTreeSet::new();
    let group: Vec<&ResourceNeeds> = leases
        .iter()
        .filter(|l| l.class.is_some_and(|c| profile.caps_class(c)))
        .map(|l| &l.needs)
        .collect();
    let classes: Vec<&str> = profile.classes.iter().map(|c| c.as_str()).collect();
    let scope = format!(
        "{} ({}): the {name} profile caps {}",
        eff.state,
        eff.source,
        classes.join(", ")
    );
    if eff.choice.paused {
        // Responsive and paused (P16): nothing new of the capped classes
        // starts; it keeps its place until the pause ends. A hold can go to
        // a mesh peer (`WorkerVerdict::Held`), so its reason is fixed words
        // only: the rule's `why` can carry an override's `by` and `reason`
        // and stays in the local views.
        out.push(
            HoldReason::new("presence.paused", HoldKind::Presence)
                .with_resource("start")
                .with_reason(format!(
                    "{scope}; paused by the {} rule: nothing new starts until it ends",
                    eff.choice.rule.as_str()
                )),
        );
    }
    cap_holds(&mut out, &mut held, &profile.caps, &group, &t.needs, &scope);
    if let Some(cap) = profile.slice_caps.ram_bytes {
        let capped: Vec<&LeaseView> = leases
            .iter()
            .filter(|l| !l.outside && l.class.is_some_and(|c| profile.caps_class(c)))
            .collect();
        ram_cap_hold(&mut out, cap, &capped, t.needs.ram_bytes, &scope);
    }
    if let (Some(reserve), Some(memory)) = (profile.free_ram_reserve, memory) {
        let reserve = reserve.max(cfg.queue.admission().reserve);
        free_ram_hold(&mut out, memory, reserve, leases, t.needs.ram_bytes, &scope);
    }
    if let Some(sub) = profile.class_caps.get(&t.class) {
        let mine: Vec<&ResourceNeeds> = leases
            .iter()
            .filter(|l| l.class == Some(t.class))
            .map(|l| &l.needs)
            .collect();
        let scope = format!(
            "{} ({}): the {name} profile caps {} alone",
            eff.state, eff.source, t.class
        );
        cap_holds(&mut out, &mut held, sub, &mine, &t.needs, &scope);
    }
    if eff.state == PresenceState::Present
        && t.needs.gpu.count > 0
        && !held.contains("gpu")
        && let Some(hold) = &profile.gpu_hold
        && let Some(reading) = eff.gpu_reading
        && reading > hold.above
    {
        let unit = hold.metric.unit();
        out.push(
            HoldReason::new("presence.gpu", HoldKind::Presence)
                .with_resource("gpu")
                .with_current(reading)
                .with_limit("<=", hold.above)
                .with_unit(unit)
                .with_numbers(if hold.metric.is_host_sensor() {
                    HoldNumbers::Sensor
                } else {
                    HoldNumbers::Unstated
                })
                .with_reason(format!(
                    "the owner is present and a desktop GPU application uses {}{unit} ({})",
                    fmt_amount(reading),
                    hold.metric.label()
                )),
        );
    }
    out
}

/// The name of the profile in force at `now_ms` (the trigger's, else the
/// state's); `None` without `[presence]`. Reads two files and creates
/// nothing. The ledger records it on each admission, so the run history keys
/// a run by the profile it ran under (PT-EST).
pub(crate) fn profile_in_force(dir: &Path, cfg: &PresenceConfig, now_ms: u64) -> Option<String> {
    cfg.is_enabled()
        .then(|| effective(dir, cfg, now_ms).profile(cfg).0.to_string())
}

/// Presence as the queue views show it, at the current time.
pub(crate) fn view(dir: &Path, cfg: &BrokerConfig) -> Option<PresenceView> {
    view_at(dir, &cfg.presence, now_unix_ms())
}

/// Presence as the queue views show it at `now_ms`; `None` without
/// `[presence]`. Reads `presence.json` and `presence_override.json` only.
pub(crate) fn view_at(dir: &Path, cfg: &PresenceConfig, now_ms: u64) -> Option<PresenceView> {
    if !cfg.is_enabled() {
        return None;
    }
    let eff = effective(dir, cfg, now_ms);
    let profile = eff.profile(cfg).0.to_string();
    let view = PresenceView::new(eff.state, eff.since_unix_ms, eff.source)
        .with_profile(profile)
        .with_frozen(eff.frozen)
        .with_rule(eff.choice.rule.as_str(), eff.choice.why.clone());
    Some(match eff.override_until_unix_ms {
        Some(until) => view.with_override_until_unix_ms(until),
        None => view,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::broker::rules::FixedReadings;

    const NOW: u64 = 1_800_000_000_000;

    fn cfg(text: &str) -> PresenceConfig {
        PresenceConfig::from_toml(&format!("tick_secs = 10\n{text}")).unwrap()
    }

    fn readings(pairs: &[(&str, Reading)]) -> FixedReadings {
        FixedReadings::new(
            pairs
                .iter()
                .map(|(k, r)| (k.to_string(), r.clone()))
                .collect(),
        )
    }

    /// The Display session's readings and `remote` active remote sessions,
    /// one of them typed in just now.
    fn session(idle: f64, locked: f64, remote: f64) -> FixedReadings {
        let remote_idle = if remote > 0.0 {
            Reading::Value(0.0)
        } else {
            Reading::missing("no active remote session")
        };
        readings(&[
            ("session_idle_secs", Reading::Value(idle)),
            ("session_locked_secs", Reading::Value(locked)),
            ("remote_sessions", Reading::Value(remote)),
            ("remote_session_idle_secs", remote_idle),
        ])
    }

    fn prev(state: PresenceState) -> PresenceRecord {
        PresenceRecord {
            state,
            since_unix_ms: NOW - 60_000,
            tick_unix_ms: NOW - 10_000,
            ..PresenceRecord::default()
        }
    }

    fn state_after(prev: &PresenceRecord, r: &FixedReadings, c: &PresenceConfig) -> PresenceState {
        step(prev, r, c, NOW).record.state
    }

    use PresenceState::{Away, Present, Unknown};

    #[test]
    fn the_step_table() {
        let c = cfg("");
        // Idle thresholds: 59 s is activity, 899 s is the band, 900 s away.
        assert_eq!(
            state_after(&prev(Unknown), &session(59.0, 0.0, 0.0), &c),
            Present
        );
        assert_eq!(
            state_after(&prev(Present), &session(59.0, 0.0, 0.0), &c),
            Present
        );
        for keep in [Present, Away, Unknown] {
            assert_eq!(
                state_after(&prev(keep), &session(899.0, 0.0, 0.0), &c),
                keep
            );
            assert_eq!(state_after(&prev(keep), &session(60.0, 0.0, 0.0), &c), keep);
        }
        assert_eq!(
            state_after(&prev(Present), &session(900.0, 0.0, 0.0), &c),
            Away
        );
        // Locked: away once locked for lock_away_secs; a remote session or
        // present_if overrides it.
        assert_eq!(
            state_after(&prev(Present), &session(5.0, 60.0, 0.0), &c),
            Away
        );
        assert_eq!(
            state_after(&prev(Present), &session(5.0, 59.0, 0.0), &c),
            Present
        );
        assert_eq!(
            state_after(&prev(Present), &session(5.0, 60.0, 1.0), &c),
            Present
        );
        let sunshine = cfg("present_if = [{ metric = { command = { argv = [\"sun\"] } } }]");
        let locked_with_client = readings(&[
            ("session_idle_secs", Reading::Value(5.0)),
            ("session_locked_secs", Reading::Value(600.0)),
            ("remote_sessions", Reading::Value(0.0)),
            ("command:sun", Reading::Value(1.0)),
        ]);
        assert_eq!(
            state_after(&prev(Away), &locked_with_client, &sunshine),
            Present
        );
        let quiet = readings(&[
            ("session_idle_secs", Reading::Value(5.0)),
            ("session_locked_secs", Reading::Value(600.0)),
            ("remote_sessions", Reading::Value(0.0)),
            ("command:sun", Reading::Value(0.0)),
        ]);
        assert_eq!(state_after(&prev(Present), &quiet, &sunshine), Away);
        // remote_is_present = false ignores remote sessions.
        let local_only = cfg("remote_is_present = false");
        assert_eq!(
            state_after(&prev(Present), &session(5.0, 60.0, 1.0), &local_only),
            Away
        );
        // No graphical session: unknown by default, away when configured.
        let none = readings(&[
            (
                "session_idle_secs",
                Reading::missing("no graphical session"),
            ),
            (
                "session_locked_secs",
                Reading::missing("no graphical session"),
            ),
            ("remote_sessions", Reading::Value(0.0)),
        ]);
        assert_eq!(state_after(&prev(Present), &none, &c), Unknown);
        assert_eq!(
            state_after(&prev(Present), &none, &cfg("no_session = \"away\"")),
            Away
        );
        // ...but an SSH session is present either way.
        let ssh = readings(&[
            (
                "session_idle_secs",
                Reading::missing("no graphical session"),
            ),
            (
                "session_locked_secs",
                Reading::missing("no graphical session"),
            ),
            ("remote_sessions", Reading::Value(1.0)),
            ("remote_session_idle_secs", Reading::Value(3.0)),
        ]);
        assert_eq!(
            state_after(&prev(Away), &ssh, &cfg("no_session = \"away\"")),
            Present
        );
        // A reading error gives unknown.
        let broken = readings(&[
            ("session_idle_secs", Reading::error("loginctl: timed out")),
            ("session_locked_secs", Reading::Value(0.0)),
            ("remote_sessions", Reading::Value(0.0)),
        ]);
        let out = step(&prev(Present), &broken, &c, NOW);
        assert_eq!(out.record.state, Unknown);
        assert!(out.record.why.contains("timed out"), "{}", out.record.why);
        assert!(!out.want_freeze && !out.want_thaw);
    }

    /// Remote sessions count only with recent input (the host check of
    /// 2026-12-20: eight idle Tailscale SSH shells kept the desktop present).
    #[test]
    fn only_a_remote_session_with_recent_input_is_present() {
        let with_remote = |remote_idle: Reading| {
            readings(&[
                ("session_idle_secs", Reading::Value(5.0)),
                ("session_locked_secs", Reading::Value(600.0)),
                ("remote_sessions", Reading::Value(8.0)),
                ("remote_session_idle_secs", remote_idle),
            ])
        };
        let c = cfg("");
        assert_eq!(c.remote_idle_secs, c.away_idle_secs);
        // Locked at the desk: only a remote session could make it present.
        for (remote_idle, want) in [
            (Reading::Value(0.0), Present),
            (Reading::Value(899.0), Present),
            (Reading::Value(900.0), Away),
            (Reading::Value(6.0 * 3600.0), Away),
            (Reading::missing("no activity shown"), Away),
            (Reading::error("loginctl: timed out"), Away),
        ] {
            let out = step(&prev(Present), &with_remote(remote_idle.clone()), &c, NOW);
            assert_eq!(
                out.record.state, want,
                "{remote_idle:?}: {}",
                out.record.why
            );
        }
        let short = cfg("remote_idle_secs = 120");
        assert_eq!(
            state_after(&prev(Present), &with_remote(Reading::Value(119.0)), &short),
            Present
        );
        assert_eq!(
            state_after(&prev(Present), &with_remote(Reading::Value(120.0)), &short),
            Away
        );
        let out = step(&prev(Away), &with_remote(Reading::Value(4.0)), &c, NOW);
        assert_eq!(out.record.state, Present);
        assert!(
            out.record.why.contains("input 4s ago"),
            "{}",
            out.record.why
        );
        // remote_is_present = false reads neither remote metric.
        let local_only = cfg("remote_is_present = false");
        let out = step(
            &prev(Present),
            &with_remote(Reading::Value(0.0)),
            &local_only,
            NOW,
        );
        assert_eq!(out.record.state, Away);
        assert!(!out.record.readings.contains_key("remote_sessions"));
        assert!(!out.record.readings.contains_key("remote_session_idle_secs"));
    }

    #[test]
    fn a_blip_stays_away_until_confirm_ticks() {
        let c = cfg("");
        let away = prev(Away);
        let first = step(&away, &session(0.0, 0.0, 0.0), &c, NOW).record;
        assert_eq!(first.state, Away, "one tick of activity is a blip");
        assert_eq!(first.active_ticks, 1);
        // The blip ends: the count resets.
        // The bump leaves idle short, but no new input: still away.
        let short = step(&first, &session(10.0, 0.0, 0.0), &c, NOW + 10_000).record;
        assert_eq!((short.state, short.active_ticks), (Away, 0));
        let after_blip = step(&first, &session(300.0, 0.0, 0.0), &c, NOW + 10_000).record;
        assert_eq!((after_blip.state, after_blip.active_ticks), (Away, 0));
        // Two ticks in a row return.
        let one = step(&after_blip, &session(1.0, 0.0, 0.0), &c, NOW + 20_000).record;
        let two = step(&one, &session(2.0, 0.0, 0.0), &c, NOW + 30_000).record;
        assert_eq!((one.state, two.state), (Away, Present));
        assert_eq!(two.since_unix_ms, NOW + 30_000);
        let three = step(&two, &session(3.0, 0.0, 0.0), &c, NOW + 40_000).record;
        assert_eq!(
            three.since_unix_ms, two.since_unix_ms,
            "since holds while the state does"
        );
    }

    #[test]
    fn pressure_counts_hot_and_calm_ticks() {
        let c = cfg(
            "[pressure]\nsignals = [{ psi = { cgroup = \"session.slice\", resource = \"cpu\" }, \
             above = 10 }]\nhot_ticks = 2\ncalm_ticks = 2\n[freeze]\ncontinue_idle_secs = 15\n",
        );
        let key = "psi:session.slice:cpu:some:avg10";
        let at = |psi: f64, idle: f64| {
            readings(&[
                ("session_idle_secs", Reading::Value(idle)),
                ("session_locked_secs", Reading::Value(0.0)),
                ("remote_sessions", Reading::Value(0.0)),
                (key, Reading::Value(psi)),
            ])
        };
        let p0 = prev(Present);
        let s1 = step(&p0, &at(40.0, 1.0), &c, NOW);
        assert!(!s1.want_freeze && s1.record.hot_ticks == 1);
        let s2 = step(&s1.record, &at(40.0, 1.0), &c, NOW + 10_000);
        assert!(s2.want_freeze, "hot for hot_ticks while present");
        // Hot while away freezes nothing and thaws.
        let away = step(&s2.record, &at(40.0, 1000.0), &c, NOW + 20_000);
        assert!(!away.want_freeze && away.want_thaw);
        // Calm while present: thaw after calm_ticks and continue_idle_secs.
        let c1 = step(&s2.record, &at(1.0, 1.0), &c, NOW + 20_000);
        let c2 = step(&c1.record, &at(1.0, 1.0), &c, NOW + 30_000);
        assert!(!c1.want_thaw && !c2.want_thaw, "calm for 10 s of 15");
        let c3 = step(&c2.record, &at(1.0, 1.0), &c, NOW + 40_000);
        assert!(c3.want_thaw);
        assert_eq!(c3.record.calm_since_unix_ms, Some(NOW + 20_000));
        // An unreadable signal is neither hot nor calm.
        let gone = readings(&[
            ("session_idle_secs", Reading::Value(1.0)),
            ("session_locked_secs", Reading::Value(0.0)),
            ("remote_sessions", Reading::Value(0.0)),
        ]);
        let u = step(&c3.record, &gone, &c, NOW + 50_000);
        assert_eq!((u.record.hot_ticks, u.record.calm_ticks), (0, 0));
        assert!(!u.want_thaw && !u.want_freeze);
    }

    /// The synthetic two-hour trace: one tick every 10 s, generated here.
    fn two_hour_trace() -> Vec<FixedReadings> {
        let mut out = Vec::new();
        let mut idle: f64 = 0.0;
        let mut locked: f64 = 0.0;
        // Six ticks a minute.
        let min = |m: u32| m * 6;
        for tick in 0..min(120) {
            let mut remote = 0.0;
            // Typing: the last input 0..=9 s before each tick.
            let jitter = f64::from((tick * 7919) % 10);
            if tick < min(30) {
                idle = jitter; // working
            } else if tick < min(35) {
                idle += 10.0; // reading: the band
            } else if tick < min(40) {
                idle = jitter; // working
            } else if tick < min(80) {
                // Lunch: Meta+L, then the lock and idle grow.
                if locked == 0.0 {
                    idle = 0.0;
                }
                locked += 10.0;
                idle += 10.0;
            } else if tick < min(85) {
                locked = 0.0; // back: unlocked, typing
                idle = jitter;
            } else if tick < min(95) {
                // A video: no input, idle grows to 500 s, then a pause key.
                idle = if idle >= 500.0 { 0.0 } else { idle + 10.0 };
            } else if tick < min(112) {
                idle += 10.0; // walked away, unlocked
            } else if tick == min(112) {
                idle = 0.0; // one blip: the cat on the keyboard
            } else if tick < min(115) {
                idle += 10.0;
            } else {
                remote = 1.0; // an SSH session while idle
                idle += 10.0;
            }
            out.push(session(idle, locked, remote));
        }
        out
    }

    fn replay(trace: &[FixedReadings], c: &PresenceConfig) -> String {
        let mut record = PresenceRecord::default();
        let mut seq = String::new();
        for (i, r) in trace.iter().enumerate() {
            record = step(&record, r, c, NOW + i as u64 * 10_000).record;
            seq.push(match record.state {
                Present => 'P',
                Away => 'A',
                _ => 'U',
            });
        }
        seq
    }

    #[test]
    fn the_two_hour_trace_replays_to_its_golden() {
        use sha2::{Digest, Sha256};
        let seq = replay(&two_hour_trace(), &cfg(""));
        // The shape, minute by minute (6 ticks a minute).
        let at = |minute: usize| seq.as_bytes()[minute * 6] as char;
        assert_eq!(at(0), 'P', "working");
        assert_eq!(at(33), 'P', "reading stays in the band");
        assert_eq!(at(41), 'A', "locked for lock_away_secs");
        assert_eq!(at(79), 'A', "lunch");
        assert_eq!(at(81), 'P', "back after confirm_ticks");
        assert_eq!(at(93), 'P', "the video stays in the band");
        assert_eq!(at(111), 'A', "idle past away_idle_secs");
        assert_eq!(at(113), 'A', "a blip does not return");
        assert_eq!(at(116), 'P', "an SSH session is present");
        assert!(!seq.contains('U'));
        let digest: String = Sha256::digest(seq.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(digest, GOLDEN_TRACE_SHA256, "state sequence: {seq}");
    }

    /// sha256 of the state sequence: present for ticks 0..245 (Meta+L at
    /// minute 40 turns away after lock_away_secs), away to 481 (back after
    /// confirm_ticks), present to 650 (idle reaches away_idle_secs), away to
    /// 690 through the blip at 672, then present on the SSH session.
    const GOLDEN_TRACE_SHA256: &str =
        "1c2263cb983664dea74beaa312f5a73c76dabc2c467ee854825a1884307caa36";

    // ── Files and the effective state ───────────────────────────────────

    struct Env {
        saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
        _guard: std::sync::MutexGuard<'static, ()>,
    }

    impl Env {
        /// Hold the test env lock with every seam variable unset.
        fn without_seams() -> Self {
            let guard = crate::TEST_ENV_LOCK
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let saved = SEAM_VARS
                .iter()
                .map(|k| (*k, std::env::var_os(k)))
                .collect();
            for k in SEAM_VARS {
                // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
                unsafe { std::env::remove_var(k) };
            }
            Self {
                saved,
                _guard: guard,
            }
        }

        fn set(&self, key: &str, value: &str) {
            // SAFETY: TEST_ENV_LOCK is held.
            unsafe { std::env::set_var(key, value) };
        }
    }

    impl Drop for Env {
        fn drop(&mut self) {
            for (k, v) in self.saved.drain(..) {
                // SAFETY: TEST_ENV_LOCK is still held.
                unsafe {
                    match v {
                        Some(v) => std::env::set_var(k, v),
                        None => std::env::remove_var(k),
                    }
                }
            }
        }
    }

    fn record(state: PresenceState, tick: u64) -> PresenceRecord {
        PresenceRecord {
            state,
            since_unix_ms: tick - 1000,
            tick_unix_ms: tick,
            ..PresenceRecord::default()
        }
    }

    #[test]
    fn the_effective_state_is_an_override_then_a_fresh_record_then_unknown() {
        let env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        let c = cfg("");
        assert_eq!(effective(dir.path(), &c, NOW).state, Unknown);
        assert!(
            std::fs::read_dir(dir.path()).unwrap().next().is_none(),
            "reading creates nothing"
        );
        store_record(dir.path(), &record(Away, NOW - 29_000)).unwrap();
        assert_eq!(effective(dir.path(), &c, NOW).state, Away);
        store_record(dir.path(), &record(Away, NOW - 31_000)).unwrap();
        let stale = effective(dir.path(), &c, NOW);
        assert_eq!(stale.state, Unknown, "older than three ticks");
        assert!(stale.why.contains("stale"), "{}", stale.why);
        store_record(dir.path(), &record(Away, NOW)).unwrap();
        let ov = PresenceOverride::new(Present, NOW - 1000, 60_000, "me@host", None);
        store_override(dir.path(), &ov).unwrap();
        let eff = effective(dir.path(), &c, NOW);
        assert_eq!((eff.state, eff.source.as_str()), (Present, "override"));
        assert_eq!(eff.override_until_unix_ms, Some(NOW + 59_000));
        // Expired, unreadable and too-long overrides are ignored.
        assert_eq!(effective(dir.path(), &c, NOW + 60_000).state, Unknown);
        for body in [
            "{not json".to_string(),
            serde_json::to_string(&PresenceOverride::new(
                Present,
                NOW,
                MAX_OVERRIDE_MS + 1,
                "x",
                None,
            ))
            .unwrap(),
            r#"{"schema":"blut.presence-override/v1","state":"present"}"#.to_string(),
        ] {
            std::fs::write(dir.path().join(OVERRIDE_FILE), body).unwrap();
            assert_eq!(effective(dir.path(), &c, NOW).state, Away);
        }
        assert!(clear_override(dir.path()).unwrap());
        assert!(!clear_override(dir.path()).unwrap());
        drop(env);
    }

    #[test]
    fn an_override_names_its_profile_and_release_and_ends_the_triggers_say() {
        use crate::config::broker::presence::ReleaseSource;
        let env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        let c = cfg("release = \"next-checkpoint\"\n\
             [profiles.present]\nclasses = [\"batch\"]\ngpu = false\n\
             [profiles.game]\nclasses = [\"batch\"]\ngpu = false\nrelease = \"now\"\n\
             [[triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\nrelease = \"graceful\"\n");
        // A trigger in force: its release wins over its profile's.
        let mut rec = record(Present, NOW);
        rec.trigger = Some(TriggerHit {
            trigger: "gamemode".into(),
            profile: "game".into(),
            since_unix_ms: NOW,
            seen_unix_ms: NOW,
            why: "a game".into(),
        });
        store_record(dir.path(), &rec).unwrap();
        let eff = effective(dir.path(), &c, NOW);
        assert_eq!(eff.profile(&c).0, "game");
        assert_eq!(
            eff.release(&c),
            (ReleaseMode::Graceful, ReleaseSource::Trigger)
        );
        let picked = |ov: Option<&PresenceOverride>| {
            let (state, choice) = in_force(dir.path(), &c, &rec, ov, NOW);
            (state, choice.profile)
        };
        assert_eq!(picked(None), (Present, Some("game".to_string())));
        // An override without a profile ends the trigger's say: the state's
        // profile, and `[presence] release`.
        let ov = PresenceOverride::new(Present, NOW, 60_000, "me@host", None);
        store_override(dir.path(), &ov).unwrap();
        let eff = effective(dir.path(), &c, NOW);
        assert_eq!(eff.profile(&c).0, "present");
        assert_eq!(
            eff.release(&c),
            (ReleaseMode::NextCheckpoint, ReleaseSource::Default)
        );
        assert_eq!(picked(Some(&ov)), (Present, None));
        // `--profile game`: the profile's release.
        let ov = ov.with_profile(Some("game".into()));
        store_override(dir.path(), &ov).unwrap();
        let eff = effective(dir.path(), &c, NOW);
        assert_eq!(eff.profile(&c).0, "game");
        assert_eq!(eff.release(&c), (ReleaseMode::Now, ReleaseSource::Profile));
        assert_eq!(picked(Some(&ov)), (Present, Some("game".to_string())));
        // `--release graceful`: the request wins.
        let ov = ov.with_release(Some(ReleaseMode::Graceful));
        store_override(dir.path(), &ov).unwrap();
        let eff = effective(dir.path(), &c, NOW);
        assert_eq!(
            eff.release(&c),
            (ReleaseMode::Graceful, ReleaseSource::Request)
        );
        // The file keeps both, and an old file without them still reads.
        let text = std::fs::read_to_string(dir.path().join(OVERRIDE_FILE)).unwrap();
        assert!(
            text.contains("\"profile\": \"game\"") && text.contains("\"release\": \"graceful\""),
            "{text}"
        );
        let old = PresenceOverride::new(Away, NOW, 60_000, "me@host", None);
        assert!(!serde_json::to_string(&old).unwrap().contains("profile"));
        drop(env);
    }

    #[test]
    fn a_seam_record_reads_as_unknown_without_the_same_seams() {
        let env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        let c = cfg("");
        let seams: BTreeMap<String, String> =
            [("BLUT_LOGINCTL".to_string(), "/fake/loginctl".to_string())].into();
        store_record(dir.path(), &record(Away, NOW).with_seams(seams)).unwrap();
        let eff = effective(dir.path(), &c, NOW);
        assert_eq!((eff.state, eff.source.as_str()), (Unknown, "seam"));
        assert_eq!(previous(dir.path(), &c, NOW).state, Unknown);
        env.set("BLUT_LOGINCTL", "/other/loginctl");
        assert_eq!(effective(dir.path(), &c, NOW).state, Unknown);
        env.set("BLUT_LOGINCTL", "/fake/loginctl");
        assert_eq!(effective(dir.path(), &c, NOW).state, Away);
        env.set("BLUT_PROC_PRESSURE", "/fake/pressure");
        assert_eq!(
            effective(dir.path(), &c, NOW).state,
            Unknown,
            "the same seams"
        );
        drop(env);
        let live = record(Present, NOW).with_seams(BTreeMap::new());
        assert_eq!(live.source, "live");
    }

    #[test]
    fn view_is_none_without_presence_and_names_the_profile() {
        let _env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        assert!(view_at(dir.path(), &PresenceConfig::default(), NOW).is_none());
        let c = cfg("");
        let unknown = view_at(dir.path(), &c, NOW).unwrap();
        assert_eq!(
            (unknown.state, unknown.profile.as_str()),
            (Unknown, "present")
        );
        let mut away = record(Away, NOW);
        away.frozen = 2;
        store_record(dir.path(), &away).unwrap();
        let v = view_at(dir.path(), &c, NOW).unwrap();
        assert_eq!((v.state, v.profile.as_str(), v.frozen), (Away, "away", 2));
        assert_eq!(v.source, "live");
        assert!(v.override_until_unix_ms.is_none());
    }

    // ── The envelope ────────────────────────────────────────────────────

    fn broker(text: &str) -> BrokerConfig {
        toml::from_str(text).unwrap()
    }

    fn lease(class: QueueClass, needs: &str) -> LeaseView {
        LeaseView {
            class: Some(class),
            ..LeaseView::of_needs(needs.parse().unwrap())
        }
    }

    fn ticket(class: QueueClass, needs: &str) -> Waiting {
        Waiting::new("t", class, needs.parse().unwrap(), 0)
    }

    fn rules(holds: &[HoldReason]) -> Vec<String> {
        holds.iter().map(|h| h.rule.clone()).collect()
    }

    const CAPS: &str = "[presence]\ntick_secs = 10\n\
        [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"10-40%\"\nram = \"8G\"\ngpu = 2\n\
        gpu_hold = { metric = \"gpu_used_mib\", above = 2048 }\n\
        [presence.profiles.present.batch]\ngpu = 1\n";

    #[test]
    fn the_envelope_caps_the_named_classes_of_the_profile_in_force() {
        let _env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        let cfg = broker(CAPS);
        let leases = [
            lease(QueueClass::Ci, "cpu=3,gpu=1"),
            lease(QueueClass::Interactive, "gpu=8"),
        ];
        // Unknown uses the present profile: 1 + 2 > 2.
        let held = envelope_holds(
            dir.path(),
            &cfg,
            &ticket(QueueClass::Ci, "gpu=2"),
            &leases,
            None,
            NOW,
        );
        assert_eq!(rules(&held), ["presence.gpu"]);
        assert_eq!(held[0].kind, HoldKind::Presence);
        assert_eq!((held[0].current, held[0].limit), (Some(1.0), Some(2.0)));
        // AL-W1: the cap is the host's own, the lease sum is not.
        assert_eq!(held[0].numbers, HoldNumbers::Cap);
        // The batch sub-cap: 0 + 2 > 1, though 1 + 1 fits the group cap...
        let held = envelope_holds(
            dir.path(),
            &cfg,
            &ticket(QueueClass::Batch, "gpu=2"),
            &[],
            None,
            NOW,
        );
        assert_eq!(rules(&held), ["presence.gpu"]);
        assert!(held[0].reason.as_deref().unwrap().contains("batch alone"));
        // CPU is a participation cap on the slice, never a hold (PT-CAP):
        // far above the profile's 40%, nothing waits.
        assert!(
            envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Ci, "cpu=64"),
                &leases,
                None,
                NOW
            )
            .is_empty()
        );
        // RAM fits the profile's 8G (P14): a node that would not waits.
        let held = envelope_holds(
            dir.path(),
            &cfg,
            &ticket(QueueClass::Ci, "ram=64G"),
            &leases,
            None,
            NOW,
        );
        assert_eq!(rules(&held), ["presence.ram"]);
        assert_eq!(held[0].kind, HoldKind::Presence);
        assert_eq!(held[0].limit, Some(8.0));
        // Interactive is never capped; a nested ticket is never held.
        assert!(
            envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Interactive, "gpu=64"),
                &leases,
                None,
                NOW
            )
            .is_empty()
        );
        let nested = ticket(QueueClass::Ci, "gpu=64").with_nested(true);
        assert!(envelope_holds(dir.path(), &cfg, &nested, &leases, None, NOW).is_empty());
        // Away: the away profile caps nothing here.
        store_record(dir.path(), &record(Away, NOW)).unwrap();
        assert!(
            envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Ci, "gpu=64"),
                &leases,
                None,
                NOW
            )
            .is_empty()
        );
        // Without [presence] nothing is held.
        assert!(
            envelope_holds(
                dir.path(),
                &BrokerConfig::default(),
                &ticket(QueueClass::Ci, "gpu=64"),
                &leases,
                None,
                NOW
            )
            .is_empty()
        );
    }

    /// Owner decision of 2027-01-01 (docs/PARTICIPATION.md P16): an
    /// override > a time window > the mode > presence detection.
    #[test]
    fn choose_follows_override_then_window_then_mode_then_detection() {
        use crate::config::broker::presence::{
            BACKGROUND_PROFILE as BACKGROUND, ParticipationMode as M, Responsive as R,
        };
        let c = broker(
            "[presence]\ntick_secs = 10\n\
             [[presence.windows]]\nname = \"work\"\nhours = \"09:00-17:00\"\n\
             [[presence.windows]]\nname = \"calls\"\nhours = \"18:00-19:00\"\n\
             responsive = \"paused\"\n\
             [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"40%\"\n\
             [presence.profiles.game]\nclasses = [\"ci\", \"batch\"]\ngpu = false\n\
             [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n",
        )
        .presence;
        let hit = TriggerHit {
            trigger: "gamemode".into(),
            profile: "game".into(),
            since_unix_ms: NOW,
            seen_unix_ms: NOW,
            why: "a game".into(),
        };
        let mode = |mode: M, responsive: R| ModeInForce {
            mode,
            responsive,
            source: "broker.toml",
            setting: None,
        };
        let auto = mode(M::Auto, R::Limited);
        let pick = |c: &PresenceConfig,
                    state: PresenceState,
                    ov: Option<&PresenceOverride>,
                    trigger: Option<&TriggerHit>,
                    m: &ModeInForce,
                    at: Option<(usize, u32)>| {
            let ch = choose(c, state, "why", ov, trigger, m, window_covering(c, at));
            (ch.profile.clone(), ch.rule, ch.paused)
        };
        use PresenceState::{Away, Present};
        let evening = Some((2, 20 * 60));
        // Mode auto: presence detection, as before modes.
        assert_eq!(
            pick(&c, Present, None, None, &auto, evening),
            (None, Rule::Detection, false)
        );
        assert_eq!(
            pick(&c, Away, None, None, &auto, evening),
            (None, Rule::Detection, false)
        );
        assert_eq!(
            pick(&c, Present, None, Some(&hit), &auto, evening),
            (Some("game".into()), Rule::Trigger, false)
        );
        // Responsive: the desktop first, whatever the readings.
        let limited = mode(M::Responsive, R::Limited);
        let paused = mode(M::Responsive, R::Paused);
        for state in [Present, Away] {
            assert_eq!(
                pick(&c, state, None, Some(&hit), &limited, evening),
                (Some("present".into()), Rule::Mode, false)
            );
            assert_eq!(
                pick(&c, state, None, None, &paused, evening),
                (Some("present".into()), Rule::Mode, true)
            );
        }
        // Background: finish jobs while present; away still runs away.
        let background = mode(M::Background, R::Limited);
        assert_eq!(
            pick(&c, Present, None, Some(&hit), &background, evening),
            (Some(BACKGROUND.into()), Rule::Mode, false)
        );
        assert_eq!(
            pick(&c, Away, None, None, &background, evening),
            (None, Rule::Detection, false)
        );
        // A window beats the mode, and its own responsive beats the mode's.
        let work = Some((2, 10 * 60));
        let calls = Some((6, 18 * 60 + 30));
        assert_eq!(
            pick(&c, Away, None, Some(&hit), &background, work),
            (Some("present".into()), Rule::Window, false)
        );
        assert_eq!(
            pick(&c, Present, None, None, &paused, work),
            (Some("present".into()), Rule::Window, true),
            "the mode's paused when the window names none"
        );
        assert_eq!(
            pick(&c, Away, None, None, &auto, calls),
            (Some("present".into()), Rule::Window, true)
        );
        let ch = choose(
            &c,
            Away,
            "idle",
            None,
            None,
            &auto,
            window_covering(&c, work),
        );
        assert_eq!(ch.window.as_deref(), Some("work"));
        assert!(
            ch.why.contains("window work (every day 09:00-17:00)"),
            "{}",
            ch.why
        );
        // Local time unknown: no window is in force.
        assert_eq!(
            pick(&c, Away, None, None, &auto, None),
            (None, Rule::Detection, false)
        );
        // An override beats everything: its --profile, else its state's.
        let ov = PresenceOverride::new(Away, NOW, 60_000, "me@host", None);
        assert_eq!(
            pick(&c, Away, Some(&ov), Some(&hit), &paused, calls),
            (None, Rule::Override, false)
        );
        let ov = ov.with_profile(Some("game".into()));
        assert_eq!(
            pick(&c, Away, Some(&ov), None, &auto, work),
            (Some("game".into()), Rule::Override, false)
        );
        // idle_takes_over = false: idleness keeps the present profile, in
        // auto and in background; only an override gives BLUT away.
        let kept = broker(
            "[presence]\nidle_takes_over = false\n\
             [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"40%\"\n",
        )
        .presence;
        let ch = choose(&kept, Away, "idle 900s", None, None, &auto, None);
        assert_eq!(
            (ch.profile.as_deref(), ch.rule),
            (Some("present"), Rule::Detection)
        );
        assert!(ch.why.contains("idle_takes_over = false"), "{}", ch.why);
        assert_eq!(
            pick(&kept, Away, None, None, &background, None),
            (Some(BACKGROUND.into()), Rule::Mode, false)
        );
        let ov = PresenceOverride::new(Away, NOW, 60_000, "me@host", None);
        assert_eq!(
            pick(&kept, Away, Some(&ov), None, &auto, None),
            (None, Rule::Override, false)
        );
        assert_eq!(kept.profile_for(Away, None).0, "away");
    }

    /// `blut host presence mode` writes `presence_mode.json`: it is the
    /// mode in force until it ends or is reset, then `[presence] mode`.
    #[test]
    fn a_live_mode_wins_over_broker_toml_until_it_ends_or_is_reset() {
        use crate::config::broker::presence::{ParticipationMode as M, Responsive as R};
        let dir = tempfile::tempdir().unwrap();
        let c = broker("[presence]\nmode = \"background\"\nresponsive = \"paused\"\n").presence;
        let m = mode_in_force(dir.path(), &c, NOW);
        assert_eq!(
            (m.mode, m.responsive, m.source),
            (M::Background, R::Paused, "broker.toml")
        );
        let setting = ModeSetting {
            schema: MODE_SCHEMA.to_string(),
            mode: M::Responsive,
            responsive: Some(R::Limited),
            set_unix_ms: NOW,
            until_unix_ms: Some(NOW + 60_000),
            by: "me@host".into(),
            reason: Some("a call".into()),
        };
        store_mode(dir.path(), &setting).unwrap();
        let m = mode_in_force(dir.path(), &c, NOW);
        assert_eq!(
            (m.mode, m.responsive, m.source),
            (M::Responsive, R::Limited, "set")
        );
        let ch = choose(&c, PresenceState::Present, "", None, None, &m, None);
        assert!(
            ch.why.starts_with("mode responsive (set by me@host)"),
            "{}",
            ch.why
        );
        assert_eq!(ch.mode_source, "set");
        // Without its own flavour, [presence] responsive.
        store_mode(
            dir.path(),
            &ModeSetting {
                responsive: None,
                ..setting.clone()
            },
        )
        .unwrap();
        assert_eq!(mode_in_force(dir.path(), &c, NOW).responsive, R::Paused);
        // Ended, or another schema: broker.toml again.
        assert_eq!(
            mode_in_force(dir.path(), &c, NOW + 60_000).source,
            "broker.toml"
        );
        store_mode(
            dir.path(),
            &ModeSetting {
                schema: "x/v0".into(),
                ..setting.clone()
            },
        )
        .unwrap();
        assert_eq!(mode_in_force(dir.path(), &c, NOW).source, "broker.toml");
        std::fs::write(dir.path().join(MODE_FILE), "not json").unwrap();
        assert_eq!(mode_in_force(dir.path(), &c, NOW).source, "broker.toml");
        // Without --for it lasts; reset removes it.
        store_mode(
            dir.path(),
            &ModeSetting {
                until_unix_ms: None,
                ..setting
            },
        )
        .unwrap();
        assert_eq!(mode_in_force(dir.path(), &c, u64::MAX / 2).source, "set");
        assert!(clear_mode(dir.path()).unwrap());
        assert!(!clear_mode(dir.path()).unwrap());
        assert_eq!(mode_in_force(dir.path(), &c, NOW).source, "broker.toml");
    }

    /// Responsive and paused: nothing new of the capped classes starts,
    /// whatever the state; interactive work and uncapped classes do. The
    /// effective state and the queue view name the rule.
    #[test]
    fn responsive_and_paused_holds_new_starts_of_the_capped_classes() {
        let _env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        let cfg = broker(
            "[presence]\ntick_secs = 10\nmode = \"responsive\"\nresponsive = \"paused\"\n\
             [presence.profiles.present]\nclasses = [\"batch\"]\ncpu = \"40%\"\n",
        );
        store_record(dir.path(), &record(PresenceState::Away, NOW)).unwrap();
        let eff = effective(dir.path(), &cfg.presence, NOW);
        assert_eq!(eff.state, PresenceState::Away);
        assert_eq!(eff.profile(&cfg.presence).0, "present");
        assert_eq!((eff.choice.rule, eff.choice.paused), (Rule::Mode, true));
        let held = envelope_holds(
            dir.path(),
            &cfg,
            &ticket(QueueClass::Batch, "cpu=1"),
            &[],
            None,
            NOW,
        );
        assert_eq!(rules(&held), ["presence.paused"]);
        assert_eq!(held[0].kind, HoldKind::Presence);
        let why = held[0].reason.as_deref().unwrap();
        assert!(why.contains("the present profile caps batch"), "{why}");
        assert!(
            why.contains("paused by the mode rule: nothing new starts"),
            "{why}"
        );
        for class in [QueueClass::Ci, QueueClass::Interactive] {
            assert!(
                envelope_holds(dir.path(), &cfg, &ticket(class, "cpu=1"), &[], None, NOW)
                    .is_empty(),
                "{class}"
            );
        }
        let view = view_at(dir.path(), &cfg.presence, NOW).unwrap();
        assert_eq!(view.profile, "present");
        assert_eq!(view.rule.as_deref(), Some("mode"));
        // Set live with a reason: the hold can go to a mesh peer, so it
        // carries neither the reason nor who set it; the local view does.
        store_mode(
            dir.path(),
            &ModeSetting {
                schema: MODE_SCHEMA.to_string(),
                mode: crate::config::broker::presence::ParticipationMode::Responsive,
                responsive: Some(crate::config::broker::presence::Responsive::Paused),
                set_unix_ms: NOW,
                until_unix_ms: None,
                by: "me@host".into(),
                reason: Some("a private call".into()),
            },
        )
        .unwrap();
        let held = envelope_holds(
            dir.path(),
            &cfg,
            &ticket(QueueClass::Batch, "cpu=1"),
            &[],
            None,
            NOW,
        );
        assert_eq!(rules(&held), ["presence.paused"]);
        let why = held[0].reason.as_deref().unwrap();
        assert!(
            !why.contains("me@host") && !why.contains("private"),
            "{why}"
        );
        let local = view_at(dir.path(), &cfg.presence, NOW).unwrap().rule_why;
        assert!(
            local.as_deref().is_some_and(|w| w.contains("me@host")),
            "{local:?}"
        );
        // Limited: the responsive profile's caps, and starts within them.
        store_mode(
            dir.path(),
            &ModeSetting {
                schema: MODE_SCHEMA.to_string(),
                mode: crate::config::broker::presence::ParticipationMode::Responsive,
                responsive: Some(crate::config::broker::presence::Responsive::Limited),
                set_unix_ms: NOW,
                until_unix_ms: None,
                by: String::new(),
                reason: None,
            },
        )
        .unwrap();
        assert!(
            envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Batch, "cpu=1"),
                &[],
                None,
                NOW
            )
            .is_empty()
        );
        assert_eq!(
            view_at(dir.path(), &cfg.presence, NOW)
                .unwrap()
                .rule_why
                .as_deref(),
            Some("mode responsive (set): the desktop first (present profile, limited)")
        );
    }

    /// P15 (owner decision of 2027-01-01): while present, the capped
    /// classes use what is free less the profile's `ram_reserve`, read from
    /// this admission's reading. A desktop that grows shrinks the budget, so
    /// a node that fitted waits; one that shrinks gives it back. Away, and a
    /// missing reading, hold nothing; a fixed `ram` is still its own cap.
    #[test]
    fn present_jobs_use_free_memory_less_the_desktop_reserve() {
        use crate::broker::mem_admit::LiveMemory;
        let _env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        const G: u64 = 1 << 30;
        let cfg = broker(
            "[presence]\ntick_secs = 10\n\
             [presence.profiles.present]\nclasses = [\"ci\", \"batch\"]\ncpu = \"40%\"\n\
             ram_reserve = \"8G\"\n",
        );
        let leases = [
            // Billed 8G, using 10G now: counts 10G.
            lease(QueueClass::Ci, "ram=8G").with_ram_actual(Some(10 * G)),
            // Interactive work is BLUT's too, and uses memory.
            lease(QueueClass::Interactive, "ram=2G"),
        ];
        let ram = |held: &[HoldReason]| -> Vec<HoldReason> {
            held.iter()
                .filter(|h| h.rule == "presence.ram")
                .cloned()
                .collect()
        };
        let hold = |outside: u64, need: &str| {
            let memory = LiveMemory {
                total: 64 * G,
                outside: outside * G,
            };
            ram(&envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Ci, need),
                &leases,
                Some(&memory),
                NOW,
            ))
        };
        // Desktop at 20G: 10 + 2 + 20 + 12 = 44 fits 64 - 8 = 56. A 12G
        // node (what a 6G cap never let start) runs while present.
        assert!(hold(20, "ram=12G").is_empty());
        // The desktop grows to 40G: 10 + 2 + 40 + 12 = 64 > 56, it waits.
        let held = hold(40, "ram=12G");
        assert_eq!(held.len(), 1, "{held:?}");
        assert_eq!(held[0].kind, HoldKind::Presence);
        assert_eq!((held[0].current, held[0].limit), (Some(52.0), Some(56.0)));
        let why = held[0].reason.as_deref().unwrap();
        assert!(why.contains("needs 12G"), "{why}");
        assert!(why.contains("8G ram_reserve"), "{why}");
        assert!(why.contains("40G of it is in use outside BLUT"), "{why}");
        // A smaller node still fits beside it: 52 + 4 = 56.
        assert!(hold(40, "ram=4G").is_empty());
        // The desktop shrinks again: the 12G node fits once more.
        assert!(hold(30, "ram=12G").is_empty());
        // The box's own reserve is the floor of ram_reserve.
        let small = broker(
            "[queue.admission]\nreserve = \"10G\"\n\n[presence]\ntick_secs = 10\n\
             [presence.profiles.present]\nclasses = [\"ci\"]\nram_reserve = \"1G\"\n",
        );
        let memory = LiveMemory {
            total: 64 * G,
            outside: 40 * G,
        };
        let held = ram(&envelope_holds(
            dir.path(),
            &small,
            &ticket(QueueClass::Ci, "ram=16G"),
            &[],
            Some(&memory),
            NOW,
        ));
        assert_eq!(held[0].limit, Some(54.0), "64 - the 10G box reserve");
        // No reading: nothing bounds it here (the box's rule still does).
        assert!(
            ram(&envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Ci, "ram=60G"),
                &leases,
                None,
                NOW
            ))
            .is_empty()
        );
        // Interactive work is never held.
        assert!(
            ram(&envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Interactive, "ram=60G"),
                &leases,
                Some(&memory),
                NOW
            ))
            .is_empty()
        );
        // A fixed ram is its own cap, and no free budget besides.
        let fixed = broker(
            "[presence]\ntick_secs = 10\n\
             [presence.profiles.present]\nclasses = [\"ci\"]\nram = \"6G\"\n",
        );
        let huge_desktop = LiveMemory {
            total: 64 * G,
            outside: 60 * G,
        };
        let fits_cap = ram(&envelope_holds(
            dir.path(),
            &fixed,
            &ticket(QueueClass::Ci, "ram=5G"),
            &[],
            Some(&huge_desktop),
            NOW,
        ));
        assert!(fits_cap.is_empty(), "{fits_cap:?}");
        let over_cap = ram(&envelope_holds(
            dir.path(),
            &fixed,
            &ticket(QueueClass::Ci, "ram=8G"),
            &[],
            Some(&memory),
            NOW,
        ));
        assert_eq!(over_cap[0].limit, Some(6.0));
        // Away: only the host bounds it.
        store_record(dir.path(), &record(Away, NOW)).unwrap();
        assert!(hold(60, "ram=12G").is_empty());
    }

    #[test]
    fn present_jobs_fit_the_profiles_ram_and_away_jobs_do_not() {
        let _env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        let cfg = broker(CAPS);
        const G: u64 = 1 << 30;
        let leases = [
            // Billed 4G, using 5G now: counts 5G.
            lease(QueueClass::Batch, "ram=4G").with_ram_actual(Some(5 * G)),
            // Not a capped class, and not BLUT's: neither counts.
            lease(QueueClass::Interactive, "ram=40G"),
            LeaseView::outside_ram(40 * G),
        ];
        let ram = |held: &[HoldReason]| -> Vec<String> {
            rules(held)
                .into_iter()
                .filter(|r| r == "presence.ram")
                .collect()
        };
        // Present (unknown uses it): 5 + 3 fits 8, 5 + 4 does not.
        let fits = envelope_holds(
            dir.path(),
            &cfg,
            &ticket(QueueClass::Ci, "ram=3G"),
            &leases,
            None,
            NOW,
        );
        assert!(ram(&fits).is_empty(), "{fits:?}");
        let held = envelope_holds(
            dir.path(),
            &cfg,
            &ticket(QueueClass::Ci, "ram=4G"),
            &leases,
            None,
            NOW,
        );
        assert_eq!(ram(&held), ["presence.ram"]);
        assert_eq!((held[0].current, held[0].limit), (Some(5.0), Some(8.0)));
        assert!(held[0].reason.as_deref().unwrap().contains("needs 4G"));
        // Interactive work is never held for it.
        assert!(
            envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Interactive, "ram=64G"),
                &leases,
                None,
                NOW
            )
            .is_empty()
        );
        // Away: the away profile sets no ram, so only the host bounds it.
        store_record(dir.path(), &record(Away, NOW)).unwrap();
        assert!(
            envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Ci, "ram=40G"),
                &leases,
                None,
                NOW
            )
            .is_empty()
        );
    }

    #[test]
    fn gpu_hold_applies_only_while_present() {
        let _env = Env::without_seams();
        let dir = tempfile::tempdir().unwrap();
        let cfg = broker(CAPS);
        let gpu = ticket(QueueClass::Batch, "gpu=1");
        let mut busy = record(Present, NOW);
        busy.gpu_reading = Some(4096.0);
        store_record(dir.path(), &busy).unwrap();
        let held = envelope_holds(dir.path(), &cfg, &gpu, &[], None, NOW);
        assert_eq!(rules(&held), ["presence.gpu"]);
        assert!(
            held[0].reason.as_deref().unwrap().contains("4096MiB"),
            "{held:?}"
        );
        // AL-W1: a GPU's memory in use is a probe of the host.
        assert_eq!(held[0].numbers, HoldNumbers::Sensor);
        // CPU work is not held by it.
        assert!(
            envelope_holds(
                dir.path(),
                &cfg,
                &ticket(QueueClass::Batch, "cpu=1"),
                &[],
                None,
                NOW
            )
            .is_empty()
        );
        // A quiet GPU, unknown, or away: not held.
        busy.gpu_reading = Some(100.0);
        store_record(dir.path(), &busy).unwrap();
        assert!(envelope_holds(dir.path(), &cfg, &gpu, &[], None, NOW).is_empty());
        let mut unknown = record(Unknown, NOW);
        unknown.gpu_reading = Some(4096.0);
        store_record(dir.path(), &unknown).unwrap();
        assert!(envelope_holds(dir.path(), &cfg, &gpu, &[], None, NOW).is_empty());
        let mut away = record(Away, NOW);
        away.gpu_reading = Some(4096.0);
        store_record(dir.path(), &away).unwrap();
        assert!(envelope_holds(dir.path(), &cfg, &gpu, &[], None, NOW).is_empty());
    }
}
