// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The presence tick (0.4 scheduling track, docs/HOST_SCHEDULING.md,
//! S2c-tick-freeze): HTCondor's `SUSPEND` and `CONTINUE`, limited to what
//! owner decision 1 of 2026-12-10 allows. Each tick reads the live readings,
//! runs [`super::presence::step`] and writes `presence.json`; then it thaws
//! what presence froze when the owner left, when session CPU pressure calmed
//! down or when a freeze ran past `max_freeze_secs`, and it freezes at most
//! one `--freezable` batch node while the owner is present and session CPU
//! pressure stays high. Nothing is ever stopped or re-filed, and a person's
//! pause is never thawed.
//!
//! There is no daemon. Ticks come from each launch process
//! ([`ticker_guard`], live readings only) and from a user timer (`blut queue
//! tick`, the only entry that honours the test seams). A tick is
//! single-flight: `presence.lock` is a try-lock, and a tick that finds the
//! last one less than half a tick ago does nothing.
//!
//! The freeze is bounded. The victim is chosen outside `ledger.lock`; the
//! tick then waits at most [`LEDGER_WAIT`] for `ledger.lock`, checks the
//! victim again, writes its pause record and freezes its units with one
//! bounded call each ([`FreezeMode::Once`], [`FREEZE_CALL`]), and lets the
//! lock go. No process of the victim can be inside `ledger.lock` when it
//! freezes, since the tick holds it. A thaw never takes `ledger.lock`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::queue::{QueueEntry, QueueEntryState};
use blut_types::sched::{
    EVENT_PRESENCE_FREEZE, EVENT_PRESENCE_NO_VICTIM, EVENT_PRESENCE_PREEMPT, EVENT_PRESENCE_STATE,
    EVENT_PRESENCE_THAW, PresenceState,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::presence::{self, PresenceRecord};
use super::presence_triggers::TriggerHit;
use super::rules::{LiveReadings, Readings};
use crate::config::broker::BrokerConfig;
use crate::config::broker::presence::{FreezeConfig, PresenceConfig};
use crate::pause::{self, FreezeMode, PauseOrigin, PauseRequest, PausedNode};

/// The single-flight lock of the tick, in the admission state directory.
pub(crate) const LOCK_FILE: &str = "presence.lock";
/// What the tick keeps between ticks besides `presence.json`: CPU samples
/// and back-offs.
pub(crate) const STATE_FILE: &str = "presence_tick.json";
/// `schema` of [`STATE_FILE`].
const STATE_SCHEMA: &str = "blut.presence-tick/v1";
/// `schema` of `blut queue tick --json`.
pub(crate) const REPORT_SCHEMA: &str = "blut.queue-tick/v1";
/// How long a freeze waits for `ledger.lock`.
pub(crate) const LEDGER_WAIT: Duration = Duration::from_secs(2);
/// The bound of each `systemctl` call of a freeze.
pub(crate) const FREEZE_CALL: Duration = Duration::from_secs(3);
/// The bound of one `systemctl show -p CPUUsageNSec` call.
const CPU_READ: Duration = Duration::from_secs(3);
/// After a freeze that failed and was rolled back, no freeze for this long
/// (or `cooldown_secs`, whichever is longer).
const FAILED_FREEZE_BACKOFF_MS: u64 = 60_000;
/// The `resource` of a presence pause for session CPU pressure.
const RESOURCE: &str = "cpu";
/// The `resource` of a presence pause that brings the slice under a lowered
/// `ram` cap (PT-CAP, docs/PARTICIPATION.md P5).
const RESOURCE_MEMORY: &str = "memory";
/// The `resource` of a presence pause for a trigger profile with
/// `freeze_batch = true` (PT-GAME, docs/PARTICIPATION.md P6).
const RESOURCE_TRIGGER: &str = "trigger";

fn presence_origin() -> PauseOrigin {
    PauseOrigin::presence(RESOURCE, "")
}

/// Whether a presence pause was for a lowered `ram` cap.
fn memory_freeze(node: &PausedNode) -> bool {
    matches!(&node.record.origin, PauseOrigin::Presence { resource, .. } if resource == RESOURCE_MEMORY)
}

/// Whether a presence pause was for a trigger profile's `freeze_batch`.
fn trigger_freeze(node: &PausedNode) -> bool {
    matches!(&node.record.origin, PauseOrigin::Presence { resource, .. } if resource == RESOURCE_TRIGGER)
}

/// Why the tick freezes: session CPU pressure, or a lowered `ram` cap the
/// slice is still above.
struct Cause {
    resource: &'static str,
    signal: String,
    reason: String,
}

fn is_presence(node: &PausedNode) -> bool {
    matches!(node.record.origin, PauseOrigin::Presence { .. })
}

// ── Victims ──────────────────────────────────────────────────────────────

/// A running node as the victim rules see it. Built from the node's ledger
/// lease, its `launch.json`, the nested and pause records, the legacy slot
/// markers and its systemd units.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Candidate {
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    pub(crate) class: QueueClass,
    /// The lease's needs.
    pub(crate) needs: ResourceNeeds,
    /// `--freezable` on the lease's metadata.
    pub(crate) freezable: bool,
    /// The launch (`launch.json`) asks for a pool or a GPU.
    pub(crate) launch_pool_or_gpu: bool,
    /// The lease runs nested under another node's lease.
    pub(crate) nested: bool,
    /// A launch runs nested under a node of this job (a nested driver).
    pub(crate) has_children: bool,
    /// A legacy `heavy` slot is held inside the node.
    pub(crate) legacy_slot: bool,
    /// The node's live systemd units, as `<name>.service`.
    pub(crate) units: Vec<String>,
    /// The node was recorded with systemd units at all (a node without any
    /// runs inside the BLUT process).
    pub(crate) has_unit_records: bool,
    /// The lease is another host's.
    pub(crate) remote: bool,
    /// The node has a pause record (any origin).
    pub(crate) paused: bool,
    /// How long the node has held its lease (ms), when known.
    pub(crate) run_ms: Option<u64>,
    /// A thaw after `max_freeze_secs` keeps it from being frozen again yet.
    pub(crate) refreeze_backoff: bool,
    /// Its units' CPU time since the previous sample (ns): the rank.
    pub(crate) cpu_delta_ns: u64,
}

impl Candidate {
    /// `job/node`, as reports and the tick state name a node.
    pub(crate) fn key(&self) -> String {
        node_key(&self.job_id, self.node_idx)
    }
}

fn node_key(job: &str, node: u32) -> String {
    format!("{job}/{node}")
}

/// Why a running node is not a victim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Skip {
    /// Its class is not in `[presence.freeze] classes`, or is ci or
    /// interactive.
    Class,
    /// Not launched with `--freezable`.
    NotFreezable,
    /// It needs a GPU.
    Gpu,
    /// It, or its launch, needs a pool slot (or its launch a GPU).
    Pool,
    /// It runs nested under another node.
    Nested,
    /// A launch runs nested under it.
    NestedDriver,
    /// It holds a legacy `heavy` slot.
    LegacySlot,
    /// It runs inside the BLUT process: nothing to freeze.
    InProcess,
    /// It runs on another host.
    Remote,
    /// Its units are not running, or its lease is gone.
    NotRunning,
    /// It is paused already.
    Paused,
    /// It has not run `min_run_secs` yet.
    TooYoung,
    /// It was thawed after `max_freeze_secs` a short while ago.
    Refreeze,
}

impl Skip {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Skip::Class => "class",
            Skip::NotFreezable => "not_freezable",
            Skip::Gpu => "gpu",
            Skip::Pool => "pool",
            Skip::Nested => "nested",
            Skip::NestedDriver => "nested_driver",
            Skip::LegacySlot => "legacy_slot",
            Skip::InProcess => "in_process",
            Skip::Remote => "remote",
            Skip::NotRunning => "not_running",
            Skip::Paused => "paused",
            Skip::TooYoung => "too_young",
            Skip::Refreeze => "refreeze_backoff",
        }
    }
}

/// Whether `c` may be frozen under `cfg`. Every rule of owner decision 1
/// is checked here, again, whatever the launch already refused.
pub(crate) fn eligible(c: &Candidate, cfg: &FreezeConfig) -> Result<(), Skip> {
    if matches!(c.class, QueueClass::Ci | QueueClass::Interactive)
        || !cfg.classes.contains(&c.class)
    {
        return Err(Skip::Class);
    }
    if !c.freezable {
        return Err(Skip::NotFreezable);
    }
    if c.needs.gpu.count > 0 || c.needs.gpu.min_vram_mib > 0 {
        return Err(Skip::Gpu);
    }
    if !c.needs.pools.is_empty() || c.launch_pool_or_gpu {
        return Err(Skip::Pool);
    }
    if c.nested {
        return Err(Skip::Nested);
    }
    if c.has_children {
        return Err(Skip::NestedDriver);
    }
    if c.legacy_slot {
        return Err(Skip::LegacySlot);
    }
    if c.remote {
        return Err(Skip::Remote);
    }
    if !c.has_unit_records {
        return Err(Skip::InProcess);
    }
    if c.units.is_empty() {
        return Err(Skip::NotRunning);
    }
    if c.paused {
        return Err(Skip::Paused);
    }
    if c.run_ms
        .is_none_or(|ms| ms < cfg.min_run_secs.saturating_mul(1000))
    {
        return Err(Skip::TooYoung);
    }
    if c.refreeze_backoff {
        return Err(Skip::Refreeze);
    }
    Ok(())
}

/// What [`pick`] chose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Pick {
    /// Freeze `candidates[i]`.
    Victim(usize),
    /// Freeze nothing, and why: `max_frozen`, `cooldown` or `none_eligible`.
    NoVictim(&'static str),
}

/// The one node to freeze this tick: the eligible node whose units used the
/// most CPU since the previous sample, while fewer than `max_frozen` nodes
/// are frozen for presence and the last freeze is `cooldown_secs` old.
pub(crate) fn pick(
    candidates: &[Candidate],
    cfg: &FreezeConfig,
    frozen: u32,
    last_freeze_ms: Option<u64>,
    now_ms: u64,
) -> Pick {
    if frozen >= cfg.max_frozen {
        return Pick::NoVictim("max_frozen");
    }
    if last_freeze_ms
        .is_some_and(|at| now_ms.saturating_sub(at) < cfg.cooldown_secs.saturating_mul(1000))
    {
        return Pick::NoVictim("cooldown");
    }
    candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| eligible(c, cfg).is_ok())
        // Largest CPU use first; ties by job and node, for a stable order.
        .max_by(|(_, a), (_, b)| {
            a.cpu_delta_ns
                .cmp(&b.cpu_delta_ns)
                .then_with(|| b.key().cmp(&a.key()))
        })
        .map_or(Pick::NoVictim("none_eligible"), |(i, _)| Pick::Victim(i))
}

// ── presence_tick.json ──────────────────────────────────────────────────

/// What the tick keeps from one tick to the next.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
struct TickState {
    schema: String,
    /// The last CPU sample of each unit: `(at unix ms, CPUUsageNSec)`.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    cpu: BTreeMap<String, (u64, u64)>,
    /// No freeze before this (unix ms): a freeze failed and was rolled back.
    #[serde(skip_serializing_if = "Option::is_none")]
    backoff_until_ms: Option<u64>,
    /// `job/node` thawed after `max_freeze_secs`: not frozen again before
    /// the time given (unix ms).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    refreeze_after: BTreeMap<String, u64>,
    /// `presence_no_victim` was written for the current hot spell.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    no_victim_reported: bool,
}

fn load_state(dir: &Path) -> TickState {
    std::fs::read(dir.join(STATE_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<TickState>(&bytes).ok())
        .filter(|s| s.schema == STATE_SCHEMA)
        .unwrap_or_default()
}

fn store_state(dir: &Path, state: &TickState) -> anyhow::Result<()> {
    let mut state = state.clone();
    state.schema = STATE_SCHEMA.to_string();
    let body = serde_json::to_vec_pretty(&state)?;
    let tmp = dir.join(format!(".{STATE_FILE}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, body)?;
    std::fs::rename(&tmp, dir.join(STATE_FILE)).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })?;
    Ok(())
}

// ── The tick ────────────────────────────────────────────────────────────

/// How one tick runs.
#[derive(Debug, Clone, Default)]
pub(crate) struct TickOptions {
    /// Decide and report; write, freeze and thaw nothing.
    pub(crate) dry_run: bool,
    /// The seam variables the readings honour, recorded in `presence.json`
    /// (empty: live readings).
    pub(crate) seams: BTreeMap<String, String>,
}

/// One node a tick froze or thawed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Acted {
    pub(crate) job_id: String,
    pub(crate) node_idx: u32,
    /// `away`, `calm`, `overdue` or `off` for a thaw; the signal for a
    /// freeze.
    pub(crate) reason: String,
    /// The units the call froze or thawed.
    pub(crate) units: Vec<String>,
    /// The release mode a GPU release step asked for (PT-REL).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) release: Option<blut_types::sched::ReleaseMode>,
}

/// What one tick did.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(crate) struct TickReport {
    pub(crate) schema: &'static str,
    pub(crate) dry_run: bool,
    /// Why the tick did nothing, when it did nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) skipped: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) state: Option<PresenceState>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) why: Option<String>,
    pub(crate) want_freeze: bool,
    pub(crate) want_thaw: bool,
    /// The profile in force after the tick (PT-GAME).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) profile: Option<String>,
    /// The rule that chose it and why (P16): `by`, `why`, `mode`,
    /// `mode_source`, `paused` and the `window` in force.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rule: Option<serde_json::Value>,
    /// The trigger in force, when one is (PT-GAME).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) trigger: Option<TriggerHit>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) frozen: Vec<Acted>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) thawed: Vec<Acted>,
    /// The node a freeze would take (`--dry-run`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) would_freeze: Option<String>,
    /// Why a wanted freeze froze nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) no_victim: Option<String>,
    /// The participation caps of this tick (PT-CAP).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) participation: Option<super::presence_caps::CapsReport>,
    /// The release mode in force and where it came from (PT-REL).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) release: Option<ReleaseReport>,
    /// Preemptible GPU nodes asked to give their GPU back (PT-GPU).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) preempted: Vec<Acted>,
    /// Releases under way raised to a stronger mode (PT-REL).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) escalated: Vec<Acted>,
    /// Drains withdrawn because the profile gives the GPU back (PT-REL).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) cancelled: Vec<Acted>,
    /// The nodes a preemption would ask (`--dry-run`), as `job/node`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) would_preempt: Vec<String>,
    /// The releases a tick would raise (`--dry-run`), as `job/node from -> to`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) would_escalate: Vec<String>,
    /// The drains a tick would withdraw (`--dry-run`), as `job/node`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) would_cancel: Vec<String>,
    /// GPU caps of the profile in force that stay exceeded because no
    /// node over them is preemptible.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) preempt_stuck: Vec<String>,
    /// Errors that did not stop the tick.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) errors: Vec<String>,
}

impl TickReport {
    fn new(dry_run: bool) -> Self {
        Self {
            schema: REPORT_SCHEMA,
            dry_run,
            ..Self::default()
        }
    }

    fn skipped(dry_run: bool, why: impl Into<String>) -> Self {
        Self {
            skipped: Some(why.into()),
            ..Self::new(dry_run)
        }
    }
}

fn event(dir: &Path, kind: &str, now_ms: u64, mut body: serde_json::Value) {
    if let Some(map) = body.as_object_mut() {
        map.insert("at_ms".into(), json!(now_ms));
        map.insert("event".into(), json!(kind));
    }
    // Outside ledger.lock: one appended line, best effort. A rotation racing
    // it moves the line into events.jsonl.1; it does not drop it.
    super::ledger::append_event(dir, body);
}

/// One presence tick with `readings` (see the module docs). Synchronous:
/// run it on a blocking thread. `Ok` with `skipped` set when another tick
/// runs, the last one was too recent, or `[presence]` is off.
pub(crate) fn tick(
    cfg: &BrokerConfig,
    readings: &dyn Readings,
    opts: &TickOptions,
) -> anyhow::Result<TickReport> {
    let dir = crate::paths::locate_admission_state_dir()?;
    let pcfg = &cfg.presence;
    let enabled = pcfg.is_enabled();
    if !enabled
        && !dir.join(pause::PAUSE_DIR).is_dir()
        && !dir.join(super::presence_caps::CAPS_FILE).is_file()
        && !super::presence_caps::has_strays(&dir, presence::now_unix_ms())
    {
        // Off, nothing it could have frozen, and no cap of BLUT's to lift
        // (another state directory's, or one whose state is gone): touch
        // nothing.
        return Ok(TickReport::skipped(opts.dry_run, "presence is off"));
    }
    std::fs::create_dir_all(&dir)?;
    let lock_file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(LOCK_FILE))?;
    let Some(_single_flight) = crate::fslock::try_lock_exclusive(lock_file)? else {
        return Ok(TickReport::skipped(opts.dry_run, "another tick is running"));
    };
    let now = presence::now_unix_ms();
    if !enabled {
        // Presence was turned off: lift its caps, thaw what it froze, and
        // nothing else.
        let mut report = TickReport::skipped(opts.dry_run, "presence is off");
        report.participation = super::presence_caps::tick_caps(
            &dir,
            cfg,
            None,
            None,
            opts.dry_run,
            &mut super::presence_caps::UserManager::from_env(),
            now,
        );
        if !opts.dry_run {
            for node in newest_first(presence_records(&mut report)) {
                thaw(&dir, &node, "off", now, &mut report);
            }
        }
        return Ok(report);
    }

    let prev = presence::previous(&dir, pcfg, now);
    let min_gap = pcfg.tick_secs.saturating_mul(1000) / 2;
    if prev.tick_unix_ms != 0 && now.saturating_sub(prev.tick_unix_ms) < min_gap {
        return Ok(TickReport::skipped(
            opts.dry_run,
            format!(
                "the last tick ran {} ms ago",
                now.saturating_sub(prev.tick_unix_ms)
            ),
        ));
    }

    let next = presence::step(&prev, readings, pcfg, now);
    let mut record = next.record.clone().with_seams(opts.seams.clone());
    let mut report = TickReport::new(opts.dry_run);
    report.state = Some(record.state);
    report.why = Some(record.why.clone());
    report.want_freeze = next.want_freeze;
    report.want_thaw = next.want_thaw;
    report.trigger = record.trigger.clone();
    // The profile in force, by the precedence of `presence::choose` (P16):
    // an override, a time window, the mode, a trigger, the state.
    let ov = presence::load_override(&dir, now);
    let (in_force, choice) = presence::in_force(&dir, pcfg, &record, ov.as_ref(), now);
    let trigger = choice.profile.clone();
    // The trigger in force says how the GPU is taken back, while it is the
    // rule that chose the profile (PT-REL).
    let trigger_hit = if choice.rule == presence::Rule::Trigger {
        record.trigger.clone()
    } else {
        None
    };
    let (profile_name, profile) = pcfg.profile_for(in_force, trigger.as_deref());
    report.profile = Some(profile_name.to_string());
    report.rule = Some(choice.json());
    // Responsive and paused freezes the `--freezable` batch work as a
    // `freeze_batch` profile does (P16).
    let trigger_freeze = profile.freeze_batch || choice.paused;
    report.participation = super::presence_caps::tick_caps(
        &dir,
        cfg,
        Some(in_force),
        trigger.as_deref(),
        opts.dry_run,
        &mut super::presence_caps::UserManager::from_env(),
        now,
    );
    let memory_over = report
        .participation
        .as_ref()
        .is_some_and(super::presence_caps::CapsReport::memory_over);
    let ram_capped = profile.slice_caps.ram_bytes.is_some();
    if opts.dry_run {
        dry_run_freeze(
            cfg,
            &record,
            &next,
            memory_over || trigger_freeze,
            now,
            &mut report,
        );
        preempt_pass(
            &dir,
            pcfg,
            &Selection {
                state: in_force,
                profile: trigger.as_deref(),
                trigger: trigger_hit.as_ref(),
                overridden: ov.as_ref(),
            },
            now,
            true,
            &mut report,
        );
        return Ok(report);
    }
    if record.state != prev.state {
        event(
            &dir,
            EVENT_PRESENCE_STATE,
            now,
            json!({ "from": prev.state, "to": record.state, "why": record.why }),
        );
    }
    let trigger_key =
        |t: &Option<TriggerHit>| t.as_ref().map(|t| (t.trigger.clone(), t.profile.clone()));
    if trigger_key(&record.trigger) != trigger_key(&prev.trigger) {
        event(
            &dir,
            super::presence_triggers::EVENT_PRESENCE_TRIGGER,
            now,
            json!({
                "from": prev.trigger.as_ref().map(|t| &t.trigger),
                "from_profile": prev.trigger.as_ref().map(|t| &t.profile),
                "to": record.trigger.as_ref().map(|t| &t.trigger),
                "to_profile": record.trigger.as_ref().map(|t| &t.profile),
                "why": record.trigger.as_ref().map_or(record.why.as_str(), |t| t.why.as_str()),
            }),
        );
    }

    let mut state = load_state(&dir);
    state.refreeze_after.retain(|_, until| *until > now);
    let thawed_before = report.thawed.len();
    thaw_pass(
        &dir,
        pcfg,
        &next,
        Memory {
            over: memory_over,
            capped: ram_capped,
        },
        trigger_freeze,
        now,
        &mut state,
        &mut report,
    );
    let thawed_now = report.thawed.len() > thawed_before;

    let cause = freeze_cause(
        pcfg,
        &record,
        &next,
        &report,
        trigger_freeze.then_some((profile_name, &choice)),
    );
    match cause {
        Some(cause) if !pcfg.freeze.classes.is_empty() && !thawed_now => {
            freeze_pass(&dir, cfg, &mut record, &cause, now, &mut state, &mut report);
        }
        _ => state.no_victim_reported = false,
    }

    record.frozen = presence_records(&mut report)
        .len()
        .try_into()
        .unwrap_or(u32::MAX);
    if let Err(e) = presence::store_record(&dir, &record) {
        report.errors.push(format!("write presence.json: {e}"));
    }
    if let Err(e) = store_state(&dir, &state) {
        report.errors.push(format!("write {STATE_FILE}: {e:#}"));
    }
    preempt_pass(
        &dir,
        pcfg,
        &Selection {
            state: in_force,
            profile: trigger.as_deref(),
            trigger: trigger_hit.as_ref(),
            overridden: ov.as_ref(),
        },
        now,
        false,
        &mut report,
    );
    Ok(report)
}

/// Ask the preemptible GPU nodes the profile in force takes the GPU from to
/// give it back, in the release mode in force (PT-GPU, PT-REL,
/// [`super::preempt`]): new requests, stronger modes for releases under way
/// (never weaker), `graceful` for drains past `drain_max_secs`, and drains
/// withdrawn once the profile no longer takes the GPU. Requests whose lease
/// is gone are removed. `sel` is what [`presence::in_force`] gave this
/// tick, the same selection the participation caps follow (PT-CAP): a
/// valid override wins over the state and ends any trigger's say, else an
/// active trigger's profile (PT-GAME) is in force.
fn preempt_pass(
    dir: &Path,
    pcfg: &PresenceConfig,
    sel: &Selection<'_>,
    now: u64,
    dry_run: bool,
    report: &mut TickReport,
) {
    use super::preempt::{self, GpuLease, PreemptRequest, ReleaseAction};
    let (name, profile) = pcfg.profile_for(sel.state, sel.profile);
    let (mode, source) = pcfg.release_mode(
        sel.overridden.and_then(|ov| ov.release),
        sel.trigger
            .map(|t| (t.trigger.as_str(), t.profile.as_str())),
        profile,
    );
    report.release = Some(ReleaseReport {
        mode,
        source: source.as_str(),
    });
    let entries = match super::ledger::queue_entries() {
        Ok(entries) => entries,
        Err(e) => {
            report.errors.push(format!("preempt: read the ledger: {e}"));
            return;
        }
    };
    let host = crate::host_identity::hostname();
    let mut requests: Vec<Option<PreemptRequest>> = Vec::new();
    let leases: Vec<GpuLease> = entries
        .iter()
        .filter(|e| {
            e.state == QueueEntryState::Leased
                && e.parent.is_none()
                && e.needs.gpu.count > 0
                && e.host.as_deref().is_none_or(|h| h == host)
        })
        .map(|e| {
            let request =
                preempt::request_for_lease(dir, &e.job_id, e.node_idx, e.lease_id.as_deref());
            let lease = GpuLease {
                job_id: e.job_id.clone(),
                node_idx: e.node_idx,
                lease_id: e.lease_id.clone(),
                class: e.class,
                gpu: e.needs.gpu.count,
                preemptible: e.meta.as_ref().is_some_and(|m| m.preemptible),
                drain: e.meta.as_ref().is_some_and(|m| m.drain),
                admitted_ms: e
                    .lease_id
                    .as_deref()
                    .and_then(|id| preempt::lease_admitted_ms(dir, id))
                    .unwrap_or(0),
                release: request.as_ref().map(|r| r.release),
                requested_ms: request.as_ref().map_or(0, |r| r.requested_unix_ms),
            };
            requests.push(request);
            lease
        })
        .collect();
    if !dry_run {
        // A request is a live lease's, or it is left over: the node ended,
        // or it was admitted again under a new lease.
        for (job, node) in preempt::list_requests(dir) {
            let live = leases
                .iter()
                .zip(&requests)
                .any(|(l, r)| l.job_id == job && l.node_idx == node && r.is_some());
            if !live {
                preempt::remove_request(dir, &job, node);
            }
        }
    }
    let (actions, stuck) = preempt::plan(
        profile,
        mode,
        &leases,
        now,
        pcfg.drain_max_secs.saturating_mul(1000),
    );
    for stuck in &stuck {
        tracing::warn!("presence tick: the {name} profile: {stuck}");
    }
    report.preempt_stuck = stuck;
    let grace_ms = pcfg.preempt_grace_secs.saturating_mul(1000);
    for action in actions {
        match action {
            ReleaseAction::Request {
                lease: i,
                release,
                asked,
                fallback,
            } => {
                let lease = &leases[i];
                let key = node_key(&lease.job_id, lease.node_idx);
                if dry_run {
                    report.would_preempt.push(key);
                    continue;
                }
                let reason = format!(
                    "the {name} profile ({}) lets {} work hold fewer GPUs than it holds",
                    sel.state, lease.class
                );
                let req = PreemptRequest {
                    schema: preempt::REQUEST_SCHEMA.to_string(),
                    job_id: lease.job_id.clone(),
                    node_idx: lease.node_idx,
                    lease_id: lease.lease_id.clone(),
                    requested_unix_ms: now,
                    grace_ms,
                    profile: name.to_string(),
                    reason: reason.clone(),
                    release,
                    asked: (asked != release).then_some(asked),
                    fallback: fallback.map(str::to_string),
                    source: source.as_str().to_string(),
                    release_since_unix_ms: now,
                };
                if let Err(e) = preempt::write_request(dir, &req) {
                    report.errors.push(format!("preempt {key}: {e}"));
                    continue;
                }
                if let Some(why) = fallback {
                    tracing::info!("presence tick: {key}: {asked} asked, {release} instead: {why}");
                }
                event(
                    dir,
                    EVENT_PRESENCE_PREEMPT,
                    now,
                    json!({
                        "job_id": lease.job_id,
                        "node_idx": lease.node_idx,
                        "profile": name,
                        "grace_ms": req.grace_ms,
                        "reason": reason,
                        "release": release,
                        "asked": asked,
                        "fallback": fallback,
                        "source": source.as_str(),
                    }),
                );
                report.preempted.push(Acted {
                    job_id: lease.job_id.clone(),
                    node_idx: lease.node_idx,
                    reason,
                    units: Vec::new(),
                    release: Some(release),
                });
            }
            ReleaseAction::Escalate {
                lease: i,
                from,
                to,
                why,
            } => {
                let lease = &leases[i];
                let key = node_key(&lease.job_id, lease.node_idx);
                if dry_run {
                    report.would_escalate.push(format!("{key} {from} -> {to}"));
                    continue;
                }
                let Some(mut req) = requests[i].clone() else {
                    continue;
                };
                req.release = to;
                req.release_since_unix_ms = now;
                req.grace_ms = grace_ms;
                if let Err(e) = preempt::write_request(dir, &req) {
                    report.errors.push(format!("escalate {key}: {e}"));
                    continue;
                }
                preempt::event(
                    dir,
                    preempt::EVENT_PRESENCE_RELEASE,
                    now,
                    json!({
                        "step": "escalated",
                        "job_id": lease.job_id,
                        "node_idx": lease.node_idx,
                        "profile": name,
                        "from": from,
                        "to": to,
                        "why": why,
                    }),
                );
                report.escalated.push(Acted {
                    job_id: lease.job_id.clone(),
                    node_idx: lease.node_idx,
                    reason: why,
                    units: Vec::new(),
                    release: Some(to),
                });
            }
            ReleaseAction::Cancel { lease: i } => {
                let lease = &leases[i];
                let key = node_key(&lease.job_id, lease.node_idx);
                if dry_run {
                    report.would_cancel.push(key);
                    continue;
                }
                preempt::remove_request_of_lease(
                    dir,
                    &lease.job_id,
                    lease.node_idx,
                    lease.lease_id.as_deref(),
                );
                let reason = format!(
                    "the {name} profile ({}) gives the GPU back before the node reached its \
                     checkpoint",
                    sel.state
                );
                preempt::event(
                    dir,
                    preempt::EVENT_PRESENCE_RELEASE,
                    now,
                    json!({
                        "step": "cancelled",
                        "job_id": lease.job_id,
                        "node_idx": lease.node_idx,
                        "profile": name,
                        "why": reason,
                    }),
                );
                report.cancelled.push(Acted {
                    job_id: lease.job_id.clone(),
                    node_idx: lease.node_idx,
                    reason,
                    units: Vec::new(),
                    release: None,
                });
            }
        }
    }
}

/// What a tick takes the profile in force from (PT-GAME, PT-REL): the
/// state and the profile a selection names ([`presence::in_force`]), the
/// trigger in force (unless an override is), and the override.
pub(crate) struct Selection<'a> {
    pub(crate) state: PresenceState,
    pub(crate) profile: Option<&'a str>,
    pub(crate) trigger: Option<&'a TriggerHit>,
    pub(crate) overridden: Option<&'a presence::PresenceOverride>,
}

/// The release mode in force on a tick, and where it came from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct ReleaseReport {
    pub(crate) mode: blut_types::sched::ReleaseMode,
    pub(crate) source: &'static str,
}

/// Every presence pause record, as `pause::list_all` reads them.
fn presence_records(report: &mut TickReport) -> Vec<PausedNode> {
    match pause::list_all() {
        Ok(all) => all.into_iter().filter(is_presence).collect(),
        Err(e) => {
            report.errors.push(format!("list pause records: {e}"));
            Vec::new()
        }
    }
}

fn newest_first(mut nodes: Vec<PausedNode>) -> Vec<PausedNode> {
    nodes.sort_by(|a, b| {
        b.record
            .paused_unix_ms
            .cmp(&a.record.paused_unix_ms)
            .then_with(|| b.job_id.cmp(&a.job_id))
            .then_with(|| b.node_idx.cmp(&a.node_idx))
    });
    nodes
}

/// Thaw one presence-frozen node, outside `ledger.lock`. `unpause_origin`
/// leaves a person's pause alone.
fn thaw(dir: &Path, node: &PausedNode, reason: &str, now: u64, report: &mut TickReport) -> bool {
    match pause::unpause_origin(&node.job_id, node.node_idx, &presence_origin()) {
        Ok(done) if done.nodes.contains(&node.node_idx) => {
            event(
                dir,
                EVENT_PRESENCE_THAW,
                now,
                json!({
                    "job_id": node.job_id,
                    "node_idx": node.node_idx,
                    "reason": reason,
                    "units": done.thawed,
                    "frozen_ms": now.saturating_sub(node.record.paused_unix_ms),
                }),
            );
            report.thawed.push(Acted {
                job_id: node.job_id.clone(),
                node_idx: node.node_idx,
                reason: reason.to_string(),
                units: done.thawed,
                release: None,
            });
            true
        }
        Ok(_) => false,
        Err(e) => {
            report.errors.push(format!(
                "thaw node {} of {}: {e:#}",
                node.node_idx, node.job_id
            ));
            false
        }
    }
}

/// The memory side of a tick's participation caps.
#[derive(Debug, Clone, Copy)]
struct Memory {
    /// The slice is above a lowered `ram` cap: `MemoryMax=` waits.
    over: bool,
    /// The profile in force has a `ram` cap.
    capped: bool,
}

/// What a tick freezes for: session CPU pressure (`want_freeze`), else a
/// lowered `ram` cap the slice is still above, else a trigger profile with
/// `freeze_batch` in force or responsive and paused (`freeze_profile`, the
/// profile's name and the rule that chose it).
fn freeze_cause(
    pcfg: &PresenceConfig,
    record: &PresenceRecord,
    next: &presence::Step,
    report: &TickReport,
    freeze_profile: Option<(&str, &presence::Choice)>,
) -> Option<Cause> {
    if next.want_freeze {
        let signal = hot_signal(pcfg, record);
        return Some(Cause {
            resource: RESOURCE,
            reason: format!("presence: session cpu pressure ({signal})"),
            signal,
        });
    }
    let pending = report
        .participation
        .as_ref()
        .and_then(|caps| caps.pending_memory_max.map(|cap| (caps, cap)));
    let Some((caps, cap)) = pending else {
        let (profile, choice) = freeze_profile?;
        if choice.paused || matches!(choice.rule, presence::Rule::Mode | presence::Rule::Window) {
            let reason = if choice.paused {
                format!("presence: {} freezes batch work", choice.why)
            } else {
                format!(
                    "presence: the {profile} profile ({}) freezes batch work",
                    choice.why
                )
            };
            return Some(Cause {
                resource: RESOURCE_TRIGGER,
                signal: format!("{} {}", choice.rule.as_str(), choice.mode.as_str()),
                reason,
            });
        }
        let trigger = record
            .trigger
            .as_ref()
            .map_or_else(|| "a trigger".to_string(), |t| t.trigger.clone());
        return Some(Cause {
            resource: RESOURCE_TRIGGER,
            signal: format!("trigger {trigger}"),
            reason: format!(
                "presence: the {profile} profile (selected by {trigger}) freezes batch work"
            ),
        });
    };
    let slice = caps.slice.clone().unwrap_or_default();
    Some(Cause {
        resource: RESOURCE_MEMORY,
        signal: format!("{slice} MemoryMax={cap}"),
        reason: format!(
            "presence: {slice} uses {} bytes, above the {} profile's ram cap of {cap}",
            caps.memory_current
                .map_or_else(|| "?".to_string(), |c| c.to_string()),
            caps.profile
        ),
    })
}

/// The thaws of one tick: every overdue presence freeze (with a refreeze
/// back-off of `max_freeze_secs`); while the slice is above a lowered `ram`
/// cap nothing else; a freeze for a `ram` cap once no `ram` cap is in force;
/// then a freeze for a trigger profile once no profile with `freeze_batch`
/// is in force (`trigger_freeze_on` false); then, of the CPU-pressure
/// freezes, on away every one, newest first, and while present with calm
/// pressure the newest one. With `[presence.freeze] classes` empty, every
/// presence freeze is thawed.
#[allow(clippy::too_many_arguments)]
fn thaw_pass(
    dir: &Path,
    pcfg: &PresenceConfig,
    next: &presence::Step,
    memory: Memory,
    trigger_freeze_on: bool,
    now: u64,
    state: &mut TickState,
    report: &mut TickReport,
) {
    let records = presence_records(report);
    if records.is_empty() {
        return;
    }
    let mut left = Vec::new();
    for node in newest_first(records) {
        if node.record.expires_unix_ms.is_some_and(|at| at <= now) {
            if thaw(dir, &node, "overdue", now, report) {
                state.refreeze_after.insert(
                    node_key(&node.job_id, node.node_idx),
                    now.saturating_add(pcfg.freeze.max_freeze_secs.saturating_mul(1000)),
                );
            }
        } else {
            left.push(node);
        }
    }
    if pcfg.freeze.classes.is_empty() {
        for node in left {
            thaw(dir, &node, "off", now, report);
        }
        return;
    }
    if memory.over {
        // Thawing now would push the slice further above the cap.
        return;
    }
    let (for_memory, left): (Vec<PausedNode>, Vec<PausedNode>) =
        left.into_iter().partition(memory_freeze);
    if !memory.capped {
        for node in for_memory {
            thaw(dir, &node, "uncapped", now, report);
        }
    }
    let (for_trigger, left): (Vec<PausedNode>, Vec<PausedNode>) =
        left.into_iter().partition(trigger_freeze);
    if !trigger_freeze_on {
        for node in for_trigger {
            thaw(dir, &node, "trigger_ended", now, report);
        }
    }
    if !next.want_thaw {
        return;
    }
    match next.record.state {
        PresenceState::Away => {
            for node in left {
                thaw(dir, &node, "away", now, report);
            }
        }
        _ => {
            if let Some(node) = left.first() {
                thaw(dir, node, "calm", now, report);
            }
        }
    }
}

/// The signal that made pressure hot: the first configured signal whose
/// reading in `record` is above its threshold.
fn hot_signal(pcfg: &PresenceConfig, record: &PresenceRecord) -> String {
    // A reading is stored as its number, or `{missing|error: why}`.
    let value = |key: &str| record.readings.get(key)?.as_f64();
    pcfg.pressure
        .signals
        .iter()
        .find(|s| value(&s.metric.key()).is_some_and(|v| v > s.above))
        .or_else(|| pcfg.pressure.signals.first())
        .map(|s| s.metric.key())
        .unwrap_or_default()
}

/// Whether a freezer self-test passed in this boot, as
/// `freezer_selftest.json` caches it. Nothing is run: a presence freeze
/// never runs the self-test.
fn self_test_passed(dir: &Path) -> bool {
    let Some(boot) = crate::host_identity::boot_id() else {
        return false;
    };
    std::fs::read(dir.join(crate::containment::freezer::SELFTEST_CACHE_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|v| {
            v.get("ok").and_then(serde_json::Value::as_bool) == Some(true)
                && v.get("boot_id").and_then(serde_json::Value::as_str) == Some(boot.as_str())
        })
}

/// Write `presence_no_victim` once per hot spell (the futility guard), and
/// report it.
fn no_victim(
    dir: &Path,
    reason: &str,
    detail: serde_json::Value,
    now: u64,
    state: &mut TickState,
    report: &mut TickReport,
) {
    report.no_victim = Some(reason.to_string());
    if !state.no_victim_reported {
        event(
            dir,
            EVENT_PRESENCE_NO_VICTIM,
            now,
            json!({ "reason": reason, "detail": detail }),
        );
        state.no_victim_reported = true;
    }
}

/// The freeze of one tick: pick a victim outside `ledger.lock`, then freeze
/// it under the lock with bounded calls.
fn freeze_pass(
    dir: &Path,
    cfg: &BrokerConfig,
    record: &mut PresenceRecord,
    cause: &Cause,
    now: u64,
    state: &mut TickState,
    report: &mut TickReport,
) {
    let fcfg = &cfg.presence.freeze;
    if state.backoff_until_ms.is_some_and(|until| until > now) {
        report.no_victim = Some("backoff".into());
        return;
    }
    state.backoff_until_ms = None;
    let frozen = presence_records(report)
        .len()
        .try_into()
        .unwrap_or(u32::MAX);
    let mut candidates = match candidates(cfg, state, now) {
        Ok(c) => c,
        Err(e) => {
            report.errors.push(format!("list the running nodes: {e:#}"));
            return;
        }
    };
    sample_cpu(&mut candidates, fcfg, state, now);
    let victim = match pick(&candidates, fcfg, frozen, record.last_freeze_unix_ms, now) {
        Pick::Victim(i) => candidates.swap_remove(i),
        Pick::NoVictim(reason) => {
            let skipped: BTreeMap<String, &str> = candidates
                .iter()
                .filter_map(|c| eligible(c, fcfg).err().map(|s| (c.key(), s.as_str())))
                .collect();
            no_victim(dir, reason, json!(skipped), now, state, report);
            return;
        }
    };
    if !self_test_passed(dir) {
        no_victim(
            dir,
            "selftest",
            json!("no freezer self-test passed in this boot; `blut pause` runs one"),
            now,
            state,
            report,
        );
        return;
    }
    let signal = cause.signal.clone();
    let expires = now.saturating_add(fcfg.max_freeze_secs.saturating_mul(1000));
    let req = PauseRequest::new(PauseOrigin::presence(cause.resource, signal.clone()))
        .with_reason(cause.reason.clone())
        .with_expires_unix_ms(expires)
        .with_freeze(FreezeMode::Once {
            call_timeout: FREEZE_CALL,
        });

    // The bounded critical section: no `.await` and no other lock inside.
    let outcome = {
        let lock = match super::ledger::try_lock_ledger(dir, LEDGER_WAIT) {
            Ok(Some(lock)) => lock,
            Ok(None) => {
                report.no_victim = Some("ledger_busy".into());
                return;
            }
            Err(e) => {
                report.errors.push(format!("ledger.lock: {e}"));
                return;
            }
        };
        let outcome = match recheck(cfg, &victim) {
            Some(skip) => Err(format!("changed before the freeze: {}", skip.as_str())),
            None => pause::pause_node_with(&victim.job_id, victim.node_idx, &req)
                .map_err(|e| format!("{e:#}")),
        };
        drop(lock);
        outcome
    };
    match outcome {
        Ok(done) if done.paused.contains(&victim.node_idx) => {
            record.last_freeze_unix_ms = Some(now);
            state.no_victim_reported = false;
            event(
                dir,
                EVENT_PRESENCE_FREEZE,
                now,
                json!({
                    "job_id": victim.job_id,
                    "node_idx": victim.node_idx,
                    "signal": signal,
                    "resource": cause.resource,
                    "units": done.frozen,
                    "cpu_delta_ns": victim.cpu_delta_ns,
                    "expires_unix_ms": expires,
                }),
            );
            report.frozen.push(Acted {
                job_id: victim.job_id,
                node_idx: victim.node_idx,
                reason: signal,
                units: done.frozen,
                release: None,
            });
        }
        Ok(_) => report.no_victim = Some("paused_already".into()),
        Err(e) => {
            state.backoff_until_ms = Some(now.saturating_add(
                FAILED_FREEZE_BACKOFF_MS.max(fcfg.cooldown_secs.saturating_mul(1000)),
            ));
            event(
                dir,
                EVENT_PRESENCE_FREEZE,
                now,
                json!({
                    "job_id": victim.job_id,
                    "node_idx": victim.node_idx,
                    "signal": signal,
                    "resource": cause.resource,
                    "rolled_back": true,
                    "error": e,
                }),
            );
            report.errors.push(format!(
                "freeze node {} of {}: {e}",
                victim.node_idx, victim.job_id
            ));
        }
    }
}

/// `--dry-run`: what the freeze would pick. Nothing is written, frozen or
/// thawed.
fn dry_run_freeze(
    cfg: &BrokerConfig,
    record: &PresenceRecord,
    next: &presence::Step,
    memory_over: bool,
    now: u64,
    report: &mut TickReport,
) {
    let fcfg = &cfg.presence.freeze;
    if !(next.want_freeze || memory_over) || fcfg.classes.is_empty() {
        return;
    }
    let dir = crate::paths::locate_admission_state_dir();
    let mut state = dir.as_deref().map(load_state).unwrap_or_default();
    let frozen = presence_records(report)
        .len()
        .try_into()
        .unwrap_or(u32::MAX);
    match candidates(cfg, &state, now) {
        Ok(mut cands) => {
            sample_cpu(&mut cands, fcfg, &mut state, now);
            match pick(&cands, fcfg, frozen, record.last_freeze_unix_ms, now) {
                Pick::Victim(i) => report.would_freeze = Some(cands[i].key()),
                Pick::NoVictim(reason) => report.no_victim = Some(reason.into()),
            }
        }
        Err(e) => report.errors.push(format!("list the running nodes: {e:#}")),
    }
}

/// The re-check under `ledger.lock`: the node is not paused, no launch runs
/// nested under its job, it holds no legacy slot and its lease is still
/// there. `Some` names what changed.
fn recheck(cfg: &BrokerConfig, victim: &Candidate) -> Option<Skip> {
    if pause::is_paused(&victim.job_id, victim.node_idx) {
        return Some(Skip::Paused);
    }
    if !super::nested::children_of(&victim.job_id).is_empty() {
        return Some(Skip::NestedDriver);
    }
    if legacy_slot_held(cfg, &victim.job_id, victim.node_idx) {
        return Some(Skip::LegacySlot);
    }
    let leased = super::ledger::queue_entries().is_ok_and(|entries| {
        entries.iter().any(|e| {
            e.state == QueueEntryState::Leased
                && e.job_id == victim.job_id
                && e.node_idx == victim.node_idx
        })
    });
    (!leased).then_some(Skip::NotRunning)
}

// ── Reading the running nodes ───────────────────────────────────────────

/// Every leased node of the host ledger as a [`Candidate`] (CPU not sampled
/// yet).
fn candidates(cfg: &BrokerConfig, state: &TickState, now: u64) -> anyhow::Result<Vec<Candidate>> {
    let dir = crate::paths::locate_admission_state_dir()?;
    let host = crate::host_identity::hostname();
    let entries = super::ledger::queue_entries()?;
    Ok(entries
        .iter()
        .filter(|e| e.state == QueueEntryState::Leased)
        .map(|e| candidate(&dir, cfg, e, &host, state, now))
        .collect())
}

fn candidate(
    dir: &Path,
    cfg: &BrokerConfig,
    e: &QueueEntry,
    host: &str,
    state: &TickState,
    now: u64,
) -> Candidate {
    let key = node_key(&e.job_id, e.node_idx);
    let recorded = crate::jobs::systemd_units_for_node(&e.job_id, e.node_idx).unwrap_or_default();
    let units = if recorded.is_empty() {
        Vec::new()
    } else {
        crate::jobs::live_systemd_units_for_node(&e.job_id, e.node_idx).unwrap_or_default()
    };
    Candidate {
        job_id: e.job_id.clone(),
        node_idx: e.node_idx,
        class: e.class,
        needs: e.needs.clone(),
        freezable: e.meta.as_ref().is_some_and(|m| m.freezable),
        launch_pool_or_gpu: launch_needs_pool_or_gpu(&e.job_id),
        nested: e.parent.is_some(),
        has_children: !super::nested::children_of(&e.job_id).is_empty(),
        legacy_slot: legacy_slot_held(cfg, &e.job_id, e.node_idx),
        units,
        has_unit_records: !recorded.is_empty(),
        remote: e.host.as_deref().is_some_and(|h| h != host),
        paused: pause::is_paused(&e.job_id, e.node_idx),
        run_ms: e
            .lease_id
            .as_deref()
            .and_then(|id| super::preempt::lease_admitted_ms(dir, id))
            .map(|at| now.saturating_sub(at)),
        refreeze_backoff: state.refreeze_after.get(&key).is_some_and(|t| *t > now),
        cpu_delta_ns: 0,
    }
}

/// Whether the job's `launch.json` asks for a pool or a GPU (`--pool`, or
/// default needs with pools or a GPU). A record that cannot be read counts
/// as yes.
fn launch_needs_pool_or_gpu(job_id: &str) -> bool {
    let Ok(jobs) = crate::paths::jobs_dir() else {
        return true;
    };
    let path = jobs
        .join(job_id)
        .join(crate::cli::launch_options::LAUNCH_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return false,
        Err(_) => return true,
    };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
        return true;
    };
    let pools = v
        .get("pools")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|p| !p.is_empty());
    let defaults = v.get("default_needs").is_some_and(|needs| {
        serde_json::from_value::<ResourceNeeds>(needs.clone()).map_or(true, |n| {
            !n.pools.is_empty() || n.gpu.count > 0 || n.gpu.min_vram_mib > 0
        })
    });
    pools || defaults
}

/// The directories legacy `heavy` bodies write their `held/` markers in:
/// each configured pool's `legacy_flock_dir`, and `$XDG_RUNTIME_DIR/heavy`.
fn legacy_dirs(cfg: &BrokerConfig) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = cfg
        .pools
        .iter()
        .filter_map(|(_, pool)| pool.legacy_dir().ok().flatten())
        .collect();
    if let Some(runtime) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(runtime).join("heavy"));
    }
    dirs.sort();
    dirs.dedup();
    dirs
}

/// Whether a legacy `heavy` body inside node `node` of `job` holds a slot:
/// a `<legacy_dir>/held/<job>.<node>.<pid>` marker names a slot file that is
/// locked (tried as the ledger's `LegacyPool::take` does). A marker that
/// cannot be read counts as held.
pub(crate) fn legacy_slot_held(cfg: &BrokerConfig, job: &str, node: u32) -> bool {
    let prefix = format!("{job}.{node}.");
    legacy_dirs(cfg).iter().any(|dir| {
        let Ok(entries) = std::fs::read_dir(dir.join("held")) else {
            return false;
        };
        entries.flatten().any(|entry| {
            let name = entry.file_name();
            let Some(pid) = name.to_str().and_then(|n| n.strip_prefix(&prefix)) else {
                return false;
            };
            if pid.is_empty() || !pid.chars().all(|c| c.is_ascii_digit()) {
                return false;
            }
            match std::fs::read_to_string(entry.path()) {
                Ok(text) => {
                    let slot = PathBuf::from(text.trim());
                    let slot = if slot.is_absolute() {
                        slot
                    } else {
                        dir.join(slot)
                    };
                    slot_locked(&slot)
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
                Err(_) => true,
            }
        })
    })
}

/// Whether another handle holds the lock on `slot`. No file is free; a file
/// that cannot be opened counts as held.
fn slot_locked(slot: &Path) -> bool {
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(slot)
    {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return false,
        Err(_) => return true,
    };
    !matches!(crate::fslock::try_lock_exclusive(file), Ok(Some(_)))
}

/// Fill `cpu_delta_ns` of every eligible candidate from `systemctl show -p
/// CPUUsageNSec` of its units, against the previous sample in `state` (the
/// whole count on a first sample), and keep the new samples.
fn sample_cpu(candidates: &mut [Candidate], cfg: &FreezeConfig, state: &mut TickState, now: u64) {
    let mut seen = BTreeMap::new();
    for c in candidates.iter_mut() {
        if eligible(c, cfg).is_err() {
            continue;
        }
        let mut delta = 0u64;
        for unit in &c.units {
            let Some(nsec) = cpu_usage_nsec(unit) else {
                continue;
            };
            let prev = state
                .cpu
                .get(unit)
                .map(|(_, n)| *n)
                .filter(|n| *n <= nsec)
                .unwrap_or(0);
            delta = delta.saturating_add(nsec - prev);
            seen.insert(unit.clone(), (now, nsec));
        }
        c.cpu_delta_ns = delta;
    }
    state.cpu = seen;
}

/// `CPUUsageNSec` of `unit`, bounded by [`CPU_READ`]. `None` when it is
/// unreadable or not accounted.
fn cpu_usage_nsec(unit: &str) -> Option<u64> {
    let mut cmd = crate::jobs::systemctl_command();
    cmd.args(["--user", "show", "-p", "CPUUsageNSec", "--", unit]);
    let out = super::rules::run_for_stdout(&mut cmd, CPU_READ).ok()?;
    super::probe::parse_properties(&out)
        .get("CPUUsageNSec")?
        .parse::<u64>()
        .ok()
}

// ── Tick sources ────────────────────────────────────────────────────────

/// Keeps the in-process ticker running while held; dropping it stops it.
#[derive(Debug)]
#[non_exhaustive]
pub(crate) struct TickerGuard {
    _stop: mpsc::Sender<()>,
}

/// Start the in-process ticker for this launch, when `[presence]` is
/// configured: a thread that ticks at once and then every `tick_secs` on
/// live readings, until the guard drops. It never ticks on test seams.
pub(crate) fn ticker_guard(cfg: &BrokerConfig) -> Option<TickerGuard> {
    if !cfg.presence.is_enabled() {
        return None;
    }
    let (stop, stopped) = mpsc::channel::<()>();
    let cfg = cfg.clone();
    let every = Duration::from_secs(cfg.presence.tick_secs.max(1));
    let spawned = std::thread::Builder::new()
        .name("blut-presence-tick".into())
        .spawn(move || {
            let readings = LiveReadings::shared();
            loop {
                if readings.seams().is_some() {
                    tracing::debug!("presence tick skipped: test seams are live in this process");
                } else {
                    match tick(&cfg, &readings, &TickOptions::default()) {
                        Ok(report) => {
                            for e in &report.errors {
                                tracing::warn!("presence tick: {e}");
                            }
                        }
                        Err(e) => tracing::warn!("presence tick: {e:#}"),
                    }
                }
                if !matches!(
                    stopped.recv_timeout(every),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            }
        });
    match spawned {
        Ok(_) => Some(TickerGuard { _stop: stop }),
        Err(e) => {
            tracing::warn!("presence ticker: {e}");
            None
        }
    }
}

/// Drop the presence pause records a reboot made stale (`queue recover`):
/// a presence record whose node has no live unit froze nothing that still
/// exists. A person's pause is kept.
pub(crate) fn on_recover(dir: &Path) {
    let root = dir.join(pause::PAUSE_DIR);
    let Ok(jobs) = std::fs::read_dir(&root) else {
        return;
    };
    for job in jobs.flatten() {
        let Some(job_id) = job.file_name().to_str().map(String::from) else {
            continue;
        };
        let Ok(nodes) = std::fs::read_dir(job.path()) else {
            continue;
        };
        for node in nodes.flatten() {
            let Some(idx) = node
                .file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .and_then(|n| n.parse::<u32>().ok())
            else {
                continue;
            };
            let presence = std::fs::read(node.path())
                .ok()
                .and_then(|b| serde_json::from_slice::<pause::PauseRecord>(&b).ok())
                .is_some_and(|r| matches!(r.origin, PauseOrigin::Presence { .. }));
            if !presence {
                continue;
            }
            let live = crate::jobs::live_systemd_units_for_node(&job_id, idx)
                .is_ok_and(|units| !units.is_empty());
            if !live && let Err(e) = std::fs::remove_file(node.path()) {
                tracing::warn!("recover: drop the presence pause of {job_id}/{idx}: {e}");
            }
        }
        // The job's directory goes with its last record.
        let _ = std::fs::remove_dir(job.path());
    }
    let _ = std::fs::remove_file(dir.join(STATE_FILE));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::broker::rules::{FixedReadings, Reading};

    const NOW: u64 = 1_800_000_000_000;

    fn freeze_cfg() -> FreezeConfig {
        PresenceConfig::from_toml(
            "[freeze]\nclasses = [\"batch\"]\nmax_frozen = 2\ncooldown_secs = 20\nmin_run_secs = 90\n",
        )
        .unwrap()
        .freeze
    }

    /// A freezable batch node that may be frozen.
    fn ok(job: &str, cpu: u64) -> Candidate {
        Candidate {
            job_id: job.into(),
            node_idx: 0,
            class: QueueClass::Batch,
            needs: ResourceNeeds::new().with_cpu_millis(1000),
            freezable: true,
            launch_pool_or_gpu: false,
            nested: false,
            has_children: false,
            legacy_slot: false,
            units: vec![format!("{job}.service")],
            has_unit_records: true,
            remote: false,
            paused: false,
            run_ms: Some(120_000),
            refreeze_backoff: false,
            cpu_delta_ns: cpu,
        }
    }

    #[test]
    fn the_victim_table() {
        let cfg = freeze_cfg();
        assert_eq!(eligible(&ok("a", 1), &cfg), Ok(()));
        let cases: Vec<(&str, Candidate, Skip)> = vec![
            (
                "interactive",
                Candidate {
                    class: QueueClass::Interactive,
                    ..ok("i", 9)
                },
                Skip::Class,
            ),
            (
                "ci",
                Candidate {
                    class: QueueClass::Ci,
                    ..ok("c", 9)
                },
                Skip::Class,
            ),
            (
                "not freezable",
                Candidate {
                    freezable: false,
                    ..ok("n", 9)
                },
                Skip::NotFreezable,
            ),
            (
                "gpu",
                Candidate {
                    needs: ResourceNeeds::new().with_gpu(1, 0),
                    ..ok("g", 9)
                },
                Skip::Gpu,
            ),
            (
                "pool",
                Candidate {
                    needs: ResourceNeeds::new().with_pool("heavy", 1),
                    ..ok("p", 9)
                },
                Skip::Pool,
            ),
            (
                "launch pool",
                Candidate {
                    launch_pool_or_gpu: true,
                    ..ok("lp", 9)
                },
                Skip::Pool,
            ),
            (
                "nested",
                Candidate {
                    nested: true,
                    ..ok("ne", 9)
                },
                Skip::Nested,
            ),
            (
                "nested driver",
                Candidate {
                    has_children: true,
                    ..ok("nd", 9)
                },
                Skip::NestedDriver,
            ),
            (
                "legacy slot",
                Candidate {
                    legacy_slot: true,
                    ..ok("l", 9)
                },
                Skip::LegacySlot,
            ),
            (
                "remote",
                Candidate {
                    remote: true,
                    ..ok("r", 9)
                },
                Skip::Remote,
            ),
            (
                "in process",
                Candidate {
                    has_unit_records: false,
                    units: vec![],
                    ..ok("ip", 9)
                },
                Skip::InProcess,
            ),
            (
                "units gone",
                Candidate {
                    units: vec![],
                    ..ok("ug", 9)
                },
                Skip::NotRunning,
            ),
            (
                "paused",
                Candidate {
                    paused: true,
                    ..ok("pa", 9)
                },
                Skip::Paused,
            ),
            (
                "young",
                Candidate {
                    run_ms: Some(89_999),
                    ..ok("y", 9)
                },
                Skip::TooYoung,
            ),
            (
                "unknown age",
                Candidate {
                    run_ms: None,
                    ..ok("u", 9)
                },
                Skip::TooYoung,
            ),
            (
                "refreeze",
                Candidate {
                    refreeze_backoff: true,
                    ..ok("rf", 9)
                },
                Skip::Refreeze,
            ),
        ];
        for (what, c, want) in &cases {
            assert_eq!(eligible(c, &cfg), Err(*want), "{what}");
        }
        // None of them is ever picked, however much CPU they use.
        let skipped: Vec<Candidate> = cases.iter().map(|(_, c, _)| c.clone()).collect();
        assert_eq!(
            pick(&skipped, &cfg, 0, None, NOW),
            Pick::NoVictim("none_eligible")
        );
        // Freeze classes empty (the default): nothing is eligible.
        assert_eq!(
            eligible(&ok("a", 1), &FreezeConfig::default()),
            Err(Skip::Class)
        );
    }

    #[test]
    fn one_victim_the_busiest_within_max_frozen_and_cooldown() {
        let cfg = freeze_cfg();
        let cands = vec![
            ok("small", 10),
            Candidate {
                freezable: false,
                ..ok("huge", 1_000)
            },
            ok("big", 500),
            ok("mid", 100),
        ];
        assert_eq!(pick(&cands, &cfg, 0, None, NOW), Pick::Victim(2));
        assert_eq!(
            pick(&cands, &cfg, 2, None, NOW),
            Pick::NoVictim("max_frozen")
        );
        assert_eq!(
            pick(&cands, &cfg, 1, Some(NOW - 19_999), NOW),
            Pick::NoVictim("cooldown")
        );
        assert_eq!(
            pick(&cands, &cfg, 1, Some(NOW - 20_000), NOW),
            Pick::Victim(2)
        );
        // min_run_secs = 90.
        let young = vec![Candidate {
            run_ms: Some(60_000),
            ..ok("big", 500)
        }];
        assert_eq!(
            pick(&young, &cfg, 0, None, NOW),
            Pick::NoVictim("none_eligible")
        );
    }

    /// Memory and IO pressure never make a freeze wanted: only the
    /// configured session CPU signals count.
    #[test]
    fn hot_memory_or_io_pressure_wants_no_freeze() {
        let cfg = PresenceConfig::from_toml(
            "tick_secs = 10\n[pressure]\nsignals = [{ psi = { cgroup = \"session.slice\", resource = \"cpu\" }, above = 10 }]\nhot_ticks = 1\n[freeze]\nclasses = [\"batch\"]\n",
        )
        .unwrap();
        let cpu = cfg.pressure.signals[0].metric.key();
        let readings = |cpu_v: f64| {
            let mut values: BTreeMap<String, Reading> = [
                ("session_idle_secs", 1.0),
                ("session_locked_secs", 0.0),
                ("remote_sessions", 0.0),
                ("psi:session.slice:memory:some:avg10", 99.0),
                ("psi:session.slice:io:some:avg10", 99.0),
                ("psi:/:memory:full:avg10", 99.0),
                ("psi:/:io:full:avg10", 99.0),
            ]
            .into_iter()
            .map(|(k, v)| (k.to_string(), Reading::Value(v)))
            .collect();
            values.insert(cpu.clone(), Reading::Value(cpu_v));
            FixedReadings::new(values)
        };
        let prev = PresenceRecord {
            state: PresenceState::Present,
            since_unix_ms: NOW - 60_000,
            tick_unix_ms: NOW - 10_000,
            ..PresenceRecord::default()
        };
        let calm = presence::step(&prev, &readings(1.0), &cfg, NOW);
        assert_eq!(calm.record.state, PresenceState::Present);
        assert!(!calm.want_freeze, "memory and io are hot, cpu is calm");
        let hot = presence::step(&prev, &readings(50.0), &cfg, NOW);
        assert!(hot.want_freeze, "cpu pressure is what freezes");
        assert_eq!(
            hot_signal(&cfg, &hot.record),
            cpu,
            "the pause names the cpu signal"
        );
    }

    #[test]
    fn the_tick_state_round_trips_and_ignores_other_schemas() {
        let dir = tempfile::tempdir().unwrap();
        let mut state = TickState::default();
        state.cpu.insert("u.service".into(), (1, 2));
        state.refreeze_after.insert("j/0".into(), 3);
        store_state(dir.path(), &state).unwrap();
        let back = load_state(dir.path());
        assert_eq!(back.cpu, state.cpu);
        assert_eq!(back.refreeze_after, state.refreeze_after);
        std::fs::write(
            dir.path().join(STATE_FILE),
            r#"{"schema":"other","cpu":{}}"#,
        )
        .unwrap();
        assert_eq!(load_state(dir.path()), TickState::default());
    }
}
