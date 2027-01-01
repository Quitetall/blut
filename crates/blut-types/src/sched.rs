// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Wire types of the 0.4 scheduling track (docs/HOST_SCHEDULING.md): what a
//! ticket carries besides its class and needs ([`TicketMeta`]), presence
//! ([`PresenceView`]), who cancelled a job ([`CancelOrigin`]), the queue
//! policy names and the backfill modes, and the `events.jsonl` kinds the
//! track adds.
//!
//! Package SCH-FND fixes these types; later packages fill in what reads them.
//! Every field a 0.3 reader does not know is left out of the JSON when it is
//! unset, so files without them read and write as before.
//!
//! wasm32-safe: no filesystem, clocks or threads.

use std::fmt;
use std::str::FromStr;

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};

// ── Presence ────────────────────────────────────────────────────────────

/// Whether the owner is at the machine.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PresenceState {
    /// Someone uses the machine's session.
    Present,
    /// The session is idle, locked or gone.
    Away,
    /// Not known (no reading, or a reading from a test seam).
    #[default]
    Unknown,
}

impl PresenceState {
    /// Every state, in declaration order.
    pub const ALL: [PresenceState; 3] = [
        PresenceState::Present,
        PresenceState::Away,
        PresenceState::Unknown,
    ];

    /// The snake_case name.
    pub fn as_str(self) -> &'static str {
        match self {
            PresenceState::Present => "present",
            PresenceState::Away => "away",
            PresenceState::Unknown => "unknown",
        }
    }
}

impl fmt::Display for PresenceState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PresenceState {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        PresenceState::ALL
            .into_iter()
            .find(|state| state.as_str() == s.trim())
            .ok_or_else(|| format!("unknown presence state `{s}` (present, away or unknown)"))
    }
}

/// How a GPU node gives its GPU back when a participation profile takes it
/// (docs/PARTICIPATION.md P12). Ordered from mildest to strongest: a
/// release that is under way only ever moves up this order.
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
#[serde(rename_all = "kebab-case")]
pub enum ReleaseMode {
    /// The command finishes its current interval, writes its next scheduled
    /// checkpoint and exits 75. Nothing is lost.
    NextCheckpoint,
    /// SIGTERM: the command checkpoints at its next safe point and exits;
    /// it is killed after the grace (the default).
    #[default]
    Graceful,
    /// SIGKILL to the whole node at once. Work since its last checkpoint is
    /// lost.
    Now,
}

impl ReleaseMode {
    /// Every mode, mildest first.
    pub const ALL: [ReleaseMode; 3] = [
        ReleaseMode::NextCheckpoint,
        ReleaseMode::Graceful,
        ReleaseMode::Now,
    ];

    /// The name as written in configuration and on the command line.
    pub fn as_str(self) -> &'static str {
        match self {
            ReleaseMode::NextCheckpoint => "next-checkpoint",
            ReleaseMode::Graceful => "graceful",
            ReleaseMode::Now => "now",
        }
    }
}

impl fmt::Display for ReleaseMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReleaseMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        ReleaseMode::ALL
            .into_iter()
            .find(|mode| mode.as_str() == s.trim())
            .ok_or_else(|| format!("unknown release mode `{s}` (next-checkpoint, graceful or now)"))
    }
}

/// `source` of a [`PresenceView`] read from the live probes.
pub const PRESENCE_SOURCE_LIVE: &str = "live";
/// `source` of a [`PresenceView`] set by `blut host presence set`.
pub const PRESENCE_SOURCE_OVERRIDE: &str = "override";
/// `source` of a [`PresenceView`] written under a test seam. It reads as
/// [`PresenceState::Unknown`] in any process without the same seams.
pub const PRESENCE_SOURCE_SEAM: &str = "seam";

/// Presence as the queue views show it (`QueueSnapshot::presence`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PresenceView {
    /// The state.
    pub state: PresenceState,
    /// Since when (unix ms).
    pub since_unix_ms: u64,
    /// The `[presence]` profile in force.
    pub profile: String,
    /// Nodes frozen for presence right now.
    pub frozen: u32,
    /// When a manual override ends (unix ms), while one is in force.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_until_unix_ms: Option<u64>,
    /// Where the state came from: [`PRESENCE_SOURCE_LIVE`],
    /// [`PRESENCE_SOURCE_OVERRIDE`] or [`PRESENCE_SOURCE_SEAM`].
    pub source: String,
    /// The rule that chose the profile: `override`, `window`, `mode`,
    /// `trigger` or `detection` (docs/PARTICIPATION.md P16). Absent from
    /// views written before it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<String>,
    /// Why that rule is in force, in words.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_why: Option<String>,
}

impl PresenceView {
    /// A view of `state` since `since_unix_ms`, read from `source`, with no
    /// profile, nothing frozen and no override.
    pub fn new(state: PresenceState, since_unix_ms: u64, source: impl Into<String>) -> Self {
        Self {
            state,
            since_unix_ms,
            profile: String::new(),
            frozen: 0,
            override_until_unix_ms: None,
            source: source.into(),
            rule: None,
            rule_why: None,
        }
    }

    /// Set the rule that chose the profile and why.
    pub fn with_rule(mut self, rule: impl Into<String>, why: impl Into<String>) -> Self {
        self.rule = Some(rule.into());
        self.rule_why = Some(why.into());
        self
    }

    /// Set the profile.
    pub fn with_profile(mut self, profile: impl Into<String>) -> Self {
        self.profile = profile.into();
        self
    }

    /// Set the number of frozen nodes.
    pub fn with_frozen(mut self, frozen: u32) -> Self {
        self.frozen = frozen;
        self
    }

    /// Set the end of the override in force.
    pub fn with_override_until_unix_ms(mut self, until: u64) -> Self {
        self.override_until_unix_ms = Some(until);
        self
    }
}

// ── Ticket metadata ─────────────────────────────────────────────────────

/// The lowest priority a ticket may carry.
pub const PRIORITY_MIN: i8 = -8;
/// The highest priority a ticket may carry.
pub const PRIORITY_MAX: i8 = 8;

fn check_priority(priority: i8) -> Result<i8, String> {
    if (PRIORITY_MIN..=PRIORITY_MAX).contains(&priority) {
        Ok(priority)
    } else {
        Err(format!(
            "priority {priority} is outside {PRIORITY_MIN}..={PRIORITY_MAX}"
        ))
    }
}

fn de_priority<'de, D: Deserializer<'de>>(d: D) -> Result<i8, D::Error> {
    let raw = i64::deserialize(d)?;
    i8::try_from(raw)
        .map_err(|_| format!("priority {raw} is outside {PRIORITY_MIN}..={PRIORITY_MAX}"))
        .and_then(check_priority)
        .map_err(serde::de::Error::custom)
}

fn is_zero(v: &i8) -> bool {
    *v == 0
}

fn is_false(v: &bool) -> bool {
    !*v
}

/// What a ticket carries besides its class and needs. Every field is left
/// out of the JSON at its default, so a 0.3 ticket and a 0.4 ticket without
/// metadata are byte-identical.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct TicketMeta {
    /// The project the work belongs to (`--project`, else
    /// [`normalize_project`] of the launch repository). Fair share accrues
    /// per project.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// Priority within the class, [`PRIORITY_MIN`]..=[`PRIORITY_MAX`];
    /// higher runs first. 0 keeps the 0.3 order.
    #[serde(skip_serializing_if = "is_zero", deserialize_with = "de_priority")]
    #[schemars(with = "i8")]
    pub priority: i8,
    /// The supersede tag: a later generation of the same key replaces this
    /// one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supersede: Option<SupersedeTag>,
    /// The launch promised the node may be frozen while the owner is present
    /// (`--freezable`, batch only).
    #[serde(skip_serializing_if = "is_false")]
    pub freezable: bool,
    /// The node may give its GPU back by checkpointing and exiting when a
    /// participation profile takes the GPU away, and is requeued to resume
    /// later (docs/PARTICIPATION.md P7; a command node's `preemptible`).
    #[serde(skip_serializing_if = "is_false")]
    pub preemptible: bool,
    /// The preemptible node also stops at its next scheduled checkpoint
    /// when asked through its drain file (a command node's `drain = true`,
    /// CONTRACT.md §13), so it can give its GPU back without losing work.
    #[serde(skip_serializing_if = "is_false")]
    pub drain: bool,
    /// Job ids this one starts after (`--after`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub after: Vec<String>,
}

impl TicketMeta {
    /// No metadata: no project, priority 0, no supersede tag, not
    /// freezable, nothing to wait for.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the priority; a value outside [`PRIORITY_MIN`]..=[`PRIORITY_MAX`]
    /// is refused.
    pub fn with_priority(mut self, priority: i8) -> Result<Self, String> {
        self.priority = check_priority(priority)?;
        Ok(self)
    }

    /// Set the project.
    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Set the supersede tag.
    pub fn with_supersede(mut self, tag: SupersedeTag) -> Self {
        self.supersede = Some(tag);
        self
    }

    /// Mark the work freezable or not.
    pub fn with_freezable(mut self, freezable: bool) -> Self {
        self.freezable = freezable;
        self
    }

    /// Mark the work preemptible (checkpoint-and-exit GPU release) or not.
    pub fn with_preemptible(mut self, preemptible: bool) -> Self {
        self.preemptible = preemptible;
        self
    }

    /// Mark the work able to stop at its next checkpoint when asked
    /// (`drain = true`) or not.
    pub fn with_drain(mut self, drain: bool) -> Self {
        self.drain = drain;
        self
    }

    /// Start after these jobs.
    pub fn with_after(mut self, after: Vec<String>) -> Self {
        self.after = after;
        self
    }

    /// Whether every field is at its default.
    pub fn is_empty(&self) -> bool {
        self == &Self::default()
    }
}

/// A supersede tag: tickets with the same `key` and a lower `generation` are
/// withdrawn (or, when running, cancelled) once this one is filed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SupersedeTag {
    /// The key ([`supersede_key`]).
    pub key: String,
    /// Higher replaces lower.
    pub generation: u64,
    /// The git ref the work builds. `protect` globs match it, never the key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ref_name: Option<String>,
}

impl SupersedeTag {
    /// A tag of `key` at `generation`, without a ref.
    pub fn new(key: impl Into<String>, generation: u64) -> Self {
        Self {
            key: key.into(),
            generation,
            ref_name: None,
        }
    }

    /// Set the ref.
    pub fn with_ref_name(mut self, ref_name: impl Into<String>) -> Self {
        self.ref_name = Some(ref_name.into());
        self
    }
}

/// The lease a nested launch runs under: a node of `job_id` whose process
/// started another blut launch.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct LeaseParentRef {
    /// The parent's lease id.
    pub lease_id: String,
    /// The parent's job.
    pub job_id: String,
    /// The parent's node.
    pub node_idx: u32,
}

impl LeaseParentRef {
    /// Node `node_idx` of `job_id`, holding lease `lease_id`.
    pub fn new(lease_id: impl Into<String>, job_id: impl Into<String>, node_idx: u32) -> Self {
        Self {
            lease_id: lease_id.into(),
            job_id: job_id.into(),
            node_idx,
        }
    }
}

// ── Cancel origin ───────────────────────────────────────────────────────

/// The file in a job directory recording who cancelled the job.
pub const CANCEL_ORIGIN_FILE: &str = "cancel_origin.json";

/// Who cancelled a job, as `<job_dir>/cancel_origin.json` records it. The
/// first writer wins.
///
/// There is deliberately no variant for signals: SIGTERM, a logout, a
/// shutdown, a crash or an OOM kill writes no record, so a reader treats a
/// cancelled job without one as "not cancelled by a person".
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "origin", rename_all = "snake_case")]
pub enum CancelOrigin {
    /// `blut cancel` or a UI's cancel, by `by` (`user@host`).
    User {
        /// Who, as `user@host`.
        by: String,
    },
    /// A later generation of the same supersede key replaced it.
    Supersede {
        /// The job that replaced it.
        by_job: String,
    },
    /// Its parent job was cancelled.
    Cascade {
        /// The cancelled parent.
        parent_job: String,
    },
}

impl CancelOrigin {
    /// A user cancel by `by`.
    pub fn user(by: impl Into<String>) -> Self {
        CancelOrigin::User { by: by.into() }
    }

    /// Replaced by job `by_job`.
    pub fn supersede(by_job: impl Into<String>) -> Self {
        CancelOrigin::Supersede {
            by_job: by_job.into(),
        }
    }

    /// Cancelled with its parent `parent_job`.
    pub fn cascade(parent_job: impl Into<String>) -> Self {
        CancelOrigin::Cascade {
            parent_job: parent_job.into(),
        }
    }
}

// ── Policy names ────────────────────────────────────────────────────────

/// `[queue] policy`: the objective that orders tickets within a band.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QueuePolicyName {
    /// First in, first out (by priority, then arrival). The 0.3 order.
    #[default]
    Fifo,
    /// Weighted shortest processing time: priority per estimated duration.
    Wspt,
    /// Longest remaining critical path first.
    CriticalPath,
    /// Best fit of the free capacity.
    Pack,
    /// A weighted mix of the others.
    Hybrid,
}

impl QueuePolicyName {
    /// Every policy, in declaration order.
    pub const ALL: [QueuePolicyName; 5] = [
        QueuePolicyName::Fifo,
        QueuePolicyName::Wspt,
        QueuePolicyName::CriticalPath,
        QueuePolicyName::Pack,
        QueuePolicyName::Hybrid,
    ];

    /// The snake_case name.
    pub fn as_str(self) -> &'static str {
        match self {
            QueuePolicyName::Fifo => "fifo",
            QueuePolicyName::Wspt => "wspt",
            QueuePolicyName::CriticalPath => "critical_path",
            QueuePolicyName::Pack => "pack",
            QueuePolicyName::Hybrid => "hybrid",
        }
    }
}

impl fmt::Display for QueuePolicyName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QueuePolicyName {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        QueuePolicyName::ALL
            .into_iter()
            .find(|name| name.as_str() == s.trim())
            .ok_or_else(|| {
                format!("unknown queue policy `{s}` (fifo, wspt, critical_path, pack or hybrid)")
            })
    }
}

/// `[queue] backfill`: may a ticket start ahead of others that cannot?
///
/// In TOML it is `true` (conservative), `false` (off) or one of the strings
/// `off`, `conservative` and `easy`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BackfillMode {
    /// Never: a ticket waits for every unheld ticket ahead of it.
    Off,
    /// Only when it still fits after reserving every unheld ticket ahead.
    #[default]
    Conservative,
    /// When it finishes before the head's reservation (EASY backfill).
    Easy,
}

impl BackfillMode {
    /// Every mode, in declaration order.
    pub const ALL: [BackfillMode; 3] = [
        BackfillMode::Off,
        BackfillMode::Conservative,
        BackfillMode::Easy,
    ];

    /// The snake_case name.
    pub fn as_str(self) -> &'static str {
        match self {
            BackfillMode::Off => "off",
            BackfillMode::Conservative => "conservative",
            BackfillMode::Easy => "easy",
        }
    }

    /// `true` is conservative, `false` off.
    pub fn from_bool(on: bool) -> Self {
        if on {
            BackfillMode::Conservative
        } else {
            BackfillMode::Off
        }
    }

    /// Whether any backfill is allowed.
    pub fn is_on(self) -> bool {
        self != BackfillMode::Off
    }
}

impl fmt::Display for BackfillMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BackfillMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        BackfillMode::ALL
            .into_iter()
            .find(|mode| mode.as_str() == s.trim())
            .ok_or_else(|| format!("unknown backfill mode `{s}` (off, conservative or easy)"))
    }
}

impl<'de> Deserialize<'de> for BackfillMode {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl serde::de::Visitor<'_> for Visitor {
            type Value = BackfillMode;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("true, false, \"off\", \"conservative\" or \"easy\"")
            }

            fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(BackfillMode::from_bool(v))
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                v.parse().map_err(E::custom)
            }
        }
        d.deserialize_any(Visitor)
    }
}

// ── Projects and supersede keys ─────────────────────────────────────────

/// The prefix of a project that names a repository without a remote.
pub const LOCAL_PROJECT_PREFIX: &str = "local:";

/// One project name for every spelling of a repository.
///
/// - `https://`, `ssh://` and scp-style (`git@host:owner/repo.git`) git URLs
///   become `host/owner/repo`: the scheme, `user@`, a port and `.git` go, and
///   the host is lowercased. `git@github.com:o/r.git`,
///   `https://github.com/o/r` and `ssh://git@github.com/o/r.git` are all
///   `github.com/o/r`.
/// - `local:<absolute path>` passes through unchanged; a bare absolute path
///   gets the prefix. For a repository without a remote the engine passes
///   the main worktree's path, so every worktree of one repository is one
///   project.
/// - Anything else (a name given with `--project`) is only trimmed.
pub fn normalize_project(s: &str) -> String {
    let s = s.trim();
    if s.starts_with(LOCAL_PROJECT_PREFIX) {
        return s.to_string();
    }
    if s.starts_with('/') || is_windows_path(s) {
        return format!("{LOCAL_PROJECT_PREFIX}{}", s.trim_end_matches(['/', '\\']));
    }
    if let Some((scheme, rest)) = s.split_once("://") {
        if scheme.eq_ignore_ascii_case("file") {
            let path = rest.trim_end_matches('/');
            let path = path.strip_suffix(".git").unwrap_or(path);
            return format!("{LOCAL_PROJECT_PREFIX}{path}");
        }
        let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
        return join_host_path(authority, path);
    }
    // scp-style: [user@]host:path, where the host has no slash.
    if let Some((authority, path)) = s.split_once(':')
        && !authority.is_empty()
        && !authority.contains('/')
        && !path.starts_with("//")
    {
        return join_host_path(authority, path);
    }
    s.to_string()
}

fn is_windows_path(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
}

fn join_host_path(authority: &str, path: &str) -> String {
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = match host.rsplit_once(':') {
        Some((h, port)) if port.chars().all(|c| c.is_ascii_digit()) => h,
        _ => host,
    };
    let path = path.trim_matches('/');
    let path = path.strip_suffix(".git").unwrap_or(path);
    let path = path.trim_end_matches('/');
    let host = host.to_ascii_lowercase();
    if path.is_empty() {
        host
    } else {
        format!("{host}/{path}")
    }
}

/// The supersede key of `workflow` in `project`: `<project>:<workflow>@<ref>`,
/// or `<project>:<workflow>` without a ref. The engine and blut-gha both
/// build keys with it.
pub fn supersede_key(project: &str, workflow: &str, ref_name: Option<&str>) -> String {
    match ref_name {
        Some(r) => format!("{project}:{workflow}@{r}"),
        None => format!("{project}:{workflow}"),
    }
}

// ── events.jsonl kinds ──────────────────────────────────────────────────

/// `events.jsonl` kind: a ticket was filed.
pub const EVENT_FILE: &str = "file";
/// `events.jsonl` kind: a ticket was withdrawn without being admitted.
pub const EVENT_WITHDRAW: &str = "withdraw";
/// `events.jsonl` kind: a ticket or lease was superseded.
pub const EVENT_SUPERSEDE: &str = "supersede";
/// `events.jsonl` kind: a backfilled node ran past the bound it was admitted
/// under.
pub const EVENT_BACKFILL_OVERRUN: &str = "backfill_overrun";
/// `events.jsonl` kind: a job named by `--after` failed.
pub const EVENT_AFTER_FAILED: &str = "after_failed";
/// `events.jsonl` kind: presence changed.
pub const EVENT_PRESENCE_STATE: &str = "presence_state";
/// `events.jsonl` kind: a node was frozen for presence.
pub const EVENT_PRESENCE_FREEZE: &str = "presence_freeze";
/// `events.jsonl` kind: a node frozen for presence was thawed.
pub const EVENT_PRESENCE_THAW: &str = "presence_thaw";
/// `events.jsonl` kind: presence wanted to freeze, and nothing could be.
pub const EVENT_PRESENCE_NO_VICTIM: &str = "presence_no_victim";
/// `events.jsonl` kind: a preemptible GPU node was asked to checkpoint and
/// exit because the profile in force takes its GPU (PT-GPU).
pub const EVENT_PRESENCE_PREEMPT: &str = "presence_preempt";

/// Every `events.jsonl` kind the scheduling track adds.
pub const SCHED_EVENT_KINDS: [&str; 10] = [
    EVENT_FILE,
    EVENT_WITHDRAW,
    EVENT_SUPERSEDE,
    EVENT_BACKFILL_OVERRUN,
    EVENT_AFTER_FAILED,
    EVENT_PRESENCE_STATE,
    EVENT_PRESENCE_FREEZE,
    EVENT_PRESENCE_THAW,
    EVENT_PRESENCE_NO_VICTIM,
    EVENT_PRESENCE_PREEMPT,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_modes_order_mildest_first_and_round_trip() {
        use ReleaseMode::{Graceful, NextCheckpoint, Now};
        assert!(NextCheckpoint < Graceful && Graceful < Now);
        assert_eq!(ReleaseMode::default(), Graceful);
        for mode in ReleaseMode::ALL {
            assert_eq!(mode.as_str().parse::<ReleaseMode>(), Ok(mode));
            assert_eq!(
                serde_json::to_value(mode).unwrap(),
                serde_json::json!(mode.as_str())
            );
        }
        assert_eq!(NextCheckpoint.as_str(), "next-checkpoint");
        assert!("later".parse::<ReleaseMode>().is_err());
        // A ticket without drain says nothing about it.
        assert_eq!(
            serde_json::to_string(&TicketMeta::new().with_drain(false)).unwrap(),
            "{}"
        );
        assert_eq!(
            serde_json::to_value(TicketMeta::new().with_drain(true)).unwrap()["drain"],
            true
        );
    }

    #[test]
    fn empty_ticket_meta_is_empty_json() {
        assert_eq!(serde_json::to_string(&TicketMeta::new()).unwrap(), "{}");
        let back: TicketMeta = serde_json::from_str("{}").unwrap();
        assert!(back.is_empty());
    }

    #[test]
    fn ticket_meta_round_trips() {
        let meta = TicketMeta::new()
            .with_project("github.com/o/r")
            .with_priority(-3)
            .unwrap()
            .with_supersede(SupersedeTag::new("k", 3).with_ref_name("refs/heads/x"))
            .with_freezable(true)
            .with_after(vec!["J".into()]);
        let json = serde_json::to_string(&meta).unwrap();
        assert_eq!(
            json,
            r#"{"project":"github.com/o/r","priority":-3,"supersede":{"key":"k","generation":3,"ref_name":"refs/heads/x"},"freezable":true,"after":["J"]}"#
        );
        assert_eq!(serde_json::from_str::<TicketMeta>(&json).unwrap(), meta);
    }

    #[test]
    fn priority_outside_the_range_is_refused() {
        assert!(TicketMeta::new().with_priority(8).is_ok());
        assert!(TicketMeta::new().with_priority(-8).is_ok());
        for bad in [9i8, -9, i8::MAX, i8::MIN] {
            let err = TicketMeta::new().with_priority(bad).unwrap_err();
            assert!(err.contains("-8..=8"), "{err}");
        }
        for bad in ["9", "-9", "300"] {
            let err = serde_json::from_str::<TicketMeta>(&format!(r#"{{"priority":{bad}}}"#))
                .unwrap_err()
                .to_string();
            assert!(err.contains("-8..=8"), "{bad}: {err}");
        }
    }

    #[test]
    fn names_parse_and_list_the_choices() {
        for name in QueuePolicyName::ALL {
            assert_eq!(name.as_str().parse::<QueuePolicyName>(), Ok(name));
            let json = serde_json::to_string(&name).unwrap();
            assert_eq!(json, format!("\"{name}\""));
        }
        let err = "lifo".parse::<QueuePolicyName>().unwrap_err();
        for name in QueuePolicyName::ALL {
            assert!(err.contains(name.as_str()), "{err}");
        }
        for state in PresenceState::ALL {
            assert_eq!(state.to_string().parse::<PresenceState>(), Ok(state));
        }
        assert!("asleep".parse::<PresenceState>().is_err());
    }

    #[test]
    fn backfill_accepts_bools_and_names() {
        let parse = |s: &str| serde_json::from_str::<BackfillMode>(s);
        assert_eq!(parse("true").unwrap(), BackfillMode::Conservative);
        assert_eq!(parse("false").unwrap(), BackfillMode::Off);
        assert_eq!(parse("\"easy\"").unwrap(), BackfillMode::Easy);
        assert_eq!(parse("\"off\"").unwrap(), BackfillMode::Off);
        assert!(parse("1").is_err());
        assert!(parse("\"aggressive\"").is_err());
        assert_eq!(
            serde_json::to_string(&BackfillMode::Conservative).unwrap(),
            "\"conservative\""
        );
    }

    #[test]
    fn cancel_origin_is_tagged() {
        let json = serde_json::to_string(&CancelOrigin::user("me@box")).unwrap();
        assert_eq!(json, r#"{"origin":"user","by":"me@box"}"#);
        let cascade: CancelOrigin =
            serde_json::from_str(r#"{"origin":"cascade","parent_job":"p"}"#).unwrap();
        assert_eq!(cascade, CancelOrigin::cascade("p"));
        assert!(serde_json::from_str::<CancelOrigin>(r#"{"origin":"signal"}"#).is_err());
    }

    #[test]
    fn one_repository_is_one_project() {
        for spelling in [
            "https://github.com/o/r",
            "https://github.com/o/r.git",
            "https://token@github.com/o/r.git/",
            "ssh://git@github.com/o/r.git",
            "ssh://git@GitHub.com:22/o/r",
            "git@github.com:o/r.git",
            "github.com:o/r",
        ] {
            assert_eq!(normalize_project(spelling), "github.com/o/r", "{spelling}");
        }
        assert_eq!(normalize_project("local:/srv/x/code"), "local:/srv/x/code");
        assert_eq!(normalize_project("/srv/x/code/"), "local:/srv/x/code");
        assert_eq!(
            normalize_project("file:///srv/git/r.git"),
            "local:/srv/git/r"
        );
        assert_eq!(normalize_project(" my-project "), "my-project");
        assert_ne!(
            normalize_project("local:/a/code"),
            normalize_project("local:/b/code")
        );
    }

    #[test]
    fn supersede_keys_differ_per_ref() {
        let a = supersede_key("github.com/o/r", "ci", Some("refs/heads/a"));
        let b = supersede_key("github.com/o/r", "ci", Some("refs/heads/b"));
        assert_ne!(a, b);
        assert_eq!(a, "github.com/o/r:ci@refs/heads/a");
        assert_eq!(supersede_key("p", "w", None), "p:w");
    }

    #[test]
    fn event_kinds_are_distinct() {
        let mut kinds = SCHED_EVENT_KINDS.to_vec();
        kinds.sort_unstable();
        kinds.dedup();
        assert_eq!(kinds.len(), SCHED_EVENT_KINDS.len());
    }
}
