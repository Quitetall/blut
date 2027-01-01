// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What the Computer page reads from the CLI and what it asks the CLI to do
//! (docs/GUI.md, "The Computer page"). Pure: no I/O, no store.
//!
//! The CLI's JSON is untrusted text. It is parsed into the types below and
//! served only as they serialize it: a field blut-web does not know is
//! dropped, a string is bounded ([`MAX_TEXT`]), a list is bounded
//! ([`MAX_JOBS`], [`MAX_LIST`]), a job id must be a job id, and a state or a
//! release mode blut-web does not know reads `other`. Anything else that does
//! not fit refuses the whole answer ([`Unreadable`]).
//!
//! A change is a typed request ([`ChangeRequest`]) that maps to exactly one
//! argv ([`ChangeRequest::argv`]); nothing the client sends reaches the argv
//! as text.

use std::collections::BTreeMap;
use std::ffi::OsString;

use blut_types::cloud::Template;
use serde::{Deserialize, Deserializer, Serialize};

/// The schemas `blut host presence show --json` prints. `blut.presence/v2`
/// is the name the GPU handoff contract gives a v2; the engine kept
/// `blut.presence-show/v1` and added fields.
pub const SHOW_SCHEMAS: &[&str] = &[
    "blut.presence-show/v1",
    "blut.presence-show/v2",
    "blut.presence/v2",
];

/// `blut host presence set --json`.
pub const SET_SCHEMA: &str = "blut.presence-set-result/v1";

/// `blut host presence clear --json`.
pub const CLEAR_SCHEMA: &str = "blut.presence-clear-result/v1";

/// The longest string kept from the CLI, in characters.
pub const MAX_TEXT: usize = 2048;

/// The most GPU jobs one answer may list.
pub const MAX_JOBS: usize = 256;

/// The most entries of any other list or map in an answer.
pub const MAX_LIST: usize = 64;

/// The shortest override the page sets, in seconds.
pub const MIN_FOR_SECS: u64 = 60;

/// The longest: an override always ends within 24 hours, as the CLI
/// requires.
pub const MAX_FOR_SECS: u64 = 24 * 3600;

/// Why an answer of the CLI was not used. The text is fixed (a
/// [`Template`]): nothing of the answer is in it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unreadable(pub Template);

impl std::fmt::Display for Unreadable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.as_str())
    }
}

/// A string of the CLI's, at most [`MAX_TEXT`] characters. The page shows it
/// as text, never as markup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Text(String);

impl Text {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for Text {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        if s.chars().count() > MAX_TEXT {
            return Err(serde::de::Error::custom("a string is too long"));
        }
        Ok(Self(s))
    }
}

/// A job id: what a job directory is named. The export boundary judges it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct JobId(String);

impl JobId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Whether `s` can be a job id: the engine's own (`YYYYMMDD-HHMMSS-N…`) or
/// one a launch preset, which names one directory (no separator, not `.` or
/// `..`). Read here as ASCII letters, digits and `-_.:@+=`, at most 128,
/// not starting with `-`; anything else, markup included, refuses the view.
pub fn is_job_id(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 128
        && !s.starts_with('-')
        && s != "."
        && s != ".."
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.:@+=".contains(c))
}

impl<'de> Deserialize<'de> for JobId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        if !is_job_id(&s) {
            return Err(serde::de::Error::custom("not a job id"));
        }
        Ok(Self(s))
    }
}

/// A list of at most `N` items.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Bounded<T, const N: usize>(pub Vec<T>);

impl<T, const N: usize> Default for Bounded<T, N> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for Bounded<T, N> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Seq<T, const N: usize>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>, const N: usize> serde::de::Visitor<'de> for Seq<T, N> {
            type Value = Vec<T>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a list of at most {N} items")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Vec<T>, A::Error> {
                let mut out = Vec::new();
                while let Some(item) = seq.next_element()? {
                    if out.len() == N {
                        return Err(serde::de::Error::custom("a list is too long"));
                    }
                    out.push(item);
                }
                Ok(out)
            }
        }
        d.deserialize_seq(Seq::<T, N>(std::marker::PhantomData))
            .map(Self)
    }
}

/// A key of a caps map: lower-case letters, digits and `_`, at most 64.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct Key(String);

impl Key {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for Key {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        let ok = !s.is_empty()
            && s.len() <= 64
            && s.chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
        if !ok {
            return Err(serde::de::Error::custom("not a caps key"));
        }
        Ok(Self(s))
    }
}

/// A map of at most [`MAX_LIST`] entries.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Map<V>(pub BTreeMap<Key, V>);

impl<V> Default for Map<V> {
    fn default() -> Self {
        Self(BTreeMap::new())
    }
}

impl<'de, V: Deserialize<'de>> Deserialize<'de> for Map<V> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Entries<V>(std::marker::PhantomData<V>);
        impl<'de, V: Deserialize<'de>> serde::de::Visitor<'de> for Entries<V> {
            type Value = BTreeMap<Key, V>;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a map of at most {MAX_LIST} entries")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((k, v)) = map.next_entry()? {
                    if out.len() == MAX_LIST {
                        return Err(serde::de::Error::custom("a map is too long"));
                    }
                    out.insert(k, v);
                }
                Ok(out)
            }
        }
        d.deserialize_map(Entries::<V>(std::marker::PhantomData))
            .map(Self)
    }
}

/// A finite number.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Num(f64);

impl Num {
    pub fn get(self) -> f64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for Num {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let n = f64::deserialize(d)?;
        if !n.is_finite() {
            return Err(serde::de::Error::custom("not a finite number"));
        }
        Ok(Self(n))
    }
}

/// One value of the caps applied, which the page shows as `key value`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Scalar {
    Null,
    Bool(bool),
    Num(Num),
    Text(Text),
    List(Bounded<Text, MAX_LIST>),
}

/// A value of the caps map: a scalar, or one more level of `key value`
/// (a class's own caps).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CapValue {
    Scalar(Scalar),
    Map(Map<Scalar>),
}

/// The values a string enum of the CLI's may take, one of which reads every
/// value blut-web does not know: a newer engine's state is shown as `other`,
/// never as its text.
macro_rules! string_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident = [$($text:literal),+]),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum $name {
            $($(#[$vmeta])* $variant,)+
            /// A value blut-web does not know.
            Other,
        }

        impl $name {
            /// The name it is served as.
            pub fn as_str(self) -> &'static str {
                match self {
                    $($name::$variant => string_enum!(@first $($text),+),)+
                    $name::Other => "other",
                }
            }

            fn parse(s: &str) -> Self {
                match s {
                    $($($text)|+ => $name::$variant,)+
                    _ => $name::Other,
                }
            }
        }

        impl Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_str(self.as_str())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let s = String::deserialize(d)?;
                Ok(Self::parse(&s))
            }
        }
    };
    (@first $first:literal $(, $rest:literal)*) => { $first };
}

string_enum! {
    /// Whether someone uses the machine.
    Presence {
        Present = ["present"],
        Away = ["away"],
        Unknown = ["unknown"],
    }
}

string_enum! {
    /// Where a GPU job is in a handoff (the GPU handoff contract).
    GpuJobState {
        Running = ["running"],
        Draining = ["draining"],
        Stopping = ["stopping"],
        WaitingForGpu = ["waiting_for_gpu", "waiting-for-gpu"],
        Resuming = ["resuming"],
    }
}

string_enum! {
    /// How a GPU job gives the GPU up, mildest first.
    Release {
        NextCheckpoint = ["next-checkpoint", "next_checkpoint"],
        Graceful = ["graceful"],
        Now = ["now"],
    }
}

/// The release mode in force: `{mode, source}` (the GPU-release engine,
/// docs/PARTICIPATION.md P12) or the mode alone. Served as `{mode, source}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(from = "InForceWire")]
pub struct InForce {
    pub mode: Release,
    /// Where the mode came from: the override, a trigger, the profile or
    /// the config.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<Text>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum InForceWire {
    Mode(Release),
    Full {
        mode: Release,
        #[serde(default)]
        source: Option<Text>,
    },
}

impl From<InForceWire> for InForce {
    fn from(wire: InForceWire) -> Self {
        match wire {
            InForceWire::Mode(mode) => Self { mode, source: None },
            InForceWire::Full { mode, source } => Self { mode, source },
        }
    }
}

/// The override in force, as a whole.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverrideView {
    pub state: Presence,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since_unix_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until_unix_ms: Option<u64>,
    /// The account that set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub by: Option<Text>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<Text>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<Release>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<Text>,
}

/// The rule that chose the profile in force and why (docs/PARTICIPATION.md
/// P16): `override`, `window`, `mode`, `trigger` or `detection`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleView {
    pub by: Text,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<Text>,
    /// `auto`, `responsive` or `background`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<Text>,
    /// `set` (live) or `broker.toml`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode_source: Option<Text>,
    /// Nothing new of the profile's classes starts.
    #[serde(default)]
    pub paused: bool,
    /// The time window in force, by name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<Text>,
}

/// One profile of the config: its name, whether it caps the GPU, a summary
/// of its caps, and the release it asks for.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileView {
    pub name: Text,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caps_gpu: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<Text>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<Release>,
}

/// The last checkpoint-status record of a job (`blut.checkpoint-status/v1`):
/// numbers only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    #[serde(default)]
    pub step: Option<u64>,
    #[serde(default)]
    pub last_checkpoint_step: Option<u64>,
    #[serde(default)]
    pub last_checkpoint_unix_ms: Option<u64>,
    #[serde(default)]
    pub next_checkpoint_step: Option<u64>,
    #[serde(default)]
    pub next_checkpoint_eta_unix_ms: Option<u64>,
    #[serde(default)]
    pub updated_unix_ms: Option<u64>,
}

/// Which node of a job holds the GPU: its index or its name.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Node {
    Index(u64),
    Name(Text),
}

/// The GPUs a lease holds: a count, or the device indexes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Gpus {
    Count(u64),
    Devices(Bounded<u64, MAX_LIST>),
}

/// One local GPU lease.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuJob {
    pub job: JobId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<Node>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<Gpus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<Text>,
    #[serde(default)]
    pub preemptible: bool,
    #[serde(default)]
    pub drain: bool,
    pub state: GpuJobState,
    #[serde(default)]
    pub release: Option<Release>,
    #[serde(default)]
    pub release_requested_unix_ms: Option<u64>,
    /// The mode asked, when the job got another; `release_fallback` says why.
    #[serde(default)]
    pub release_asked: Option<Release>,
    #[serde(default)]
    pub release_fallback: Option<Text>,
    /// When the release becomes stronger by itself (a drain at
    /// `drain_max_secs`, a graceful stop at the end of its grace).
    #[serde(default)]
    pub release_deadline_unix_ms: Option<u64>,
    #[serde(default)]
    pub checkpoint: Option<Checkpoint>,
    #[serde(default)]
    pub lose_if_now_secs: Option<u64>,
    #[serde(default)]
    pub next_checkpoint_in_secs: Option<i64>,
}

/// The trigger in force.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trigger {
    pub trigger: Text,
    pub profile: Text,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since_unix_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<Text>,
}

/// The schema an answer names: one blut-web reads.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct ShowSchema(String);

impl ShowSchema {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for ShowSchema {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        if !SHOW_SCHEMAS.contains(&s.as_str()) {
            return Err(serde::de::Error::custom(
                "not a presence schema blut-web reads",
            ));
        }
        Ok(Self(s))
    }
}

/// `blut host presence show --json`, as the Computer page serves it. Every
/// field but `schema` and `configured` is absent when presence is off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PresenceView {
    pub schema: ShowSchema,
    pub configured: bool,
    /// When blut-web read it, by this host's clock: the page counts "12 min
    /// ago" from here, not from the browser's clock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now_unix_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<Presence>,
    /// `live`, `override` or `seam`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Text>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since_unix_ms: Option<u64>,
    /// The profile in force.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<Text>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub why: Option<Text>,
    // Not `frozen`: the CLI's host-wide count of frozen nodes counts jobs
    // the export boundary withholds (D7). Unknown fields are dropped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub override_until_unix_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<Trigger>,
    /// Which rule chose the profile, and why (P16).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule: Option<RuleView>,
    #[serde(rename = "override", default, skip_serializing_if = "Option::is_none")]
    pub overridden: Option<OverrideView>,
    /// The release mode in force when nothing else names one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release: Option<InForce>,
    #[serde(default)]
    pub profiles: Bounded<ProfileView, MAX_LIST>,
    /// How long a drain may wait for its checkpoint before it is asked to
    /// stop, and how long a graceful stop may take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drain_max_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preempt_grace_secs: Option<u64>,
    /// The caps applied now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caps: Option<Map<CapValue>>,
    #[serde(default)]
    pub gpu_jobs: Bounded<GpuJob, MAX_JOBS>,
}

/// The answer of `set` or `clear`, as blut-web relays it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Changed {
    pub ok: bool,
    pub action: Action,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<Presence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub until_unix_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub release: Option<Release>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cleared: Option<bool>,
}

#[derive(Deserialize)]
struct SetResult {
    schema: String,
    state: Presence,
    #[serde(default)]
    until_unix_ms: Option<u64>,
    #[serde(default)]
    release: Option<Release>,
}

#[derive(Deserialize)]
struct ClearResult {
    schema: String,
    cleared: bool,
}

/// The one JSON object of `stdout`, or why not.
fn one_object(stdout: &[u8]) -> Result<&str, Unreadable> {
    let text = std::str::from_utf8(stdout)
        .map_err(|_| Unreadable(blut_types::template!("the CLI's answer is not UTF-8")))?;
    let text = text.trim();
    if text.is_empty() {
        return Err(Unreadable(blut_types::template!("the CLI printed nothing")));
    }
    if !text.starts_with('{') {
        return Err(Unreadable(blut_types::template!(
            "the CLI's answer is not a JSON object"
        )));
    }
    Ok(text)
}

/// The view `blut host presence show --json` printed on `stdout`.
pub fn parse_show(stdout: &[u8]) -> Result<PresenceView, Unreadable> {
    let text = one_object(stdout)?;
    let mut view: PresenceView = serde_json::from_str(text).map_err(|_| {
        Unreadable(blut_types::template!(
            "the CLI's presence answer is not one blut-web reads"
        ))
    })?;
    // Set by blut-web, never taken from the CLI.
    view.now_unix_ms = None;
    Ok(view)
}

/// What `set` or `clear` printed on `stdout`, for `request`.
pub fn parse_changed(request: &ChangeRequest, stdout: &[u8]) -> Result<Changed, Unreadable> {
    let text = one_object(stdout)?;
    let wrong = Unreadable(blut_types::template!(
        "the CLI's answer to the change is not one blut-web reads"
    ));
    match request.action {
        Action::Automatic => {
            let r: ClearResult = serde_json::from_str(text).map_err(|_| wrong.clone())?;
            if r.schema != CLEAR_SCHEMA {
                return Err(wrong);
            }
            Ok(Changed {
                ok: true,
                action: request.action,
                state: None,
                until_unix_ms: None,
                release: None,
                cleared: Some(r.cleared),
            })
        }
        Action::Take | Action::GiveBack => {
            let r: SetResult = serde_json::from_str(text).map_err(|_| wrong.clone())?;
            if r.schema != SET_SCHEMA {
                return Err(wrong);
            }
            Ok(Changed {
                ok: true,
                action: request.action,
                state: Some(r.state),
                until_unix_ms: r.until_unix_ms,
                release: r.release.or(request.release),
                cleared: None,
            })
        }
    }
}

/// What the page asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Action {
    /// The GPU is mine: `set present --for DUR --release MODE`.
    Take,
    /// The GPU goes back to training: `set away --for DUR`.
    GiveBack,
    /// Let BLUT decide again: `clear`.
    Automatic,
}

impl Action {
    pub fn as_str(self) -> &'static str {
        match self {
            Action::Take => "take",
            Action::GiveBack => "give-back",
            Action::Automatic => "automatic",
        }
    }
}

/// The body of `POST /api/host/presence`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChangeRequest {
    pub action: Action,
    /// For `take`: `next-checkpoint`, `graceful` or `now`.
    #[serde(default)]
    pub release: Option<Release>,
    /// For `take` and `give-back`: for how long, in whole seconds, from
    /// [`MIN_FOR_SECS`] to [`MAX_FOR_SECS`].
    #[serde(default)]
    pub for_secs: Option<u64>,
}

/// Why a [`ChangeRequest`] was refused (400). The text is fixed (a
/// [`Template`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadRequest(pub Template);

impl ChangeRequest {
    /// The CLI arguments for this request (after the program), or why it
    /// is refused. `reason` goes to `--reason` as one argument.
    pub fn argv(&self, reason: &str) -> Result<Vec<OsString>, BadRequest> {
        let duration = |for_secs: Option<u64>| match for_secs {
            Some(s) if (MIN_FOR_SECS..=MAX_FOR_SECS).contains(&s) => Ok(format!("{s}s")),
            Some(_) => Err(BadRequest(blut_types::template!(
                "for_secs must be a whole number of seconds from 60 to 86400 (24 hours)"
            ))),
            None => Err(BadRequest(blut_types::template!(
                "say for how long: for_secs"
            ))),
        };
        let mut argv: Vec<String> = vec!["host".into(), "presence".into()];
        match self.action {
            Action::Take => {
                let release = match self.release {
                    Some(Release::Other) => {
                        return Err(BadRequest(blut_types::template!(
                            "release is next-checkpoint, graceful or now"
                        )));
                    }
                    Some(r) => r,
                    None => return Err(BadRequest(blut_types::template!("say how: release"))),
                };
                argv.extend([
                    "set".into(),
                    "present".into(),
                    "--for".into(),
                    duration(self.for_secs)?,
                    "--release".into(),
                    release.as_str().into(),
                ]);
            }
            Action::GiveBack => {
                if self.release.is_some() {
                    return Err(BadRequest(blut_types::template!(
                        "give-back takes no release"
                    )));
                }
                argv.extend([
                    "set".into(),
                    "away".into(),
                    "--for".into(),
                    duration(self.for_secs)?,
                ]);
            }
            Action::Automatic => {
                if self.release.is_some() || self.for_secs.is_some() {
                    return Err(BadRequest(blut_types::template!(
                        "automatic takes no release and no for_secs"
                    )));
                }
                argv.extend(["clear".into(), "--json".into()]);
                return Ok(argv.into_iter().map(OsString::from).collect());
            }
        }
        argv.extend(["--reason".into(), reason.to_string(), "--json".into()]);
        Ok(argv.into_iter().map(OsString::from).collect())
    }
}

/// JSON text with `<`, `>` and `&` written as escapes, so no answer reads as
/// markup to anything that sniffs it. JSON allows those characters only in
/// strings, where the escapes mean the same.
pub fn markup_safe(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    for c in json.chars() {
        match c {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(json: serde_json::Value) -> Result<ChangeRequest, serde_json::Error> {
        serde_json::from_value(json)
    }

    fn args(r: &ChangeRequest) -> Vec<String> {
        r.argv("from the Computer page")
            .unwrap()
            .into_iter()
            .map(|a| a.into_string().unwrap())
            .collect()
    }

    #[test]
    fn each_action_has_one_argv() {
        let take = req(serde_json::json!({
            "action": "take", "release": "next-checkpoint", "for_secs": 10800
        }))
        .unwrap();
        assert_eq!(
            args(&take),
            [
                "host",
                "presence",
                "set",
                "present",
                "--for",
                "10800s",
                "--release",
                "next-checkpoint",
                "--reason",
                "from the Computer page",
                "--json"
            ]
        );
        let now =
            req(serde_json::json!({"action": "take", "release": "now", "for_secs": 3600})).unwrap();
        assert_eq!(args(&now)[5..8], ["3600s", "--release", "now"]);
        let back = req(serde_json::json!({"action": "give-back", "for_secs": 28800})).unwrap();
        assert_eq!(
            args(&back),
            [
                "host",
                "presence",
                "set",
                "away",
                "--for",
                "28800s",
                "--reason",
                "from the Computer page",
                "--json"
            ]
        );
        let auto = req(serde_json::json!({"action": "automatic"})).unwrap();
        assert_eq!(args(&auto), ["host", "presence", "clear", "--json"]);
    }

    #[test]
    fn bad_requests_are_refused() {
        for bad in [
            serde_json::json!({"action": "take", "release": "now", "for_secs": 59}),
            serde_json::json!({"action": "take", "release": "now", "for_secs": 86401}),
            serde_json::json!({"action": "take", "release": "now"}),
            serde_json::json!({"action": "take", "for_secs": 3600}),
            serde_json::json!({"action": "take", "release": "soon", "for_secs": 3600}),
            serde_json::json!({"action": "give-back"}),
            serde_json::json!({"action": "give-back", "release": "now", "for_secs": 3600}),
            serde_json::json!({"action": "automatic", "for_secs": 3600}),
        ] {
            let r = req(bad.clone()).unwrap();
            assert!(r.argv("x").is_err(), "{bad}");
        }
        for bad in [
            serde_json::json!({"action": "reboot"}),
            serde_json::json!({"action": "take", "release": "now", "for_secs": "1h"}),
            serde_json::json!({"action": "take", "release": "now", "for_secs": -5}),
            serde_json::json!({"action": "take", "release": "now", "for_secs": 3600.5}),
            serde_json::json!({"action": "automatic", "reason": "<b>x</b>"}),
            serde_json::json!({"action": "take", "profile": "--force"}),
        ] {
            assert!(req(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_view_keeps_what_it_knows_and_bounds_the_rest() {
        let text = serde_json::json!({
            "schema": "blut.presence-show/v1",
            "configured": true,
            "now_unix_ms": 1,
            "state": "present",
            "source": "override",
            "why": "<script>alert(1)</script>",
            "override_until_unix_ms": 99,
            "secret_new_field": "dropped",
            "caps": {"classes": ["batch"], "gpu": 0, "cpu": 4.5, "batch": {"gpu": 0}},
            "gpu_jobs": [{
                "job": "20261223-010203-000000001",
                "node": "train",
                "gpus": [0],
                "state": "hibernating",
                "release": "next_checkpoint",
                "checkpoint": {"step": 5, "last_checkpoint_unix_ms": 7, "junk": "x"},
                "lose_if_now_secs": 720
            }]
        })
        .to_string();
        let view = parse_show(text.as_bytes()).unwrap();
        assert_eq!(
            view.now_unix_ms, None,
            "blut-web sets the clock, not the CLI"
        );
        assert_eq!(view.gpu_jobs.0[0].state, GpuJobState::Other);
        assert_eq!(view.gpu_jobs.0[0].release, Some(Release::NextCheckpoint));
        let back = serde_json::to_string(&view).unwrap();
        assert!(!back.contains("secret_new_field") && !back.contains("junk"));
        assert!(back.contains("\"state\":\"other\""), "{back}");
        assert!(back.contains("\"release\":\"next-checkpoint\""), "{back}");
        let safe = markup_safe(&back);
        assert!(!safe.contains('<') && !safe.contains('>'));
        let again: serde_json::Value = serde_json::from_str(&safe).unwrap();
        assert_eq!(again["why"], "<script>alert(1)</script>");
    }

    /// The view the GPU-release engine prints (docs/PARTICIPATION.md P12):
    /// the release in force with its source, the override as a whole, the
    /// profiles with their summaries, the drain and grace limits, and each
    /// job's fallback and deadline. A v1 answer's bare release still reads.
    #[test]
    fn the_engines_p12_view_reads() {
        let text = serde_json::json!({
            "schema": "blut.presence-show/v1",
            "configured": true,
            "state": "present",
            "source": "override",
            "profile": "present",
            "why": "override by brian: games",
            "frozen": 2,
            "override_until_unix_ms": 99,
            "override": {"state": "present", "since_unix_ms": 1, "until_unix_ms": 99,
                         "by": "brian", "release": "now", "reason": "games",
                         "profile": "game"},
            "release": {"mode": "next-checkpoint", "source": "override"},
            "profiles": [
                {"name": "present", "caps_gpu": true, "summary": "batch, ci: gpu 0",
                 "release": "graceful"},
                {"name": "away", "caps_gpu": false, "summary": "no caps"}
            ],
            "drain_max_secs": 1800,
            "preempt_grace_secs": 30,
            "participation": {"anything": [1, 2, {"x": "y"}]},
            "gpu_jobs": [{
                "job": "20261223-010203-000000001", "node": 0, "gpus": 1,
                "class": "batch", "preemptible": true, "drain": false,
                "state": "stopping", "release": "graceful",
                "release_requested_unix_ms": 5, "release_asked": "next-checkpoint",
                "release_fallback": "the command cannot drain",
                "release_deadline_unix_ms": 35,
                "checkpoint": {"schema": "blut.checkpoint-status/v1", "step": 9},
                "lose_if_now_secs": 60, "next_checkpoint_in_secs": null
            }]
        })
        .to_string();
        let view = parse_show(text.as_bytes()).unwrap();
        let back: serde_json::Value = serde_json::to_value(&view).unwrap();
        assert_eq!(
            back["release"],
            serde_json::json!({"mode": "next-checkpoint", "source": "override"})
        );
        assert_eq!(back["override"]["by"], "brian");
        assert_eq!(back["override"]["release"], "now");
        assert_eq!(back["override"]["until_unix_ms"], 99);
        assert_eq!(back["profiles"][0]["summary"], "batch, ci: gpu 0");
        assert_eq!(back["drain_max_secs"], 1800);
        assert_eq!(back["preempt_grace_secs"], 30);
        let job = &back["gpu_jobs"][0];
        assert_eq!(job["release_asked"], "next-checkpoint");
        assert_eq!(job["release_fallback"], "the command cannot drain");
        assert_eq!(job["release_deadline_unix_ms"], 35);
        assert!(back.get("participation").is_none() && back.get("frozen").is_none());
        // A preset job id with a dot and a colon reads; separators do not.
        for (id, ok) in [
            ("run.v2:a@b+1", true),
            ("..", false),
            ("a/b", false),
            ("a\\b", false),
            ("<b>", false),
            ("a b", false),
        ] {
            assert_eq!(is_job_id(id), ok, "{id}");
        }
        // The 0.4 form: the mode alone.
        let old = serde_json::json!({
            "schema": "blut.presence-show/v1", "configured": true, "release": "now"
        })
        .to_string();
        let back = serde_json::to_value(parse_show(old.as_bytes()).unwrap()).unwrap();
        assert_eq!(back["release"], serde_json::json!({"mode": "now"}));
    }

    #[test]
    fn unreadable_answers_are_refused_whole() {
        let long = "x".repeat(MAX_TEXT + 1);
        let many: Vec<serde_json::Value> = (0..=MAX_JOBS)
            .map(|i| serde_json::json!({"job": format!("j{i}"), "state": "running"}))
            .collect();
        for bad in [
            String::new(),
            "not json".into(),
            "[1,2]".into(),
            "{\"schema\":\"blut.other/v1\",\"configured\":true}".into(),
            serde_json::json!({"schema": "blut.presence-show/v1", "configured": true, "why": long})
                .to_string(),
            serde_json::json!({"schema": "blut.presence-show/v1", "configured": true,
                "gpu_jobs": [{"job": "../etc", "state": "running"}]})
            .to_string(),
            serde_json::json!({"schema": "blut.presence-show/v1", "configured": true,
                "gpu_jobs": many})
            .to_string(),
            serde_json::json!({"schema": "blut.presence-show/v1", "configured": true,
                "caps": {"Bad Key": 1}})
            .to_string(),
        ] {
            assert!(parse_show(bad.as_bytes()).is_err(), "{bad:.200}");
        }
        assert!(parse_show(&[0xff, b'{']).is_err());
    }
}
