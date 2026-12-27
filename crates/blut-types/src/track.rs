// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The metric, parameter and summary lines a trainer prints, as wasm-safe
//! types (CONTRACT.md revision 1.2, §9 to §12).
//!
//! - [`classify_line`] reads one line of a trainer's output and says what it
//!   is: a control line (§1), one of the `BLUT_*` lines, a progress bar, or
//!   plain output. It never fails and never panics; a marked line it cannot
//!   read is [`TrainerLine::Malformed`].
//! - [`TrainerLine::to_track`] turns a classified line into the record the
//!   built-in tracker keeps, a [`TrackLine`], given what the engine knows about
//!   the node that printed it.
//!
//! Conventions: every type is `#[non_exhaustive]` and is built with a
//! constructor and `with_*` methods. An optional field is left out of the JSON
//! when unset, and a reader ignores fields it does not know.
//!
//! wasm32-safe: nothing here reads a clock, a file or the environment. The
//! caller passes the time.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

/// Version of a [`MetricPoint`], its `v`.
pub const TRACK_VERSION: u32 = 1;

/// The announcement line: `BLUT_CONTRACT 1`.
pub const CONTRACT_PREFIX: &str = "BLUT_CONTRACT ";
/// A control line (§1) marked as one, as the cookbooks print them.
pub const STATUS_PREFIX: &str = "BLUT_STATUS ";
/// Metric values at a point of the run (§2, §9).
pub const METRIC_PREFIX: &str = "BLUT_METRIC ";
/// The run's parameters, such as its config.
pub const PARAMS_PREFIX: &str = "BLUT_PARAMS ";
/// The run's headline values.
pub const SUMMARY_PREFIX: &str = "BLUT_SUMMARY ";
/// Join keys of the run: git sha, config fingerprint, checkpoints.
pub const IDENTITY_PREFIX: &str = "BLUT_IDENTITY ";
/// The trainer's report of an unhandled exception (ADR 0072 B3).
pub const ERROR_PREFIX: &str = "BLUT_ERROR ";

/// Every prefix of the wire, each with its trailing space.
pub const PREFIXES: &[&str] = &[
    CONTRACT_PREFIX,
    STATUS_PREFIX,
    METRIC_PREFIX,
    PARAMS_PREFIX,
    SUMMARY_PREFIX,
    IDENTITY_PREFIX,
    ERROR_PREFIX,
];

/// The kinds of a control line (CONTRACT.md §1). A JSON line without a prefix
/// is a control line only when its `kind` is one of these.
pub const STATUS_KINDS: &[&str] = &["step", "eval", "saved", "done", "failed", "heartbeat"];

/// Keys that say where a line is and not how it went. They are never metrics.
pub const COORDINATES: &[&str] = &["step", "epoch", "total"];

/// `1` when the engine reads the trainer's output and records these lines. A
/// trainer that sees it prints [`IDENTITY_PREFIX`] and [`SUMMARY_PREFIX`] lines
/// and does not write the run ledger itself.
pub const ENV_TRACK: &str = "BLUT_TRACK";
/// The index of the node in its plan.
pub const ENV_NODE_IDX: &str = "BLUT_NODE_IDX";
/// The name of the node's stage.
pub const ENV_STAGE_NAME: &str = "BLUT_STAGE_NAME";
/// The stage's directory for this attempt. What is left there is not an output.
pub const ENV_RUN_DIR: &str = "BLUT_RUN_DIR";

// ── values ──────────────────────────────────────────────────────────

/// A value that is not a finite number. On the wire it is the string `"nan"`,
/// `"inf"` or `"-inf"`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub enum NonFinite {
    /// Not a number.
    #[serde(rename = "nan")]
    Nan,
    /// Positive infinity.
    #[serde(rename = "inf")]
    Inf,
    /// Negative infinity.
    #[serde(rename = "-inf")]
    NegInf,
}

impl NonFinite {
    /// The string written on the wire.
    pub fn token(self) -> &'static str {
        match self {
            Self::Nan => "nan",
            Self::Inf => "inf",
            Self::NegInf => "-inf",
        }
    }

    /// Read a token. Besides [`token`](Self::token)'s three it takes `+inf`,
    /// `infinity`, `+infinity` and `-infinity`, in any case, so Python's `NaN`,
    /// `Infinity` and `-Infinity` read too. Surrounding spaces are ignored.
    pub fn parse(token: &str) -> Option<Self> {
        let t = token.trim();
        let is = |spellings: &[&str]| spellings.iter().any(|s| t.eq_ignore_ascii_case(s));
        if is(&["nan"]) {
            Some(Self::Nan)
        } else if is(&["inf", "+inf", "infinity", "+infinity"]) {
            Some(Self::Inf)
        } else if is(&["-inf", "-infinity"]) {
            Some(Self::NegInf)
        } else {
            None
        }
    }

    /// The kind of `x`, or `None` when `x` is finite.
    pub fn of(x: f64) -> Option<Self> {
        if x.is_nan() {
            Some(Self::Nan)
        } else if x == f64::INFINITY {
            Some(Self::Inf)
        } else if x == f64::NEG_INFINITY {
            Some(Self::NegInf)
        } else {
            None
        }
    }

    /// As a float.
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Nan => f64::NAN,
            Self::Inf => f64::INFINITY,
            Self::NegInf => f64::NEG_INFINITY,
        }
    }
}

/// One metric value: a number, or a [`NonFinite`] string.
///
/// A non-finite `Number` is written as its token, never as JSON `null`, and
/// reading takes every spelling [`NonFinite::parse`] knows.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, JsonSchema)]
#[serde(untagged)]
pub enum MetricValue {
    /// A number.
    Number(f64),
    /// Not a finite number.
    NonFinite(NonFinite),
}

impl MetricValue {
    /// `x`, as a [`NonFinite`] when it is not finite.
    pub fn new(x: f64) -> Self {
        NonFinite::of(x).map_or(Self::Number(x), Self::NonFinite)
    }

    /// A metric value of a JSON payload: a number, or a string
    /// [`NonFinite::parse`] knows. `None` for anything else, booleans
    /// included.
    pub fn from_json(value: &Value) -> Option<Self> {
        match value {
            Value::Number(n) => n.as_f64().map(Self::new),
            Value::String(s) => NonFinite::parse(s).map(Self::NonFinite),
            _ => None,
        }
    }

    /// As a float, non-finite ones included.
    pub fn as_f64(self) -> f64 {
        match self {
            Self::Number(x) => x,
            Self::NonFinite(t) => t.as_f64(),
        }
    }

    /// The value, when it is a finite number.
    pub fn finite(self) -> Option<f64> {
        Some(self.as_f64()).filter(|x| x.is_finite())
    }
}

impl Serialize for MetricValue {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match NonFinite::of(self.as_f64()) {
            None => serializer.serialize_f64(self.as_f64()),
            Some(token) => serializer.serialize_str(token.token()),
        }
    }
}

impl<'de> Deserialize<'de> for MetricValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Number(f64),
            Token(String),
        }
        match Raw::deserialize(deserializer)? {
            Raw::Number(x) => Ok(Self::new(x)),
            Raw::Token(s) => NonFinite::parse(&s).map(Self::NonFinite).ok_or_else(|| {
                serde::de::Error::custom(format!(
                    "expected a number or \"nan\", \"inf\" or \"-inf\", got {s:?}"
                ))
            }),
        }
    }
}

// ── the records ─────────────────────────────────────────────────────

/// Where a [`MetricPoint`] came from.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricSource {
    /// A control line (§1), such as a `step` line's loss.
    Status,
    /// A `BLUT_METRIC` line.
    Metric,
    /// Written by `blut_sdk.track` itself, when it runs without BLUT.
    Sdk,
    /// A progress bar.
    Tqdm,
}

/// Metric values at one point of a run: one line of `track/metrics.jsonl`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricPoint {
    /// Always [`TRACK_VERSION`].
    pub v: u32,
    /// Its place among the job's points: one more than the point before, and
    /// continued across a `plan resume`.
    pub seq: u64,
    /// When the engine read the line, in unix milliseconds.
    pub at_ms: u64,
    /// Which attempt of `plan resume` printed it, from 2. `None` for the first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempt: Option<u32>,
    /// The node that printed it.
    pub node_idx: u32,
    /// That node's stage.
    pub stage: String,
    /// The line's `step`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<i64>,
    /// The line's `epoch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub epoch: Option<i64>,
    /// The line's `total`: how many steps the run takes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<i64>,
    /// The line's `kind`, such as `epoch`, or a control line's kind. Named
    /// `event` because `kind` tags the [`TrackLine`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<String>,
    /// The line's `phase`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// Where it came from.
    pub source: MetricSource,
    /// The values, by metric name.
    pub values: BTreeMap<String, MetricValue>,
    /// Whether the line said it carries restricted data
    /// ([`crate::trust::line_marked_restricted`]; docs/EXPORT_BOUNDARY.md §9).
    /// Always written. No export draws from a record that is, nor from one
    /// without the field, which an engine wrote before it kept the mark
    /// (fail closed).
    #[serde(default = "unjudged")]
    pub restricted: bool,
}

impl MetricPoint {
    /// Point `seq`, read at `at_ms` from node `node_idx` of stage `stage`, with
    /// no coordinates and no values. It is restricted until
    /// [`with_restricted`](Self::with_restricted) says its line was not.
    pub fn new(
        seq: u64,
        at_ms: u64,
        node_idx: u32,
        stage: impl Into<String>,
        source: MetricSource,
    ) -> Self {
        Self {
            v: TRACK_VERSION,
            seq,
            at_ms,
            attempt: None,
            node_idx,
            stage: stage.into(),
            step: None,
            epoch: None,
            total: None,
            event: None,
            phase: None,
            source,
            values: BTreeMap::new(),
            restricted: true,
        }
    }
}

builders!(MetricPoint {
    with_attempt(attempt: Option<u32>),
    with_step(step: Option<i64>),
    with_epoch(epoch: Option<i64>),
    with_total(total: Option<i64>),
    with_event(event: Option<String>),
    with_phase(phase: Option<String>),
    with_values(values: BTreeMap<String, MetricValue>),
    with_restricted(restricted: bool),
});

/// Who recorded a [`ParamRecord`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ParamOrigin {
    /// The engine, from what it launched.
    Engine,
    /// The trainer, in a `BLUT_PARAMS` line.
    Trainer,
    /// `blut_sdk.track`, when it runs without BLUT.
    Sdk,
}

/// Parameters of a run: one line of `track/params.jsonl`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ParamRecord {
    /// When they were recorded, in unix milliseconds.
    pub at_ms: u64,
    /// The node they belong to; `None` for the whole job.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node_idx: Option<u32>,
    /// That node's stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage: Option<String>,
    /// Who recorded them.
    pub origin: ParamOrigin,
    /// The parameters, by dotted name. No value is an object.
    pub params: BTreeMap<String, Value>,
    /// Whether the line said it carries restricted data
    /// ([`crate::trust::line_marked_restricted`]; docs/EXPORT_BOUNDARY.md §9).
    /// Always written. No export draws from a record that is, nor from one
    /// without the field, which an engine wrote before it kept the mark
    /// (fail closed).
    #[serde(default = "unjudged")]
    pub restricted: bool,
}

impl ParamRecord {
    /// `params`, recorded at `at_ms` by `origin` for the whole job. They are
    /// restricted until [`with_restricted`](Self::with_restricted) says not.
    pub fn new(at_ms: u64, origin: ParamOrigin, params: BTreeMap<String, Value>) -> Self {
        Self {
            at_ms,
            node_idx: None,
            stage: None,
            origin,
            params,
            restricted: true,
        }
    }
}

builders!(ParamRecord {
    with_node_idx(node_idx: Option<u32>),
    with_stage(stage: Option<String>),
    with_restricted(restricted: bool),
});

/// The headline values a trainer summed its run up with.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SummaryRecord {
    /// When the engine read the line, in unix milliseconds.
    pub at_ms: u64,
    /// The node that printed it.
    pub node_idx: u32,
    /// That node's stage.
    pub stage: String,
    /// The values, by name. A later line's value for a name replaces an
    /// earlier one.
    pub values: BTreeMap<String, MetricValue>,
    /// Whether the line said it carries restricted data
    /// ([`crate::trust::line_marked_restricted`]; docs/EXPORT_BOUNDARY.md §9).
    /// Always written. No export draws from a record that is, nor from one
    /// without the field, which an engine wrote before it kept the mark
    /// (fail closed).
    #[serde(default = "unjudged")]
    pub restricted: bool,
}

impl SummaryRecord {
    /// `values`, read at `at_ms` from node `node_idx` of stage `stage`. They
    /// are restricted until [`with_restricted`](Self::with_restricted) says
    /// not.
    pub fn new(
        at_ms: u64,
        node_idx: u32,
        stage: impl Into<String>,
        values: BTreeMap<String, MetricValue>,
    ) -> Self {
        Self {
            at_ms,
            node_idx,
            stage: stage.into(),
            values,
            restricted: true,
        }
    }
}

builders!(SummaryRecord {
    with_restricted(restricted: bool),
});

/// The join keys a trainer knows about its run. The fields are those of the
/// run ledger's identity, less the job id, which the engine knows.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TrackIdentity {
    /// The trainer's own run id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainer_run_id: Option<String>,
    /// The commit of the trainer's code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha: Option<String>,
    /// The trainer's hash of its config.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_fingerprint: Option<String>,
    /// SHA-256 of the checkpoints it wrote.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub checkpoint_sha256: Vec<String>,
    /// The change-control id the run belongs to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pccp_change_id: Option<String>,
    /// Where its attestation evidence is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attestation_ref: Option<String>,
    /// Rows of a truth ledger that cite the run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ledger_rows: Vec<String>,
}

impl TrackIdentity {
    /// No keys.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether it holds no key.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

builders!(TrackIdentity {
    with_trainer_run_id(trainer_run_id: Option<String>),
    with_git_sha(git_sha: Option<String>),
    with_config_fingerprint(config_fingerprint: Option<String>),
    with_checkpoint_sha256(checkpoint_sha256: Vec<String>),
    with_pccp_change_id(pccp_change_id: Option<String>),
    with_attestation_ref(attestation_ref: Option<String>),
    with_ledger_rows(ledger_rows: Vec<String>),
});

/// A `BLUT_IDENTITY` line as the engine keeps it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct IdentityRecord {
    /// When the engine read the line, in unix milliseconds.
    pub at_ms: u64,
    /// The node that printed it.
    pub node_idx: u32,
    /// That node's stage.
    pub stage: String,
    /// The keys it gave. A later line's key replaces an earlier one.
    pub identity: TrackIdentity,
    /// Whether the line said it carries restricted data
    /// ([`crate::trust::line_marked_restricted`]; docs/EXPORT_BOUNDARY.md §9).
    /// Always written. No export draws from a record that is, nor from one
    /// without the field, which an engine wrote before it kept the mark
    /// (fail closed).
    #[serde(default = "unjudged")]
    pub restricted: bool,
}

impl IdentityRecord {
    /// `identity`, read at `at_ms` from node `node_idx` of stage `stage`. It
    /// is restricted until [`with_restricted`](Self::with_restricted) says
    /// not.
    pub fn new(
        at_ms: u64,
        node_idx: u32,
        stage: impl Into<String>,
        identity: TrackIdentity,
    ) -> Self {
        Self {
            at_ms,
            node_idx,
            stage: stage.into(),
            identity,
            restricted: true,
        }
    }
}

builders!(IdentityRecord {
    with_restricted(restricted: bool),
});

/// A record's `restricted` when it has none: written before the engine kept
/// the mark, so nothing judged it open.
fn unjudged() -> bool {
    true
}

/// Lines the engine did not record.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct GapRecord {
    /// When recording stopped, in unix milliseconds.
    pub at_ms: u64,
    /// How many lines were dropped.
    pub dropped: u64,
    /// Why, for people.
    pub reason: String,
}

impl GapRecord {
    /// `dropped` lines not recorded at `at_ms`, because of `reason`.
    pub fn new(at_ms: u64, dropped: u64, reason: impl Into<String>) -> Self {
        Self {
            at_ms,
            dropped,
            reason: reason.into(),
        }
    }
}

/// One line of a job's `track/` files, tagged by `kind`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TrackLine {
    /// Metric values at one point.
    Metric(MetricPoint),
    /// Parameters.
    Params(ParamRecord),
    /// Headline values.
    Summary(SummaryRecord),
    /// Join keys.
    Identity(IdentityRecord),
    /// Lines that were not recorded.
    Gap(GapRecord),
}

// ── classifying a line ──────────────────────────────────────────────

/// What one line of a trainer's output is ([`classify_line`]).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum TrainerLine {
    /// `BLUT_CONTRACT <n>`: the stream follows contract `n`.
    Contract(u32),
    /// A control line (§1): a JSON object whose `kind` is one of
    /// [`STATUS_KINDS`], or any object with a string `kind` behind
    /// `BLUT_STATUS `. As written, with bare non-finite tokens made strings.
    Status(Map<String, Value>),
    /// A `BLUT_METRIC` payload, as written, with bare non-finite tokens made
    /// strings. [`Measurement::from_object`] reads it.
    Metric(Map<String, Value>),
    /// A `BLUT_PARAMS` payload, nested objects flattened to dotted names.
    Params {
        /// The parameters.
        params: BTreeMap<String, Value>,
        /// Whether the payload said it carries restricted data
        /// ([`crate::trust::line_marked_restricted`]).
        restricted: bool,
    },
    /// The values of a `BLUT_SUMMARY` payload that are numbers or non-finite
    /// tokens.
    Summary {
        /// The values.
        values: BTreeMap<String, MetricValue>,
        /// Whether the payload said it carries restricted data.
        restricted: bool,
    },
    /// A `BLUT_IDENTITY` payload.
    Identity {
        /// The keys.
        identity: TrackIdentity,
        /// Whether the payload said it carries restricted data.
        restricted: bool,
    },
    /// A `BLUT_ERROR` payload, as written. Never progress.
    Error(Map<String, Value>),
    /// A progress bar at `current` of `total`, such as tqdm's
    /// `42%|████   | 42/100 [00:05<00:07, 8.40it/s]`.
    Tqdm {
        /// Where it is.
        current: u64,
        /// Where it ends.
        total: u64,
    },
    /// A line with one of [`PREFIXES`] that cannot be read. It is not
    /// ordinary output, and a reader says so.
    Malformed {
        /// Its prefix, without the space.
        prefix: &'static str,
        /// What is wrong with it.
        reason: String,
    },
    /// Anything else: ordinary output. An unknown `BLUT_` prefix is ordinary
    /// output too, so a later revision's lines pass through an older reader.
    Plain,
}

/// Say what one line of a trainer's output is. The line may end in `\n` or
/// `\r`. In order:
///
/// 1. a line starting with one of [`PREFIXES`] is that channel, or
///    [`TrainerLine::Malformed`]; one starting with another `BLUT_` word is
///    [`TrainerLine::Plain`];
/// 2. a JSON object whose `kind` is one of [`STATUS_KINDS`] is a control line;
///    any other JSON object is plain output;
/// 3. a line with `<int>/<int>` followed by spaces and `[` is a progress bar;
/// 4. anything else is plain output.
///
/// A JSON payload that holds the bare tokens `NaN`, `Infinity` or `-Infinity`
/// (Python's `json.dumps` writes them for a diverged value) is read with each
/// made the string `"nan"`, `"inf"` or `"-inf"`.
pub fn classify_line(line: &str) -> TrainerLine {
    let line = line.trim_end_matches(['\n', '\r']);
    if line.starts_with("BLUT_") {
        return classify_prefixed(line);
    }
    let trimmed = line.trim();
    if trimmed.starts_with('{')
        && let Ok(obj) = parse_object(trimmed)
    {
        let is_status = obj
            .get("kind")
            .and_then(Value::as_str)
            .is_some_and(|kind| STATUS_KINDS.contains(&kind));
        return if is_status {
            TrainerLine::Status(obj)
        } else {
            TrainerLine::Plain
        };
    }
    match tqdm_progress(line) {
        Some((current, total)) => TrainerLine::Tqdm { current, total },
        None => TrainerLine::Plain,
    }
}

fn classify_prefixed(line: &str) -> TrainerLine {
    let Some((prefix, payload)) = PREFIXES
        .iter()
        .find_map(|prefix| Some((*prefix, line.strip_prefix(prefix)?)))
    else {
        return TrainerLine::Plain;
    };
    let name = prefix.trim_end();
    let malformed = |reason: String| TrainerLine::Malformed {
        prefix: name,
        reason,
    };
    let payload = payload.trim();
    if prefix == CONTRACT_PREFIX {
        return match payload.parse::<u32>() {
            Ok(version) => TrainerLine::Contract(version),
            Err(_) => malformed(format!("{payload:?} is not a contract version")),
        };
    }
    let obj = match parse_object(payload) {
        Ok(obj) => obj,
        Err(reason) => return malformed(reason),
    };
    // The mark is read before a payload is reduced to what it records: a
    // summary keeps only numbers, and an identity only its keys.
    let restricted = || crate::trust::line_marked_restricted(&Value::Object(obj.clone()));
    match prefix {
        STATUS_PREFIX => {
            if obj.get("kind").is_some_and(Value::is_string) {
                TrainerLine::Status(obj)
            } else {
                malformed("a control line needs a string `kind`".to_owned())
            }
        }
        METRIC_PREFIX => TrainerLine::Metric(obj),
        PARAMS_PREFIX => {
            let restricted = restricted();
            let mut params = BTreeMap::new();
            flatten_params("", obj, &mut params);
            TrainerLine::Params { params, restricted }
        }
        SUMMARY_PREFIX => TrainerLine::Summary {
            restricted: restricted(),
            values: obj
                .iter()
                .filter_map(|(k, v)| Some((k.clone(), MetricValue::from_json(v)?)))
                .collect(),
        },
        IDENTITY_PREFIX => {
            let restricted = restricted();
            match serde_json::from_value::<TrackIdentity>(Value::Object(obj)) {
                Ok(identity) => TrainerLine::Identity {
                    identity,
                    restricted,
                },
                Err(e) => malformed(e.to_string()),
            }
        }
        ERROR_PREFIX => TrainerLine::Error(obj),
        _ => TrainerLine::Plain,
    }
}

/// A JSON object, read strictly, else with bare non-finite tokens repaired.
fn parse_object(text: &str) -> Result<Map<String, Value>, String> {
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(obj)) => Ok(obj),
        Ok(_) => Err("the payload is not a JSON object".to_owned()),
        Err(e) => match repair_nonstandard_json_floats(text) {
            Some(obj) => Ok(obj),
            None => Err(format!("the payload is not JSON: {e}")),
        },
    }
}

/// Replace bare (unquoted) `NaN`, `Infinity` and `-Infinity` tokens, which
/// Python's `json.dumps(allow_nan=True)` writes for a diverged value and RFC
/// 8259 forbids, with the strings `"nan"`, `"inf"` and `"-inf"`, then parse.
///
/// A token inside a JSON string is left alone: the scan tracks quotes and
/// escapes, so `{"msg":"reached NaN state"}` keeps its text. `None` when there
/// was no token to replace, or when the repaired text is still not a JSON
/// object.
///
/// Ported from the LamQuant cookbook's runner (`repair_nonstandard_json_floats`
/// in src/backends/lamquant/runner.rs), which kept Python's spelling.
fn repair_nonstandard_json_floats(s: &str) -> Option<Map<String, Value>> {
    const TOKENS: [(&str, &str); 3] = [
        ("-Infinity", "\"-inf\""),
        ("Infinity", "\"inf\""),
        ("NaN", "\"nan\""),
    ];

    let mut out = String::with_capacity(s.len() + 8);
    let mut in_string = false;
    let mut escaped = false;
    let mut replaced = false;
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            continue;
        }
        if c == '"' {
            in_string = true;
            out.push(c);
            continue;
        }
        let rest = &s[i..];
        let found = TOKENS.iter().find(|(token, _)| rest.starts_with(token));
        if let Some(&(token, quoted)) = found {
            // The next character must not continue a word, so a longer
            // identifier that starts with these letters is left alone.
            let boundary = rest[token.len()..]
                .chars()
                .next()
                .is_none_or(|next| !next.is_alphanumeric());
            if boundary {
                out.push_str(quoted);
                replaced = true;
                // The token is ASCII and its first character is consumed.
                for _ in 1..token.len() {
                    chars.next();
                }
                continue;
            }
        }
        out.push(c);
    }
    if !replaced {
        return None;
    }
    match serde_json::from_str::<Value>(&out) {
        Ok(Value::Object(obj)) => Some(obj),
        _ => None,
    }
}

/// Nested objects become dotted names: `{"model":{"depth":2}}` gives
/// `model.depth`.
fn flatten_params(prefix: &str, obj: Map<String, Value>, out: &mut BTreeMap<String, Value>) {
    for (key, value) in obj {
        let name = if prefix.is_empty() {
            key
        } else {
            format!("{prefix}.{key}")
        };
        match value {
            Value::Object(inner) => flatten_params(&name, inner, out),
            other => {
                out.insert(name, other);
            }
        }
    }
}

/// The first `<int>/<int>` followed by spaces and `[`, as in tqdm's
/// `42%|████      | 42/100 [00:05<00:07,  8.40it/s]`. Loose on purpose: the
/// rest of a bar varies with tqdm's version and options.
///
/// Ported from the LamQuant cookbook's runner (`parse_tqdm_progress`).
fn tqdm_progress(line: &str) -> Option<(u64, u64)> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == start || i >= bytes.len() || bytes[i] != b'/' {
            i = i.saturating_add(1);
            continue;
        }
        let current = &line[start..i];
        let slash = i + 1;
        let mut j = slash;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j == slash {
            i = slash;
            continue;
        }
        let total = &line[slash..j];
        if !line[j..].trim_start().starts_with('[') {
            i = j;
            continue;
        }
        return Some((current.parse().ok()?, total.parse().ok()?));
    }
    None
}

// ── from a line to a record ─────────────────────────────────────────

/// A control or metric payload read as coordinates and values.
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Measurement {
    /// Its `kind`, when a string.
    pub event: Option<String>,
    /// Its `phase`, when a string.
    pub phase: Option<String>,
    /// Its `step`, when an integer.
    pub step: Option<i64>,
    /// Its `epoch`, when an integer.
    pub epoch: Option<i64>,
    /// Its `total`, when an integer.
    pub total: Option<i64>,
    /// Every other key whose value is a number or a non-finite token.
    pub values: BTreeMap<String, MetricValue>,
}

impl Measurement {
    /// Read `obj`. `kind`, `phase` and the [`COORDINATES`] are never values,
    /// even when they cannot be read. A coordinate is read when it is an
    /// integer, or a float with no fraction, inside `i64`. Booleans, strings
    /// that are not tokens, lists and objects are left out.
    pub fn from_object(obj: &Map<String, Value>) -> Self {
        let mut out = Self::default();
        for (key, value) in obj {
            match key.as_str() {
                "kind" => out.event = value.as_str().map(str::to_owned),
                "phase" => out.phase = value.as_str().map(str::to_owned),
                "step" => out.step = coordinate(value),
                "epoch" => out.epoch = coordinate(value),
                "total" => out.total = coordinate(value),
                _ => {
                    if let Some(v) = MetricValue::from_json(value) {
                        out.values.insert(key.clone(), v);
                    }
                }
            }
        }
        out
    }
}

/// An integer, or a float with no fraction inside `i64`.
fn coordinate(value: &Value) -> Option<i64> {
    if let Some(n) = value.as_i64() {
        return Some(n);
    }
    let x = value.as_f64()?;
    // 2^63: `i64::MAX as f64` rounds up to it, and it is out of range.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    (x.fract() == 0.0 && (-LIMIT..LIMIT).contains(&x)).then_some(x as i64)
}

/// What the engine knows about the node whose lines it records.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackStamp {
    /// The node.
    pub node_idx: u32,
    /// Its stage.
    pub stage: String,
    /// Which attempt of `plan resume` this is, from 2.
    pub attempt: Option<u32>,
}

impl TrackStamp {
    /// Node `node_idx` of stage `stage`, in the job's first attempt.
    pub fn new(node_idx: u32, stage: impl Into<String>) -> Self {
        Self {
            node_idx,
            stage: stage.into(),
            attempt: None,
        }
    }
}

builders!(TrackStamp {
    with_attempt(attempt: Option<u32>),
});

impl TrainerLine {
    /// The coordinates and values of a control or metric line, with where
    /// they came from. `None` for every other line.
    pub fn measurement(&self) -> Option<(MetricSource, Measurement)> {
        match self {
            Self::Status(obj) => Some((MetricSource::Status, Measurement::from_object(obj))),
            Self::Metric(obj) => Some((MetricSource::Metric, Measurement::from_object(obj))),
            _ => None,
        }
    }

    /// The record the tracker keeps of this line, read at `at_ms` from the
    /// node `stamp` names, or `None` when it keeps none:
    ///
    /// - a control or metric line with at least one value is a
    ///   [`MetricPoint`] numbered `*next_seq`, which then rises by one;
    /// - a params, summary or identity line that is not empty is its record;
    /// - nothing else is recorded. A progress bar is progress and not a
    ///   metric, and an error line is the stage's to report.
    ///
    /// Every record carries the line's mark as `restricted`
    /// ([`crate::trust::line_marked_restricted`]): a line that says it
    /// carries restricted data is recorded, for local views, and no export
    /// draws from its record (docs/EXPORT_BOUNDARY.md §9).
    pub fn to_track(
        &self,
        stamp: &TrackStamp,
        at_ms: u64,
        next_seq: &mut u64,
    ) -> Option<TrackLine> {
        match self {
            Self::Status(obj) | Self::Metric(obj) => {
                let (source, m) = self.measurement()?;
                if m.values.is_empty() {
                    return None;
                }
                let restricted = crate::trust::line_marked_restricted(&Value::Object(obj.clone()));
                let seq = *next_seq;
                *next_seq = seq.saturating_add(1);
                Some(TrackLine::Metric(
                    MetricPoint::new(seq, at_ms, stamp.node_idx, stamp.stage.clone(), source)
                        .with_attempt(stamp.attempt)
                        .with_step(m.step)
                        .with_epoch(m.epoch)
                        .with_total(m.total)
                        .with_event(m.event)
                        .with_phase(m.phase)
                        .with_values(m.values)
                        .with_restricted(restricted),
                ))
            }
            Self::Params { params, restricted } if !params.is_empty() => Some(TrackLine::Params(
                ParamRecord::new(at_ms, ParamOrigin::Trainer, params.clone())
                    .with_node_idx(stamp.node_idx)
                    .with_stage(stamp.stage.clone())
                    .with_restricted(*restricted),
            )),
            Self::Summary { values, restricted } if !values.is_empty() => Some(TrackLine::Summary(
                SummaryRecord::new(at_ms, stamp.node_idx, stamp.stage.clone(), values.clone())
                    .with_restricted(*restricted),
            )),
            Self::Identity {
                identity,
                restricted,
            } if !identity.is_empty() => Some(TrackLine::Identity(
                IdentityRecord::new(at_ms, stamp.node_idx, stamp.stage.clone(), identity.clone())
                    .with_restricted(*restricted),
            )),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(value: Value) -> Map<String, Value> {
        match value {
            Value::Object(obj) => obj,
            other => panic!("not an object: {other}"),
        }
    }

    #[test]
    fn metric_values_write_non_finite_as_tokens() {
        let values = [
            MetricValue::new(0.5),
            MetricValue::new(f64::NAN),
            MetricValue::new(f64::INFINITY),
            MetricValue::new(f64::NEG_INFINITY),
            // A non-finite number built directly is still written as a token.
            MetricValue::Number(f64::NAN),
        ];
        assert_eq!(
            serde_json::to_string(&values).unwrap(),
            r#"[0.5,"nan","inf","-inf","nan"]"#
        );
    }

    #[test]
    fn metric_values_read_numbers_and_every_token_spelling() {
        let read: Vec<MetricValue> =
            serde_json::from_str(r#"[1, 2.5, "nan", "NaN", "Infinity", "-Infinity", "+inf"]"#)
                .unwrap();
        assert_eq!(
            read,
            vec![
                MetricValue::Number(1.0),
                MetricValue::Number(2.5),
                MetricValue::NonFinite(NonFinite::Nan),
                MetricValue::NonFinite(NonFinite::Nan),
                MetricValue::NonFinite(NonFinite::Inf),
                MetricValue::NonFinite(NonFinite::NegInf),
                MetricValue::NonFinite(NonFinite::Inf),
            ]
        );
        assert!(serde_json::from_str::<MetricValue>(r#""fast""#).is_err());
        assert!(serde_json::from_str::<MetricValue>("true").is_err());
    }

    #[test]
    fn from_json_drops_booleans_and_other_strings() {
        assert_eq!(MetricValue::from_json(&json!(true)), None);
        assert_eq!(MetricValue::from_json(&json!("fast")), None);
        assert_eq!(MetricValue::from_json(&json!([1])), None);
        assert_eq!(
            MetricValue::from_json(&json!(3)),
            Some(MetricValue::Number(3.0))
        );
        assert_eq!(MetricValue::new(2.0).finite(), Some(2.0));
        assert_eq!(MetricValue::new(f64::NAN).finite(), None);
    }

    // ── the repair helper, ported with its tests ────────────────────

    #[test]
    fn repair_leaves_string_content_untouched() {
        // Already valid JSON: nothing to repair.
        assert!(repair_nonstandard_json_floats(r#"{"msg":"reached NaN state"}"#).is_none());
    }

    #[test]
    fn repair_handles_a_mixed_payload() {
        let repaired = repair_nonstandard_json_floats(
            r#"{"kind":"epoch","epoch":7,"val_r":NaN,"loss":-Infinity,"gn":Infinity,"note":"NaN ok"}"#,
        )
        .expect("mixed NaN/Infinity payload is repaired");
        assert_eq!(
            Value::Object(repaired),
            json!({"kind":"epoch","epoch":7,"val_r":"nan","loss":"-inf","gn":"inf","note":"NaN ok"})
        );
    }

    #[test]
    fn repair_returns_none_when_unrepairable() {
        assert!(repair_nonstandard_json_floats("totally not json").is_none());
        assert!(
            repair_nonstandard_json_floats("[NaN]").is_none(),
            "not an object"
        );
        assert!(
            repair_nonstandard_json_floats(r#"{"a":NaNa}"#).is_none(),
            "a longer word is not a token"
        );
    }

    #[test]
    fn repair_keeps_escaped_quotes_inside_strings() {
        let repaired =
            repair_nonstandard_json_floats(r#"{"msg":"say \"NaN\" twice","x":NaN}"#).unwrap();
        assert_eq!(
            Value::Object(repaired),
            json!({"msg":"say \"NaN\" twice","x":"nan"})
        );
    }

    // ── tqdm ────────────────────────────────────────────────────────

    #[test]
    fn tqdm_shapes() {
        assert_eq!(
            tqdm_progress("42%|████      | 42/100 [00:05<00:07,  8.40it/s]"),
            Some((42, 100))
        );
        assert_eq!(
            tqdm_progress("epoch 3/10 [00:01<00:00, 1.5it/s]"),
            Some((3, 10))
        );
        // The first <int>/<int> followed by spaces and `[`.
        assert_eq!(
            tqdm_progress("[ 2026-05-11 ] training 7/9 [steps 70/100, loss=0.42]"),
            Some((7, 9))
        );
        assert_eq!(tqdm_progress("loaded 100 examples"), None);
        assert_eq!(tqdm_progress("loss: 0.42"), None);
        assert_eq!(tqdm_progress(""), None);
        assert_eq!(tqdm_progress("42/100"), None);
        assert_eq!(tqdm_progress("42/100 done"), None);
    }

    // ── measurements ────────────────────────────────────────────────

    #[test]
    fn coordinates_are_never_values() {
        let m = Measurement::from_object(&obj(json!({
            "kind": "epoch", "phase": "quant", "step": 30, "epoch": 3.0, "total": 300,
            "loss": 0.5, "flag": true, "name": "x", "nested": {"a": 1}, "acc": "NaN"
        })));
        assert_eq!(m.event.as_deref(), Some("epoch"));
        assert_eq!(m.phase.as_deref(), Some("quant"));
        assert_eq!((m.step, m.epoch, m.total), (Some(30), Some(3), Some(300)));
        assert_eq!(
            m.values,
            BTreeMap::from([
                ("acc".to_owned(), MetricValue::NonFinite(NonFinite::Nan)),
                ("loss".to_owned(), MetricValue::Number(0.5)),
            ])
        );
    }

    #[test]
    fn a_fractional_or_huge_coordinate_is_dropped_not_folded() {
        let m = Measurement::from_object(&obj(json!({"epoch": 0.25, "step": 1e300, "loss": 1})));
        assert_eq!((m.step, m.epoch), (None, None));
        assert_eq!(m.values.len(), 1);
    }

    #[test]
    fn seq_rises_only_for_points() {
        let stamp = TrackStamp::new(2, "train").with_attempt(2);
        let mut seq = 7;
        let progress_only = classify_line("BLUT_METRIC {\"step\":1,\"total\":10}");
        assert_eq!(progress_only.to_track(&stamp, 1, &mut seq), None);
        let line = classify_line("BLUT_METRIC {\"step\":2,\"loss\":0.5}");
        let Some(TrackLine::Metric(point)) = line.to_track(&stamp, 5, &mut seq) else {
            panic!("a metric line with a value is a point");
        };
        assert_eq!((point.seq, point.attempt, point.node_idx), (7, Some(2), 2));
        assert_eq!(seq, 8);
        let params = classify_line("BLUT_PARAMS {\"a\":1}");
        assert!(matches!(
            params.to_track(&stamp, 6, &mut seq),
            Some(TrackLine::Params(_))
        ));
        assert_eq!(seq, 8, "params take no number");
    }

    /// EMIT-S1: a line that says it carries restricted data gives a record
    /// that says so, whatever it is reduced to (a summary keeps only numbers,
    /// an identity only its keys, params are flattened); an unmarked line's
    /// record says it is not; and a record written before the field reads
    /// as restricted.
    #[test]
    fn the_mark_travels_with_every_record() {
        let stamp = TrackStamp::new(0, "train");
        let marked = |line: &str| -> bool {
            let record = classify_line(line)
                .to_track(&stamp, 1, &mut 0)
                .unwrap_or_else(|| panic!("{line} gives a record"));
            match record {
                TrackLine::Metric(r) => r.restricted,
                TrackLine::Params(r) => r.restricted,
                TrackLine::Summary(r) => r.restricted,
                TrackLine::Identity(r) => r.restricted,
                other => panic!("{other:?}"),
            }
        };
        for payload in [
            r#""data_class":"restricted""#,
            r#""data_class":"RESTRICTED ""#,
            r#""data_class":"phi""#,
            r#""data_class":{"x":1}"#,
            r#""data_class":null"#,
        ] {
            for line in [
                format!(r#"{{"kind":"step","step":1,"loss":0.5,{payload}}}"#),
                format!(r#"BLUT_STATUS {{"kind":"eval","acc":0.5,{payload}}}"#),
                format!(r#"BLUT_METRIC {{"loss":0.5,{payload}}}"#),
                format!(r#"BLUT_PARAMS {{"lr":0.1,{payload}}}"#),
                format!(r#"BLUT_SUMMARY {{"best":0.9,{payload}}}"#),
                format!(r#"BLUT_IDENTITY {{"git_sha":"abc",{payload}}}"#),
            ] {
                assert!(marked(&line), "{line}");
            }
        }
        for line in [
            r#"{"kind":"step","step":1,"loss":0.5}"#,
            r#"BLUT_METRIC {"loss":0.5,"data_class":"internal"}"#,
            r#"BLUT_PARAMS {"lr":0.1,"data_class":"public"}"#,
            r#"BLUT_SUMMARY {"best":0.9}"#,
            r#"BLUT_IDENTITY {"git_sha":"abc"}"#,
        ] {
            assert!(!marked(line), "{line}");
        }
        // Written before the mark was kept: no field reads as restricted.
        for old in [
            r#"{"kind":"metric","v":1,"seq":0,"at_ms":1,"node_idx":0,"stage":"t","source":"metric","values":{"loss":1}}"#,
            r#"{"kind":"params","at_ms":1,"origin":"trainer","params":{"lr":0.1}}"#,
            r#"{"kind":"summary","at_ms":1,"node_idx":0,"stage":"t","values":{"best":1}}"#,
            r#"{"kind":"identity","at_ms":1,"node_idx":0,"stage":"t","identity":{"git_sha":"a"}}"#,
        ] {
            let read: TrackLine = serde_json::from_str(old).unwrap();
            let restricted = match read {
                TrackLine::Metric(r) => r.restricted,
                TrackLine::Params(r) => r.restricted,
                TrackLine::Summary(r) => r.restricted,
                TrackLine::Identity(r) => r.restricted,
                other => panic!("{other:?}"),
            };
            assert!(restricted, "{old}");
        }
        // And the field is always written, false included.
        let line = classify_line("BLUT_METRIC {\"loss\":0.5}");
        let record = line.to_track(&stamp, 1, &mut 0).unwrap();
        assert!(
            serde_json::to_string(&record)
                .unwrap()
                .ends_with(r#","restricted":false}"#)
        );
    }
}
