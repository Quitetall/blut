// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! WASM-safe custody and peer-trust policy (ADRs 0061 and 0096).

use serde::{Deserialize, Serialize};

use crate::tenant::Tenant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DataClass {
    Public,
    Internal,
    Restricted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrustLevel {
    Anonymous,
    Registered,
    Trusted,
}

/// The one-word file a job directory records its custody in, beside its
/// `tenant` marker. A v2 job's holds [`CUSTODY_WORD_V2`], which
/// [`DataClass::from_marker`] reads as Restricted: a reader that still
/// reads the word keeps the job on the box, and current readers read
/// [`CUSTODY_RECORD`] instead ([`JobCustody::of_record`];
/// docs/EXPORT_BOUNDARY.md §5.4).
pub const CUSTODY_MARKER: &str = "custody";

impl DataClass {
    /// The word a custody marker holds.
    pub fn marker(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::Internal => "internal",
            Self::Restricted => "restricted",
        }
    }

    /// The class a custody marker's text names, any case, surrounding white
    /// space ignored. Anything else is Restricted (fail closed).
    pub fn from_marker(text: &str) -> Self {
        match text.trim().to_ascii_lowercase().as_str() {
            "public" => Self::Public,
            "internal" => Self::Internal,
            _ => Self::Restricted,
        }
    }

    /// The stricter of `self` and `other`.
    pub fn stricter(self, other: Self) -> Self {
        if class_index(other) > class_index(self) {
            other
        } else {
            self
        }
    }
}

/// The shared custody rule for every transport and sidecar boundary.
pub fn custody_allows_off_box(tenant: &Tenant, data: DataClass) -> bool {
    !tenant.is_restricted() && data != DataClass::Restricted
}

/// Whether a status or telemetry line says it carries restricted data: a
/// `data_class`, on the line itself or on the trainer update a
/// `stage_step` line forwards (its `update`), that is not a string or that
/// [`DataClass::from_marker`] reads as Restricted. Such a line is withheld
/// whole from every export, and no number an export shows is drawn from it
/// (docs/EXPORT_BOUNDARY.md §9): not a line's fields, nor a job's last step
/// and loss, nor a node's observed usage.
pub fn line_marked_restricted(line: &serde_json::Value) -> bool {
    let marked = |value: &serde_json::Value| {
        value.get("data_class").is_some_and(|class| {
            class
                .as_str()
                .map(DataClass::from_marker)
                .is_none_or(|class| class == DataClass::Restricted)
        })
    };
    marked(line) || line.get("update").is_some_and(marked)
}

/// The file a job directory records its owning tenant in (ADR 0096).
pub const TENANT_MARKER: &str = "tenant";

/// Job ids minted from this time on (UTC, `YYYYMMDD-HHMMSS`) carry both job
/// markers, [`TENANT_MARKER`] and [`CUSTODY_MARKER`], written by every launch
/// before its run starts. A job without its tenant marker is Restricted to
/// every sidecar ([`JobCustody::of_markers`]), and the engine's export
/// boundary withholds it (D5, docs/EXPORT_BOUNDARY.md). A job without its
/// custody marker is Restricted whenever it was minted: an older one until
/// the engine judges it and writes the marker (`blut lineage reindex`).
pub const MARKER_CUTOVER: &str = "20261223-000000";

/// Whether `job_id` is a job id (`YYYYMMDD-HHMMSS-NNNNNNNNN`) minted before
/// [`MARKER_CUTOVER`]: a legacy job, which may lack its markers. Any other
/// name is not.
pub fn minted_before_marker_cutover(job_id: &str) -> bool {
    let bytes = job_id.as_bytes();
    let shaped = bytes.len() == 25
        && bytes.iter().enumerate().all(|(i, b)| match i {
            8 | 15 => *b == b'-',
            _ => b.is_ascii_digit(),
        });
    shaped && job_id[..15] < *MARKER_CUTOVER
}

/// What reading one marker file of a job directory found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerRead<'a> {
    /// There is no such file.
    Missing,
    /// It exists and could not be read.
    Unreadable,
    /// Its text.
    Text(&'a str),
}

impl<'a> MarkerRead<'a> {
    /// What a read of the marker returned (`std::fs::read_to_string`): its
    /// text, `Missing` for `NotFound`, `Unreadable` for any other error. The
    /// caller reads; this crate touches no file.
    pub fn of(read: &'a std::io::Result<String>) -> Self {
        match read {
            Ok(text) => Self::Text(text),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Self::Missing,
            Err(_) => Self::Unreadable,
        }
    }
}

/// The custody of one job, as its directory's markers record it: the one
/// rule every sidecar that relays a job off the box (notify, track,
/// metrics) and every engine path that reads a job's recorded custody
/// follows. Sidecars link no engine code, so the markers are the verdict of
/// the engine's export boundary they can read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobCustody {
    /// The job's tenant. `None` when its marker cannot be read, is not a
    /// canonical tenant, or is missing from a job minted from
    /// [`MARKER_CUTOVER`] on.
    pub tenant: Option<Tenant>,
    /// Its data class: what its custody marker records, Restricted when the
    /// tenant is restricted or unknown.
    pub class: DataClass,
}

impl JobCustody {
    /// The custody of `job_id` (its directory's name) from what reading its
    /// tenant and custody markers found.
    ///
    /// - The tenant marker must parse and be canonical
    ///   (`Tenant::parse(t).to_string() == t`, a trailing line break
    ///   allowed); an empty one is not, as the engine refuses it. Missing
    ///   reads as `default` (ADR 0096) only for a job minted before
    ///   [`MARKER_CUTOVER`].
    /// - The custody marker: [`DataClass::from_marker`]. Missing is
    ///   Restricted for every job: one minted before [`MARKER_CUTOVER`]
    ///   stays on the box until the engine's export boundary judges it and
    ///   writes its marker (`blut lineage reindex`).
    ///
    /// Anything else, an unreadable marker included, is Restricted.
    pub fn of_markers(job_id: &str, tenant: MarkerRead<'_>, custody: MarkerRead<'_>) -> Self {
        let legacy = minted_before_marker_cutover(job_id);
        let tenant = match tenant {
            MarkerRead::Text(text) => {
                let label = text.trim_end_matches(['\n', '\r']);
                Tenant::parse(label).filter(|t| !label.is_empty() && t.to_string() == label)
            }
            MarkerRead::Missing if legacy => Some(Tenant::default()),
            MarkerRead::Missing | MarkerRead::Unreadable => None,
        };
        let class = match custody {
            MarkerRead::Text(text) => DataClass::from_marker(text),
            MarkerRead::Missing | MarkerRead::Unreadable => DataClass::Restricted,
        };
        let class = match &tenant {
            Some(t) if !t.is_restricted() => class.stricter(DataClass::Internal),
            _ => DataClass::Restricted,
        };
        Self { tenant, class }
    }

    /// Whether the job may leave the machine: a tenant is known and
    /// [`custody_allows_off_box`] allows it.
    pub fn allows_off_box(&self) -> bool {
        self.tenant
            .as_ref()
            .is_some_and(|tenant| custody_allows_off_box(tenant, self.class))
    }
}

// ── The v2 custody record (docs/EXPORT_BOUNDARY.md §5, §9) ────────────

/// [`MIN_ACCEPTED_JUDGE`] as a literal, so [`CUSTODY_VALIDATED_SCHEMA`]
/// names it: the one place the judge floor is raised.
macro_rules! min_accepted_judge {
    () => {
        1
    };
}

/// The schema of a v2 custody record.
pub const CUSTODY_SCHEMA_V2: &str = "blut.custody/v2";
/// The schema of the inputs a v2 record was judged on.
pub const CUSTODY_INPUTS_SCHEMA_V2: &str = "blut.custody-inputs/v2";
/// The schema of `custody-validated.json`. It names the judge floor
/// ([`MIN_ACCEPTED_JUDGE`]) the sweep that wrote it judged under (G15): a
/// binary that raises the floor reads a validation written under the old
/// one as no validation, so the sidecars hold every job until a full sweep
/// has re-judged them all under the new floor. Without it, a job resting
/// on a record that fell below the floor stayed admitted.
pub const CUSTODY_VALIDATED_SCHEMA: &str =
    concat!("blut.custody-validated/v2+judge", min_accepted_judge!());
/// A job's immutable custody record, beside its [`TENANT_MARKER`].
pub const CUSTODY_RECORD: &str = "custody.json";
/// The full argument set the record was judged on (§5.2).
pub const CUSTODY_INPUTS: &str = "custody-inputs.json";
/// The runtime additions to the inputs (`spawn-N.json`, `delta-N.json`,
/// `resume-N.json`).
pub const CUSTODY_INPUTS_DIR: &str = "custody-inputs.d";
/// A job's append-only custody log (§5.3).
pub const CUSTODY_LOG: &str = "custody.log.jsonl";
/// The sweep's last validation, in the data directory (§5.7).
pub const CUSTODY_VALIDATED: &str = "custody-validated.json";
/// What a host that runs another host's node records (§4.3).
pub const CUSTODY_REMOTE: &str = "custody.remote.json";
/// The word a v2 job's [`CUSTODY_MARKER`] holds. [`DataClass::from_marker`]
/// reads it as Restricted, so a reader that still reads the word keeps
/// every v2 job on the box (§5.4).
pub const CUSTODY_WORD_V2: &str = "v2";

/// The oldest judge whose verdicts are still accepted (§6.2, §9, §12). A
/// record an older judge wrote is Restricted to every reader ([`effective`])
/// until a `Rejudged` entry by an accepted judge follows it. A judge bug fix
/// raises it; the sidecars, which link this crate, hold such records too.
/// Raised in `min_accepted_judge!`, which [`CUSTODY_VALIDATED_SCHEMA`]
/// spells too.
pub const MIN_ACCEPTED_JUDGE: u32 = min_accepted_judge!();

/// A verdict as a record spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerdictWord {
    Open,
    Restricted,
}

/// Why a launch is Restricted (§3.5). Kept for local diagnosis only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReasonCode {
    Marker,
    Tenant,
    RestrictedRecord,
    WithheldJob,
    UnknownPath,
    UnknownHash,
    UnknownJob,
    UnknownHandle,
    UnknownRemote,
    Drifted,
    Unresolvable,
    Unjudgeable,
    Bound,
    Store,
}

impl ReasonCode {
    /// Whether an owner act may loosen a verdict for this reason (§5.3):
    /// `unknown-*`, `unjudgeable` and `bound`. Never `marker`, `tenant`,
    /// `restricted-record` or `withheld-job`, and not `drifted`,
    /// `unresolvable` or `store` either.
    pub fn loosenable(self) -> bool {
        matches!(
            self,
            Self::UnknownPath
                | Self::UnknownHash
                | Self::UnknownJob
                | Self::UnknownHandle
                | Self::UnknownRemote
                | Self::Unjudgeable
                | Self::Bound
        )
    }
}

/// Which part of the recipe marker a value is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MarkerPart {
    Args,
    SourceArgs,
    Handles,
}

/// Where a value of a launch's full argument set came from (§3.1). Matched
/// without a wildcard arm, so a new source of arguments does not compile
/// until it is judged.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Origin {
    /// The recipe args.
    RecipeArgs,
    /// A compiled node's args, admission recipe and scope args.
    Node { id: String },
    /// A node of a map template.
    Template { expansion: String, node: String },
    /// The recipe marker's resolved args, source args or resolved handles.
    Marker { part: MarkerPart },
    /// The PlanSpec of a `plan run` or GUI launch.
    PlanSpec,
    /// An initial HPO trial, its overlay applied.
    HpoTrial { n: u32 },
    /// The base args with one value of one choice dimension applied.
    HpoChoice { dim: String, i: u32 },
    /// The raw HPO search space.
    HpoSpace,
    /// A launch overlay that reaches stage args (default needs, PBT base).
    Overlay { name: String },
    /// `--after` jobs, project, class, deadline, control-policy args.
    LaunchOptions,
    /// A k8s launch: its local compile, or its file and args.
    Cluster,
    /// An environment value a stage is handed by name.
    Env { name: String },
    /// The leaves of a config file a read names.
    Config { path: String },
    /// A runtime sub-plan.
    Spawn { seq: u32 },
    /// A node's args the executor rewrote before it started.
    Delta { node: String },
    /// The plan a resume judged.
    Resume { seq: u32 },
}

/// One reason a launch is Restricted: its code, and where (§3.5).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reason {
    pub code: ReasonCode,
    /// The origin of the leaf, when the reason is about one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<Origin>,
    /// The leaf's JSON pointer into its origin's value (empty when none).
    #[serde(default)]
    pub pointer: String,
}

/// The stat identity of a file: what a read was judged against.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatIdentity {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i64,
}

/// Every base relative text was resolved against (§3.2). Environment values
/// are kept only as a digest.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchBase {
    pub cwd: std::path::PathBuf,
    pub home: Option<std::path::PathBuf>,
    pub workspace: Option<std::path::PathBuf>,
    pub node_cwds: Vec<std::path::PathBuf>,
    pub env_names: Vec<String>,
    pub env_digest: String,
    pub host_id: String,
}

/// Why a read is open (§3.4).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Grant {
    /// An allowed registry record of these bytes.
    Record { id: String, sha256: String },
    /// An owner-declared open root.
    Root(std::path::PathBuf),
    /// An owner-declared open URL prefix.
    Url(String),
    /// The directory or output of a job whose custody is Open.
    Job(String),
    /// Content-open bytes, through an allowed job that computed them.
    Hash { h: String, via_job: String },
    /// The job's own directory.
    #[serde(rename = "self")]
    OwnJob,
}

/// What a leaf named that a stage may read (§2, §5.1).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Read {
    /// An existing path, canonical, with the stat identity it had.
    Path {
        value: std::path::PathBuf,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stat: Option<StatIdentity>,
    },
    /// A write target: an existing canonical ancestor and the rest.
    Write {
        value: std::path::PathBuf,
        rest: String,
    },
    /// A registry record or pin, by id.
    Record { value: String },
    /// Another job.
    Run { value: String },
    /// A content hash.
    Hash { value: String },
    /// A registered model, by hash.
    Model { value: String },
    /// A remote URL.
    Url { value: String },
}

/// `<job>/custody.json`, written once at launch (§5.1).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustodyRecordV2 {
    pub schema: String,
    pub judge: u32,
    pub resolver: u32,
    pub job_id: String,
    pub tenant: String,
    pub minted_unix: i64,
    pub verdict: VerdictWord,
    pub reasons: Vec<Reason>,
    pub base: LaunchBase,
    pub inputs_digest: String,
    pub grants: Vec<Grant>,
    pub reads: Vec<Read>,
    pub restriction_epoch: u64,
}

/// Why a record could not be read as a v2 custody record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordError {
    /// It does not parse (an unknown field included).
    Parse,
    /// Its schema is not [`CUSTODY_SCHEMA_V2`].
    Schema,
    /// Its verdict and its reasons disagree (Open with reasons, or
    /// Restricted without), or a log entry that tightens gives no reasons.
    Verdict,
}

impl std::fmt::Display for RecordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Parse => "the custody record does not parse",
            Self::Schema => "the custody record's schema is not blut.custody/v2",
            Self::Verdict => "the custody record's verdict and reasons disagree",
        })
    }
}

impl std::error::Error for RecordError {}

impl CustodyRecordV2 {
    /// Parse a record: its schema must be [`CUSTODY_SCHEMA_V2`], and its
    /// verdict Open exactly when it has no reasons.
    pub fn parse(text: &str) -> Result<Self, RecordError> {
        let record: Self = serde_json::from_str(text).map_err(|_| RecordError::Parse)?;
        if record.schema != CUSTODY_SCHEMA_V2 {
            return Err(RecordError::Schema);
        }
        if (record.verdict == VerdictWord::Open) != record.reasons.is_empty() {
            return Err(RecordError::Verdict);
        }
        Ok(record)
    }
}

/// What made a job's custody tighter while it ran (§4.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "at", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Cause {
    /// A spawned sub-plan (`custody-inputs.d/spawn-N.json`).
    Spawn { seq: u32 },
    /// A node's start gate.
    Node { node: String },
}

/// One entry of `<job>/custody.log.jsonl` (§5.3).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "entry", rename_all = "kebab-case", deny_unknown_fields)]
pub enum LogEntry {
    /// The spawn gate or the node-start gate found something not Open.
    Tightened {
        at_unix: i64,
        cause: Cause,
        reasons: Vec<Reason>,
    },
    /// The sweep found a recorded read no longer Open.
    Revoked {
        at_unix: i64,
        epoch: u64,
        reasons: Vec<Reason>,
    },
    /// `plan resume` judged the resumed plan.
    Resumed {
        at_unix: i64,
        seq: u32,
        verdict: VerdictWord,
        reasons: Vec<Reason>,
    },
    /// The owner reran the current judge (`blut export rejudge`).
    Rejudged {
        at_unix: i64,
        verdict: VerdictWord,
        judge: u32,
        by: String,
        /// How many entries of the log it judged: those before it when the
        /// rejudge read the log. An open one clears only the tightenings
        /// among them, so one appended while it judged stands (R1.8).
        covers: u32,
        reasons: Vec<Reason>,
    },
    /// The owner opened the job on their word (`blut export attest`).
    Attested {
        at_unix: i64,
        note: String,
        by: String,
    },
}

impl LogEntry {
    /// Whether the entry tightens: `Tightened`, `Revoked` or a restricted
    /// `Resumed`. The sidecars hold a job whose log holds one (§9).
    pub fn tightens(&self) -> bool {
        match self {
            Self::Tightened { .. } | Self::Revoked { .. } => true,
            Self::Resumed { verdict, .. } => *verdict == VerdictWord::Restricted,
            Self::Rejudged { .. } | Self::Attested { .. } => false,
        }
    }

    /// Whether its verdict and its reasons agree, as a record's must: a
    /// `Tightened`, a `Revoked`, and a restricted `Resumed` or `Rejudged`
    /// give their reasons; an open `Resumed` or `Rejudged` gives none.
    pub fn consistent(&self) -> bool {
        match self {
            Self::Tightened { reasons, .. } | Self::Revoked { reasons, .. } => !reasons.is_empty(),
            Self::Resumed {
                verdict, reasons, ..
            }
            | Self::Rejudged {
                verdict, reasons, ..
            } => (*verdict == VerdictWord::Open) == reasons.is_empty(),
            Self::Attested { .. } => true,
        }
    }
}

/// Parse a custody log, one entry per line (blank lines skipped). Any line
/// that does not parse, or whose verdict and reasons disagree
/// ([`LogEntry::consistent`]), fails the whole log: the caller fails closed.
pub fn parse_log(text: &str) -> Result<Vec<LogEntry>, RecordError> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let entry: LogEntry = serde_json::from_str(line).map_err(|_| RecordError::Parse)?;
            if entry.consistent() {
                Ok(entry)
            } else {
                Err(RecordError::Verdict)
            }
        })
        .collect()
}

/// A job's effective custody (§5.3): the record's verdict as its log has
/// tightened it. `record` is `None` for a job with no v2 record (a legacy
/// job).
///
/// - `Tightened`, `Revoked` and a restricted `Resumed` make it Restricted.
/// - Only an owner act loosens it. `Attested` opens a legacy job, or a v2
///   record whose reasons are all [`loosenable`](ReasonCode::loosenable);
///   it does not undo a later tightening. `Rejudged{open}` opens a v2
///   record whose every reason so far, the log's included, is loosenable,
///   and clears the tightenings among the entries it `covers` (those the
///   rejudge read): one appended while it judged stands.
/// - Nothing loosens `marker`, `tenant`, `restricted-record` or
///   `withheld-job`, nor `drifted`, `unresolvable` or `store`, nor a
///   tightening that gives no reasons: what it could not name may be any
///   of those.
/// - A v2 record written by a judge older than [`MIN_ACCEPTED_JUDGE`] is
///   Restricted until a `Rejudged` entry by an accepted judge follows it;
///   an attestation does not lift the floor.
pub fn effective(record: Option<&CustodyRecordV2>, log: &[LogEntry]) -> VerdictWord {
    // Reasons an owner act may loosen: given, and each of a loosenable kind.
    let soft = |reasons: &[Reason]| {
        !reasons.is_empty() && reasons.iter().all(|reason| reason.code.loosenable())
    };
    // The record's own verdict, whether an owner act may open it, and the
    // judge whose verdict stands (none for a legacy job).
    let (mut record_open, record_soft, mut judge) = match record {
        Some(record) => match record.verdict {
            VerdictWord::Open => (true, true, Some(record.judge)),
            VerdictWord::Restricted => (false, soft(&record.reasons), Some(record.judge)),
        },
        None => (false, true, None),
    };
    // The index of the last tightening that stands.
    let mut tightened: Option<usize> = None;
    let mut hard = !record_soft;
    for (at, entry) in log.iter().enumerate() {
        match entry {
            LogEntry::Tightened { reasons, .. }
            | LogEntry::Revoked { reasons, .. }
            | LogEntry::Resumed {
                verdict: VerdictWord::Restricted,
                reasons,
                ..
            } => {
                tightened = Some(at);
                hard |= !soft(reasons);
            }
            LogEntry::Resumed {
                verdict: VerdictWord::Open,
                ..
            } => {}
            LogEntry::Rejudged {
                verdict: VerdictWord::Restricted,
                reasons,
                judge: by,
                ..
            } => {
                record_open = false;
                hard |= !soft(reasons);
                judge = judge.map(|_| *by);
            }
            LogEntry::Rejudged {
                verdict: VerdictWord::Open,
                judge: by,
                covers,
                ..
            } => {
                if record.is_some() && !hard {
                    record_open = true;
                    // What it read: never an entry after it.
                    let covered = usize::try_from(*covers).unwrap_or(usize::MAX).min(at);
                    tightened = tightened.filter(|last| *last >= covered);
                    judge = Some(*by);
                }
            }
            LogEntry::Attested { .. } => {
                if record_soft && !hard {
                    record_open = true;
                }
            }
        }
    }
    let accepted = judge.is_none_or(|judge| judge >= MIN_ACCEPTED_JUDGE);
    if record_open && tightened.is_none() && accepted {
        VerdictWord::Open
    } else {
        VerdictWord::Restricted
    }
}

/// The stat fingerprint of one store file, by path (§5.7). `stat` is
/// `None` for a file that did not exist or was empty (a `-wal` between
/// checkpoints, or one a read-only open made), which matches a file that
/// is missing or empty now.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileFingerprint {
    pub path: std::path::PathBuf,
    pub stat: Option<StatIdentity>,
}

/// A store's restriction epoch, by its path, with what makes the epoch
/// mean the same rows the next time it is read (§5.7): the store's
/// generation (a nonce its custody tables were created with, so a store
/// replaced in place has another) and a digest of its change rows up to
/// the epoch (so a store restored from a backup of itself shows). Both are
/// `None` for a store that does not exist.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoreEpoch {
    pub path: std::path::PathBuf,
    pub epoch: u64,
    pub generation: Option<String>,
    pub history: Option<String>,
}

/// `<data>/custody-validated.json`: what the sweep last validated (§5.7).
/// `jobs` are the Open jobs it covered, sorted: a sidecar admits no other.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustodyValidated {
    pub schema: String,
    pub epochs: Vec<StoreEpoch>,
    pub files: Vec<FileFingerprint>,
    pub jobs: Vec<String>,
    pub validated_unix: i64,
}

impl CustodyValidated {
    /// Whether the sweep that wrote it covered `job`.
    pub fn covers(&self, job: &str) -> bool {
        self.jobs
            .binary_search_by(|covered| covered.as_str().cmp(job))
            .is_ok()
    }
}

/// What a stat of a store file found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatRead {
    /// There is no such file.
    Missing,
    /// It could not be stat'ed.
    Unreadable,
    /// Its stat identity.
    Found(StatIdentity),
}

/// A file [`JobCustody::of_record`] reads, in the order it reads them
/// ([`CustodyFile::ORDER`]). The caller does the reading; this crate
/// touches no file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CustodyFile {
    /// `<data>/custody-validated.json` ([`CUSTODY_VALIDATED`]), read first.
    Validated,
    /// `<job>/custody.json` ([`CUSTODY_RECORD`]).
    Record,
    /// `<job>/tenant` ([`TENANT_MARKER`]).
    Tenant,
    /// `<job>/custody.log.jsonl` ([`CUSTODY_LOG`]).
    Log,
}

impl CustodyFile {
    /// The order [`JobCustody::of_record`] reads the files in. The sweep
    /// appends `Revoked` before it rewrites the validation, so a reader
    /// that reads the validation first, the log after it and stats the
    /// stores last cannot pair a clean log with a validation newer than
    /// the change it revoked for (§9).
    pub const ORDER: [Self; 4] = [Self::Validated, Self::Record, Self::Tenant, Self::Log];

    /// Where the file is, for the job in `job_dir` and the data directory
    /// `data_dir`.
    pub fn path(self, job_dir: &std::path::Path, data_dir: &std::path::Path) -> std::path::PathBuf {
        match self {
            Self::Validated => data_dir.join(CUSTODY_VALIDATED),
            Self::Record => job_dir.join(CUSTODY_RECORD),
            Self::Tenant => job_dir.join(TENANT_MARKER),
            Self::Log => job_dir.join(CUSTODY_LOG),
        }
    }
}

/// What reading one file found, for [`JobCustody::of_record`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileRead {
    /// There is no such file.
    Missing,
    /// It exists and could not be read.
    Unreadable,
    /// Its text.
    Text(String),
}

impl FileRead {
    /// What a read returned (`std::fs::read_to_string`): its text, `Missing`
    /// for `NotFound`, `Unreadable` for any other error.
    pub fn of(read: std::io::Result<String>) -> Self {
        match read {
            Ok(text) => Self::Text(text),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Self::Missing,
            Err(_) => Self::Unreadable,
        }
    }

    fn marker(&self) -> MarkerRead<'_> {
        match self {
            Self::Missing => MarkerRead::Missing,
            Self::Unreadable => MarkerRead::Unreadable,
            Self::Text(text) => MarkerRead::Text(text),
        }
    }
}

/// A job a sidecar may relay off the box: only [`JobCustody::of_record`]
/// mints one. It serializes as its id, a class an export may carry
/// (`crate::cloud`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SidecarJob {
    id: String,
    tenant: Tenant,
}

impl SidecarJob {
    /// The job id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The tenant its record and its marker agree on.
    pub fn tenant(&self) -> &Tenant {
        &self.tenant
    }

    #[cfg(test)]
    pub(crate) fn for_tests(id: &str) -> Self {
        Self {
            id: id.to_string(),
            tenant: Tenant::default(),
        }
    }
}

/// A job's custody as its v2 record, its log and the sweep's validation
/// record it ([`JobCustody::of_record`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordCustody {
    tenant: Option<Tenant>,
    job: Option<SidecarJob>,
    awaits_sweep: bool,
}

impl RecordCustody {
    /// The tenant the job's marker names, canonical, when it reads.
    pub fn tenant(&self) -> Option<&Tenant> {
        self.tenant.as_ref()
    }

    /// The job, when it may leave the box.
    pub fn job(&self) -> Option<&SidecarJob> {
        self.job.as_ref()
    }

    /// Whether the job may leave the box.
    pub fn allows_off_box(&self) -> bool {
        self.job.is_some()
    }

    /// Whether only a sweep holds it: its record and log are Open, and the
    /// validation is stale or does not cover it (a job launched since the
    /// last sweep). A sidecar may run the sweep for it (§9).
    pub fn awaits_sweep(&self) -> bool {
        self.awaits_sweep
    }

    /// Its data class: Internal when it may leave the box, else Restricted.
    pub fn class(&self) -> DataClass {
        if self.job.is_some() {
            DataClass::Internal
        } else {
            DataClass::Restricted
        }
    }
}

impl JobCustody {
    /// The custody of `job_id` (its directory's name) for a sidecar that
    /// relays it off the box (§9), from its v2 record. `read` reads each
    /// [`CustodyFile`]; this reads them in [`CustodyFile::ORDER`], the
    /// validation first, and calls `stat` on the store files last. The job
    /// may leave only when all of these hold:
    ///
    /// - `custody.json` reads and parses as a v2 record of this job
    ///   ([`CustodyRecordV2::parse`]), and its tenant is canonical, open and
    ///   equal to the tenant marker's;
    /// - its effective custody ([`effective`]) is Open, which needs a judge
    ///   of at least [`MIN_ACCEPTED_JUDGE`], and its log, which must parse,
    ///   holds no `Tightened`, `Revoked` or restricted `Resumed`;
    /// - `custody-validated.json` reads and parses, covers this job (the
    ///   sweep that wrote it re-judged it, or found nothing that could
    ///   change its custody), names at least one store file, and `stat`
    ///   finds each file it names as it recorded it.
    ///
    /// Anything else holds the job on the box: a missing or unreadable
    /// record, a legacy job, a record below the judge floor, a stale
    /// validation or one that does not cover the job (then
    /// [`RecordCustody::awaits_sweep`]). The `custody` word is not read.
    pub fn of_record(
        job_id: &str,
        read: &mut dyn FnMut(CustodyFile) -> FileRead,
        stat: &dyn Fn(&std::path::Path) -> StatRead,
    ) -> RecordCustody {
        let [validated, record, tenant, log] = CustodyFile::ORDER.map(read);
        let tenant = match tenant.marker() {
            MarkerRead::Text(text) => {
                let label = text.trim_end_matches(['\n', '\r']);
                Tenant::parse(label).filter(|t| !label.is_empty() && t.to_string() == label)
            }
            MarkerRead::Missing | MarkerRead::Unreadable => None,
        };
        let mut awaits_sweep = false;
        let job = tenant
            .as_ref()
            .filter(|tenant| !tenant.is_restricted())
            .and_then(|tenant| {
                let FileRead::Text(text) = &record else {
                    return None;
                };
                let record = CustodyRecordV2::parse(text).ok()?;
                if record.job_id != job_id || record.tenant != tenant.to_string() {
                    return None;
                }
                let log = match &log {
                    FileRead::Text(text) => parse_log(text).ok()?,
                    FileRead::Missing => Vec::new(),
                    FileRead::Unreadable => return None,
                };
                if effective(Some(&record), &log) != VerdictWord::Open
                    || log.iter().any(LogEntry::tightens)
                {
                    return None;
                }
                // From here on the record and log are Open: only a sweep
                // holds the job.
                awaits_sweep = true;
                let FileRead::Text(text) = &validated else {
                    return None;
                };
                let validated: CustodyValidated = serde_json::from_str(text).ok()?;
                // Last: the stores as they are now.
                let fresh = validated.schema == CUSTODY_VALIDATED_SCHEMA
                    && validated.covers(job_id)
                    && !validated.files.is_empty()
                    && validated
                        .files
                        .iter()
                        .all(|file| match (stat(&file.path), file.stat) {
                            (StatRead::Found(now), Some(then)) => now == then,
                            // None: missing or empty when validated (an
                            // empty `-wal` holds no frames).
                            (StatRead::Found(now), None) => now.size == 0,
                            (StatRead::Missing, None) => true,
                            _ => false,
                        });
                awaits_sweep = !fresh;
                fresh.then(|| SidecarJob {
                    id: job_id.to_string(),
                    tenant: tenant.clone(),
                })
            });
        RecordCustody {
            tenant,
            job,
            awaits_sweep,
        }
    }
}

impl TrustLevel {
    pub fn level(self) -> u8 {
        match self {
            Self::Anonymous => 0,
            Self::Registered => 1,
            Self::Trusted => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Anonymous => "anonymous",
            Self::Registered => "registered",
            Self::Trusted => "trusted",
        }
    }
}

/// Transport-independent dispatch policy. Restricted always returns false,
/// even if a deserialized/custom matrix attempts to enable it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DispatchMatrix {
    allowed: [[bool; 3]; 3],
}

impl DispatchMatrix {
    pub fn can_dispatch(&self, data: DataClass, trust: TrustLevel) -> bool {
        if data == DataClass::Restricted {
            return false;
        }
        self.allowed[class_index(data)][trust.level() as usize]
    }

    /// Update the serialized policy cell. Restricted-row values are retained
    /// for wire compatibility, but can never override [`Self::can_dispatch`]'s
    /// fail-closed custody rule.
    pub fn set(&mut self, data: DataClass, trust: TrustLevel, allowed: bool) {
        self.allowed[class_index(data)][trust.level() as usize] = allowed;
    }
}

fn class_index(data: DataClass) -> usize {
    match data {
        DataClass::Public => 0,
        DataClass::Internal => 1,
        DataClass::Restricted => 2,
    }
}

impl Default for DispatchMatrix {
    fn default() -> Self {
        Self {
            allowed: [
                [true, true, true],
                [false, true, true],
                [false, false, false],
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_matrix_and_custom_restricted_override() {
        let mut matrix = DispatchMatrix::default();
        assert!(matrix.can_dispatch(DataClass::Public, TrustLevel::Anonymous));
        assert!(!matrix.can_dispatch(DataClass::Internal, TrustLevel::Anonymous));
        assert!(matrix.can_dispatch(DataClass::Internal, TrustLevel::Registered));
        matrix.set(DataClass::Restricted, TrustLevel::Trusted, true);
        assert!(!matrix.can_dispatch(DataClass::Restricted, TrustLevel::Trusted));
    }

    #[test]
    fn trust_order_and_labels_are_stable() {
        assert!(TrustLevel::Anonymous.level() < TrustLevel::Registered.level());
        assert!(TrustLevel::Registered.level() < TrustLevel::Trusted.level());
        assert_eq!(TrustLevel::Anonymous.label(), "anonymous");
        assert_eq!(TrustLevel::Registered.label(), "registered");
        assert_eq!(TrustLevel::Trusted.label(), "trusted");
    }

    #[test]
    fn legacy_serde_variant_spelling_is_unchanged() {
        assert_eq!(
            serde_json::to_string(&DataClass::Restricted).unwrap(),
            r#""Restricted""#
        );
        assert_eq!(
            serde_json::to_string(&TrustLevel::Registered).unwrap(),
            r#""Registered""#
        );
        let mut matrix = DispatchMatrix::default();
        matrix.set(DataClass::Internal, TrustLevel::Anonymous, true);
        let wire = serde_json::to_string(&matrix).unwrap();
        let decoded: DispatchMatrix = serde_json::from_str(&wire).unwrap();
        assert!(decoded.can_dispatch(DataClass::Internal, TrustLevel::Anonymous));
    }

    /// A job minted from the cutover on carries both markers; one without
    /// is Restricted. Every launch path used to write the tenant marker only,
    /// or nothing, and the sidecars read a missing custody marker as
    /// Internal, so such a job's lines left the box whatever it read. A job
    /// minted before the cutover was Internal without one too, whatever it
    /// read, and nothing judged it: it now stays on the box until the engine
    /// writes its marker.
    #[test]
    fn a_job_missing_a_marker_is_restricted() {
        use MarkerRead::{Missing, Text, Unreadable};
        let new = "20261223-000001-000000001";
        let old = "20261222-235959-999999999";
        let open = |job: &str, tenant, custody| {
            JobCustody::of_markers(job, tenant, custody).allows_off_box()
        };
        // Both markers, open: the job may leave, before and after.
        assert!(open(new, Text("research/dev"), Text("internal")));
        assert!(open(old, Text("research/dev"), Text("internal\n")));
        assert!(open(new, Text("default"), Text("public")));
        // A missing custody marker: Restricted, a legacy job's too.
        assert!(!open(new, Text("research/dev"), Missing));
        assert!(!open(old, Text("research/dev"), Missing));
        assert!(!open(old, Missing, Missing));
        // A missing tenant marker: `default` for a legacy job only.
        assert!(!open(new, Missing, Text("internal")));
        assert!(open(old, Missing, Text("internal")));
        assert_eq!(
            JobCustody::of_markers(old, Missing, Missing).tenant,
            Some(Tenant::default())
        );
        // A name that is not a job id is never legacy.
        assert!(!open("j1", Text("research/dev"), Missing));
        assert!(!open("j1", Missing, Text("internal")));
        assert!(open("j1", Text("research/dev"), Text("internal")));
        // An empty tenant marker is refused, as the engine refuses it.
        assert_eq!(
            JobCustody::of_markers(old, Text(""), Text("internal")).tenant,
            None
        );
        // Unreadable, restricted, unparseable or non-canonical: Restricted.
        for (tenant, custody) in [
            (Unreadable, Text("internal")),
            (Text("research/dev"), Unreadable),
            (Text("clinical/prod"), Text("internal")),
            (Text("research/dev"), Text("restricted")),
            (Text("research/dev"), Text("bogus")),
            (Text("a/b/c"), Text("internal")),
            (Text(" research"), Text("internal")),
            (Text(""), Text("internal")),
            (Text("\n"), Text("public")),
        ] {
            assert!(!open(new, tenant, custody), "{tenant:?} {custody:?}");
            assert!(!open(old, tenant, custody), "{tenant:?} {custody:?}");
            assert_eq!(
                JobCustody::of_markers(old, tenant, custody).class,
                DataClass::Restricted
            );
        }
        // The cutover's own second is not legacy.
        assert!(!minted_before_marker_cutover("20261223-000000-000000000"));
        assert!(minted_before_marker_cutover(old));
        assert!(!minted_before_marker_cutover("20261222-23595-9999999999"));
    }

    #[test]
    fn custody_combines_tenant_and_payload_classification() {
        assert!(!custody_allows_off_box(
            &Tenant::parse("clinical/prod").unwrap(),
            DataClass::Public
        ));
        assert!(!custody_allows_off_box(
            &Tenant::parse("research/dev").unwrap(),
            DataClass::Restricted
        ));
        assert!(custody_allows_off_box(
            &Tenant::parse("research/dev").unwrap(),
            DataClass::Internal
        ));
    }

    /// A v2 job's `custody` word reads Restricted to every reader of the
    /// word, so a sidecar that was not upgraded with the engine stays quiet
    /// (§5.4), whatever the tenant and whenever the job was minted.
    #[test]
    fn the_v2_word_reads_restricted_to_old_readers() {
        assert_eq!(
            DataClass::from_marker(CUSTODY_WORD_V2),
            DataClass::Restricted
        );
        assert_eq!(DataClass::from_marker("V2\n"), DataClass::Restricted);
        for job in ["20261223-000001-000000001", "20261222-235959-999999999"] {
            for tenant in ["research/dev", "default"] {
                let custody = JobCustody::of_markers(
                    job,
                    MarkerRead::Text(tenant),
                    MarkerRead::Text(CUSTODY_WORD_V2),
                );
                assert_eq!(custody.class, DataClass::Restricted, "{job} {tenant}");
                assert!(!custody.allows_off_box(), "{job} {tenant}");
            }
        }
    }

    const JOB: &str = "20270101-000000-000000001";
    const DB: &str = "/data/conversations.db";

    fn stat() -> StatIdentity {
        StatIdentity {
            dev: 1,
            ino: 2,
            size: 3,
            mtime_ns: 4,
        }
    }

    fn record(verdict: VerdictWord, reasons: Vec<Reason>) -> CustodyRecordV2 {
        CustodyRecordV2 {
            schema: CUSTODY_SCHEMA_V2.into(),
            judge: 1,
            resolver: 1,
            job_id: JOB.into(),
            tenant: "research/dev".into(),
            minted_unix: 0,
            verdict,
            reasons,
            base: LaunchBase::default(),
            inputs_digest: "0".repeat(64),
            grants: vec![Grant::OwnJob],
            reads: vec![],
            restriction_epoch: 0,
        }
    }

    fn reason(code: ReasonCode) -> Reason {
        Reason {
            code,
            origin: Some(Origin::Node { id: "0".into() }),
            pointer: "/data".into(),
        }
    }

    /// [`JobCustody::of_record`] over these reads of the four files.
    fn custody_of(
        record: MarkerRead<'_>,
        tenant: MarkerRead<'_>,
        log: MarkerRead<'_>,
        validated: MarkerRead<'_>,
        stat: &dyn Fn(&std::path::Path) -> StatRead,
    ) -> RecordCustody {
        let owned = |read: MarkerRead<'_>| match read {
            MarkerRead::Missing => FileRead::Missing,
            MarkerRead::Unreadable => FileRead::Unreadable,
            MarkerRead::Text(text) => FileRead::Text(text.to_string()),
        };
        let mut read = |file| {
            owned(match file {
                CustodyFile::Validated => validated,
                CustodyFile::Record => record,
                CustodyFile::Tenant => tenant,
                CustodyFile::Log => log,
            })
        };
        JobCustody::of_record(JOB, &mut read, stat)
    }

    fn validated(files: Vec<FileFingerprint>) -> String {
        serde_json::to_string(&CustodyValidated {
            schema: CUSTODY_VALIDATED_SCHEMA.into(),
            epochs: vec![StoreEpoch {
                path: DB.into(),
                epoch: 7,
                generation: None,
                history: None,
            }],
            files,
            jobs: vec![JOB.into()],
            validated_unix: 0,
        })
        .unwrap()
    }

    /// G15: a validation names the judge floor it was written under, and
    /// one written under another floor (a binary that raised it since, or
    /// one from before the floor was named) is stale: an upstream job below
    /// the new floor would otherwise leave its dependents admitted.
    #[test]
    fn a_validation_written_under_another_judge_floor_admits_nothing() {
        assert_eq!(
            CUSTODY_VALIDATED_SCHEMA,
            format!("blut.custody-validated/v2+judge{MIN_ACCEPTED_JUDGE}")
        );
        let open = serde_json::to_string(&record(VerdictWord::Open, vec![])).unwrap();
        let files = vec![FileFingerprint {
            path: DB.into(),
            stat: Some(stat()),
        }];
        let now = |path: &std::path::Path| {
            if path == std::path::Path::new(DB) {
                StatRead::Found(stat())
            } else {
                StatRead::Missing
            }
        };
        let under = |schema: &str| {
            let mut v: CustodyValidated = serde_json::from_str(&validated(files.clone())).unwrap();
            v.schema = schema.into();
            serde_json::to_string(&v).unwrap()
        };
        let current = under(CUSTODY_VALIDATED_SCHEMA);
        let admits = |validated: &str| {
            custody_of(
                MarkerRead::Text(&open),
                MarkerRead::Text("research/dev"),
                MarkerRead::Missing,
                MarkerRead::Text(validated),
                &now,
            )
        };
        assert!(admits(&current).allows_off_box());
        for other in [
            "blut.custody-validated/v2".to_string(),
            format!("blut.custody-validated/v2+judge{}", MIN_ACCEPTED_JUDGE + 1),
            format!("blut.custody-validated/v2+judge{}", MIN_ACCEPTED_JUDGE - 1),
        ] {
            let held = admits(&under(&other));
            assert!(!held.allows_off_box(), "{other}");
            assert!(held.awaits_sweep(), "{other}");
        }
    }

    /// Only the fully good case is Open; every way the sidecars cannot be
    /// sure the job is still open holds it (§9).
    #[test]
    fn of_record_table() {
        use MarkerRead::{Missing, Text, Unreadable};
        let open = serde_json::to_string(&record(VerdictWord::Open, vec![])).unwrap();
        let good_files = vec![
            FileFingerprint {
                path: DB.into(),
                stat: Some(stat()),
            },
            FileFingerprint {
                path: format!("{DB}-wal").into(),
                stat: None,
            },
        ];
        let good_validated = validated(good_files.clone());
        let now = |path: &std::path::Path| {
            if path == std::path::Path::new(DB) {
                StatRead::Found(stat())
            } else {
                StatRead::Missing
            }
        };
        let revoked = serde_json::to_string(&LogEntry::Revoked {
            at_unix: 1,
            epoch: 8,
            reasons: vec![reason(ReasonCode::RestrictedRecord)],
        })
        .unwrap();
        let resumed_open = serde_json::to_string(&LogEntry::Resumed {
            at_unix: 1,
            seq: 1,
            verdict: VerdictWord::Open,
            reasons: vec![],
        })
        .unwrap();
        let legacy_attested = serde_json::to_string(&LogEntry::Attested {
            at_unix: 1,
            note: "ok".into(),
            by: "owner".into(),
        })
        .unwrap();
        let restricted = serde_json::to_string(&record(
            VerdictWord::Restricted,
            vec![reason(ReasonCode::UnknownPath)],
        ))
        .unwrap();
        let mut other_job = record(VerdictWord::Open, vec![]);
        other_job.job_id = "20270101-000000-000000002".into();
        let other_job = serde_json::to_string(&other_job).unwrap();
        let mut v3 = record(VerdictWord::Open, vec![]);
        v3.schema = "blut.custody/v3".into();
        let v3 = serde_json::to_string(&v3).unwrap();
        let mut moved = good_files.clone();
        moved[0].stat = Some(StatIdentity { size: 4, ..stat() });
        let stale = validated(moved);
        let mut wal_now = good_files.clone();
        wal_now[1].stat = Some(stat());
        let wal_appeared = validated(wal_now);
        let empty = validated(vec![]);
        let uncovered = {
            let mut v: CustodyValidated = serde_json::from_str(&good_validated).unwrap();
            v.jobs.clear();
            serde_json::to_string(&v).unwrap()
        };
        let unknown_field = open.replacen('{', r#"{"extra":1,"#, 1);

        let mut old_judge = record(VerdictWord::Open, vec![]);
        old_judge.judge = MIN_ACCEPTED_JUDGE - 1;
        let old_judge = serde_json::to_string(&old_judge).unwrap();
        let rejudged = serde_json::to_string(&LogEntry::Rejudged {
            at_unix: 1,
            verdict: VerdictWord::Open,
            judge: MIN_ACCEPTED_JUDGE,
            by: "owner".into(),
            covers: 1,
            reasons: vec![],
        })
        .unwrap();
        // A tightening that gives no reasons, then an owner's Rejudged{open}:
        // the log is refused, and were it read, the tightening is hard.
        let silent_then_rejudged = [
            serde_json::to_string(&LogEntry::Tightened {
                at_unix: 1,
                cause: Cause::Spawn { seq: 1 },
                reasons: vec![],
            })
            .unwrap(),
            rejudged.clone(),
        ]
        .join("\n");
        let case =
            |record, tenant, log, validated| custody_of(record, tenant, log, validated, &now);
        let good = case(
            Text(&open),
            Text("research/dev\n"),
            Missing,
            Text(&good_validated),
        );
        assert!(good.allows_off_box());
        assert!(!good.awaits_sweep());
        assert_eq!(good.job().map(SidecarJob::id), Some(JOB));
        assert_eq!(good.class(), DataClass::Internal);
        assert!(
            case(
                Text(&open),
                Text("research/dev"),
                Text(&resumed_open),
                Text(&good_validated)
            )
            .allows_off_box()
        );
        // A record below the judge floor leaves once an accepted judge
        // rejudged it.
        assert!(
            case(
                Text(&old_judge),
                Text("research/dev"),
                Text(&rejudged),
                Text(&good_validated)
            )
            .allows_off_box()
        );

        for (why, custody) in [
            (
                "missing record",
                case(
                    Missing,
                    Text("research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "unreadable record",
                case(
                    Unreadable,
                    Text("research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "record does not parse",
                case(
                    Text("{"),
                    Text("research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "record has an unknown field",
                case(
                    Text(&unknown_field),
                    Text("research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "legacy job, even attested",
                case(
                    Missing,
                    Text("research/dev"),
                    Text(&legacy_attested),
                    Text(&good_validated),
                ),
            ),
            (
                "unknown schema",
                case(
                    Text(&v3),
                    Text("research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "another job's record",
                case(
                    Text(&other_job),
                    Text("research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "restricted verdict",
                case(
                    Text(&restricted),
                    Text("research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "judge below the floor",
                case(
                    Text(&old_judge),
                    Text("research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "a tightening without reasons, then rejudged open",
                case(
                    Text(&open),
                    Text("research/dev"),
                    Text(&silent_then_rejudged),
                    Text(&good_validated),
                ),
            ),
            (
                "tenant mismatch",
                case(
                    Text(&open),
                    Text("research/prod"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "restricted tenant",
                case(
                    Text(&open),
                    Text("clinical/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "non-canonical tenant",
                case(
                    Text(&open),
                    Text(" research/dev"),
                    Missing,
                    Text(&good_validated),
                ),
            ),
            (
                "missing tenant",
                case(Text(&open), Missing, Missing, Text(&good_validated)),
            ),
            (
                "log revoked",
                case(
                    Text(&open),
                    Text("research/dev"),
                    Text(&revoked),
                    Text(&good_validated),
                ),
            ),
            (
                "log does not parse",
                case(
                    Text(&open),
                    Text("research/dev"),
                    Text("{\n"),
                    Text(&good_validated),
                ),
            ),
            (
                "log unreadable",
                case(
                    Text(&open),
                    Text("research/dev"),
                    Unreadable,
                    Text(&good_validated),
                ),
            ),
            (
                "no custody-validated.json",
                case(Text(&open), Text("research/dev"), Missing, Missing),
            ),
            (
                "unreadable validation",
                case(Text(&open), Text("research/dev"), Missing, Unreadable),
            ),
            (
                "fingerprint mismatch",
                case(Text(&open), Text("research/dev"), Missing, Text(&stale)),
            ),
            (
                "a -wal appeared",
                case(
                    Text(&open),
                    Text("research/dev"),
                    Missing,
                    Text(&wal_appeared),
                ),
            ),
            (
                "a validation of nothing",
                case(Text(&open), Text("research/dev"), Missing, Text(&empty)),
            ),
            (
                "a validation that does not cover the job",
                case(Text(&open), Text("research/dev"), Missing, Text(&uncovered)),
            ),
        ] {
            assert!(!custody.allows_off_box(), "{why}");
            assert!(custody.job().is_none(), "{why}");
            assert_eq!(custody.class(), DataClass::Restricted, "{why}");
        }
        // A store that cannot be stat'ed is stale too.
        let unreadable = custody_of(
            Text(&open),
            Text("research/dev"),
            Missing,
            Text(&good_validated),
            &|_| StatRead::Unreadable,
        );
        assert!(!unreadable.allows_off_box());
    }

    /// A registry write changes the store's fingerprint (w1); its sweep then
    /// appends `Revoked` (w2) and rewrites the validation (w3). Wherever
    /// those land among the sidecar's reads, the job leaves only when the
    /// sidecar stat'ed the stores before the write: `of_record` reads the
    /// validation first, the log after it, and stats last (§9).
    #[test]
    fn of_record_reads_the_validation_first_and_stats_last() {
        use std::cell::{Cell, RefCell};
        let open = serde_json::to_string(&record(VerdictWord::Open, vec![])).unwrap();
        let before = stat();
        let after = StatIdentity { size: 9, ..stat() };
        let revoked = serde_json::to_string(&LogEntry::Revoked {
            at_unix: 1,
            epoch: 8,
            reasons: vec![reason(ReasonCode::RestrictedRecord)],
        })
        .unwrap();
        let validation = |stat| {
            validated(vec![FileFingerprint {
                path: DB.into(),
                stat: Some(stat),
            }])
        };
        // Step i is the i-th read, 4 the stat, 5 after it all; event k
        // happens just before step `at[k]`.
        let steps = CustodyFile::ORDER.len() + 2;
        let mut checked = 0;
        for w1 in 0..steps {
            for w2 in w1..steps {
                for w3 in w2..steps {
                    let at = [w1, w2, w3];
                    let step = Cell::new(0usize);
                    let world = RefCell::new((before, String::new(), validation(before)));
                    let happen = |now: usize| {
                        let mut world = world.borrow_mut();
                        if at[0] == now {
                            world.0 = after;
                        }
                        if at[1] == now {
                            world.1 = revoked.clone();
                        }
                        if at[2] == now {
                            world.2 = validation(after);
                        }
                    };
                    let mut order = Vec::new();
                    let mut read = |file| {
                        happen(step.get());
                        step.set(step.get() + 1);
                        order.push(file);
                        let world = world.borrow();
                        match file {
                            CustodyFile::Validated => FileRead::Text(world.2.clone()),
                            CustodyFile::Record => FileRead::Text(open.clone()),
                            CustodyFile::Tenant => FileRead::Text("research/dev".into()),
                            CustodyFile::Log if world.1.is_empty() => FileRead::Missing,
                            CustodyFile::Log => FileRead::Text(world.1.clone()),
                        }
                    };
                    let stats = Cell::new(0);
                    let now = |path: &std::path::Path| {
                        assert_eq!(step.get(), CustodyFile::ORDER.len(), "a stat before a read");
                        if stats.get() == 0 {
                            happen(step.get());
                        }
                        stats.set(stats.get() + 1);
                        assert_eq!(path, std::path::Path::new(DB));
                        StatRead::Found(world.borrow().0)
                    };
                    let custody = JobCustody::of_record(JOB, &mut read, &now);
                    happen(steps - 1);
                    assert_eq!(order, CustodyFile::ORDER);
                    let stat_before_the_write = w1 == steps - 1;
                    assert_eq!(custody.allows_off_box(), stat_before_the_write, "{at:?}");
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 56);
    }

    /// R1.8: an open `Rejudged` clears only the tightenings among the
    /// entries it judged (`covers`). One a runtime gate appended while the
    /// rejudge judged stands; before the fix it was cleared too.
    #[test]
    fn an_open_rejudge_clears_only_the_tightenings_it_covers() {
        use VerdictWord::{Open, Restricted};
        let tightened = LogEntry::Tightened {
            at_unix: 1,
            cause: Cause::Node { node: "n".into() },
            reasons: vec![reason(ReasonCode::Unjudgeable)],
        };
        let rejudged = |covers| LogEntry::Rejudged {
            at_unix: 2,
            verdict: Open,
            judge: MIN_ACCEPTED_JUDGE,
            by: "owner".into(),
            covers,
            reasons: vec![],
        };
        let open = record(Open, vec![]);
        // It judged the tightening: cleared.
        assert_eq!(
            effective(Some(&open), &[tightened.clone(), rejudged(1)]),
            Open
        );
        // The tightening was appended while it judged: it stands.
        assert_eq!(
            effective(Some(&open), &[tightened.clone(), rejudged(0)]),
            Restricted
        );
        // Two tightenings, the second concurrent: the second stands.
        assert_eq!(
            effective(
                Some(&open),
                &[tightened.clone(), tightened.clone(), rejudged(1)]
            ),
            Restricted
        );
        // A count past the entry itself reaches no further than it.
        assert_eq!(
            effective(Some(&open), &[rejudged(9), tightened.clone()]),
            Restricted
        );
        // A line without the count does not parse: the log fails closed.
        let line = serde_json::to_string(&rejudged(0)).unwrap();
        let old = line.replace(r#""covers":0,"#, "");
        assert_ne!(old, line);
        assert!(parse_log(&old).is_err());
    }

    /// The log only tightens; an owner act loosens only the reason kinds
    /// §5.3 allows, and never `marker`, `tenant`, `restricted-record` or
    /// `withheld-job`.
    #[test]
    fn effective_custody_only_tightens() {
        use ReasonCode as R;
        use VerdictWord::{Open, Restricted};
        let tightened = |code| LogEntry::Tightened {
            at_unix: 1,
            cause: Cause::Spawn { seq: 1 },
            reasons: vec![reason(code)],
        };
        let revoked = |code| LogEntry::Revoked {
            at_unix: 1,
            epoch: 2,
            reasons: vec![reason(code)],
        };
        let resumed = |verdict, codes: &[ReasonCode]| LogEntry::Resumed {
            at_unix: 1,
            seq: 1,
            verdict,
            reasons: codes.iter().map(|c| reason(*c)).collect(),
        };
        // Each covers every entry before it.
        let rejudged = |verdict, codes: &[ReasonCode]| LogEntry::Rejudged {
            at_unix: 1,
            verdict,
            judge: 2,
            by: "owner".into(),
            covers: u32::MAX,
            reasons: codes.iter().map(|c| reason(*c)).collect(),
        };
        let attested = LogEntry::Attested {
            at_unix: 1,
            note: "reviewed".into(),
            by: "owner".into(),
        };
        let open = record(Open, vec![]);
        let soft = record(Restricted, vec![reason(R::UnknownPath), reason(R::Bound)]);
        let hard = |code| record(Restricted, vec![reason(R::UnknownHash), reason(code)]);

        // Tightening, from an Open record.
        assert_eq!(effective(Some(&open), &[]), Open);
        for entry in [
            tightened(R::UnknownPath),
            revoked(R::Drifted),
            resumed(Restricted, &[R::Unjudgeable]),
        ] {
            assert_eq!(
                effective(Some(&open), std::slice::from_ref(&entry)),
                Restricted,
                "{entry:?}"
            );
            // An attestation does not undo a tightening.
            assert_eq!(
                effective(Some(&open), &[entry, attested.clone()]),
                Restricted
            );
        }
        assert_eq!(effective(Some(&open), &[resumed(Open, &[])]), Open);
        // A rejudge clears a tightening whose every reason is loosenable.
        assert_eq!(
            effective(
                Some(&open),
                &[tightened(R::UnknownHash), rejudged(Open, &[])]
            ),
            Open
        );
        assert_eq!(
            effective(
                Some(&open),
                &[rejudged(Open, &[]), tightened(R::UnknownHash)]
            ),
            Restricted
        );
        // A legacy job (no record) opens only on the owner's word.
        assert_eq!(effective(None, &[]), Restricted);
        assert_eq!(effective(None, &[rejudged(Open, &[])]), Restricted);
        assert_eq!(effective(None, std::slice::from_ref(&attested)), Open);
        assert_eq!(
            effective(None, &[attested.clone(), revoked(R::UnknownJob)]),
            Restricted
        );
        // Loosenable reasons: an attestation or a rejudge opens the record.
        assert_eq!(effective(Some(&soft), &[]), Restricted);
        assert_eq!(
            effective(Some(&soft), std::slice::from_ref(&attested)),
            Open
        );
        assert_eq!(effective(Some(&soft), &[rejudged(Open, &[])]), Open);
        assert_eq!(
            effective(Some(&soft), &[rejudged(Restricted, &[R::UnknownRemote])]),
            Restricted
        );
        // Never these, by any owner act, in the record or in the log.
        for code in [
            R::Marker,
            R::Tenant,
            R::RestrictedRecord,
            R::WithheldJob,
            R::Drifted,
            R::Unresolvable,
            R::Store,
        ] {
            assert!(!code.loosenable(), "{code:?}");
            let acts = [attested.clone(), rejudged(Open, &[]), attested.clone()];
            assert_eq!(effective(Some(&hard(code)), &acts), Restricted, "{code:?}");
            for entry in [tightened(code), revoked(code), resumed(Restricted, &[code])] {
                let log = [entry, rejudged(Open, &[]), attested.clone()];
                assert_eq!(effective(Some(&open), &log), Restricted, "{code:?}");
            }
            let log = [
                rejudged(Restricted, &[code]),
                rejudged(Open, &[]),
                attested.clone(),
            ];
            assert_eq!(effective(Some(&soft), &log), Restricted, "{code:?}");
        }
        for code in [
            R::UnknownPath,
            R::UnknownHash,
            R::UnknownJob,
            R::UnknownHandle,
            R::UnknownRemote,
            R::Unjudgeable,
            R::Bound,
        ] {
            assert!(code.loosenable(), "{code:?}");
        }

        // A tightening that gives no reasons is hard: no owner act clears
        // it, and the log refuses it as a record refuses a Restricted
        // verdict without reasons.
        let silent = [
            LogEntry::Tightened {
                at_unix: 1,
                cause: Cause::Spawn { seq: 1 },
                reasons: vec![],
            },
            LogEntry::Revoked {
                at_unix: 1,
                epoch: 2,
                reasons: vec![],
            },
            resumed(Restricted, &[]),
        ];
        for entry in silent {
            assert!(!entry.consistent(), "{entry:?}");
            let line = serde_json::to_string(&entry).unwrap();
            assert_eq!(parse_log(&line), Err(RecordError::Verdict), "{line}");
            let log = [entry, rejudged(Open, &[]), attested.clone()];
            assert_eq!(effective(Some(&open), &log), Restricted, "{log:?}");
        }
        let log = [rejudged(Restricted, &[]), rejudged(Open, &[])];
        assert_eq!(effective(Some(&soft), &log), Restricted);
        for entry in [
            rejudged(Restricted, &[]),
            rejudged(Open, &[R::UnknownPath]),
            resumed(Open, &[R::UnknownPath]),
        ] {
            assert!(!entry.consistent(), "{entry:?}");
            let line = serde_json::to_string(&entry).unwrap();
            assert_eq!(parse_log(&line), Err(RecordError::Verdict), "{line}");
        }
        for entry in [
            attested.clone(),
            rejudged(Open, &[]),
            resumed(Open, &[]),
            tightened(R::Marker),
        ] {
            assert!(entry.consistent(), "{entry:?}");
        }

        // The judge floor: a record an older judge wrote is Restricted until
        // an accepted judge rejudges it, and an attestation does not lift it.
        let by = |judge| LogEntry::Rejudged {
            at_unix: 1,
            verdict: Open,
            judge,
            by: "owner".into(),
            covers: u32::MAX,
            reasons: vec![],
        };
        let below = MIN_ACCEPTED_JUDGE - 1;
        let mut old = record(Open, vec![]);
        old.judge = below;
        let mut old_soft = soft.clone();
        old_soft.judge = below;
        for record in [&old, &old_soft] {
            assert_eq!(effective(Some(record), &[]), Restricted);
            assert_eq!(
                effective(Some(record), std::slice::from_ref(&attested)),
                Restricted
            );
            assert_eq!(effective(Some(record), &[by(below)]), Restricted);
            assert_eq!(effective(Some(record), &[by(MIN_ACCEPTED_JUDGE)]), Open);
        }
        // The latest judgement stands: an older judge's rejudge drops it.
        assert_eq!(effective(Some(&open), &[by(below)]), Restricted);
        assert_eq!(
            effective(Some(&old), &[by(MIN_ACCEPTED_JUDGE), by(below)]),
            Restricted
        );
    }

    /// The wire is the design's (§5.1), and a record whose verdict and
    /// reasons disagree is refused.
    #[test]
    fn the_record_wire() {
        let mut r = record(
            VerdictWord::Restricted,
            vec![reason(ReasonCode::UnknownHandle)],
        );
        r.grants = vec![
            Grant::Record {
                id: "d1".into(),
                sha256: "ab".into(),
            },
            Grant::Root("/usr".into()),
            Grant::OwnJob,
        ];
        r.reads = vec![
            Read::Path {
                value: "/srv/x".into(),
                stat: Some(stat()),
            },
            Read::Write {
                value: "/srv".into(),
                rest: "out/x".into(),
            },
        ];
        let json = serde_json::to_value(&r).unwrap();
        assert_eq!(
            json["grants"],
            serde_json::json!([{"record": {"id": "d1", "sha256": "ab"}}, {"root": "/usr"}, "self"])
        );
        assert_eq!(
            json["reads"][1],
            serde_json::json!({"kind": "write", "value": "/srv", "rest": "out/x"})
        );
        assert_eq!(
            json["reasons"][0],
            serde_json::json!({"code": "unknown-handle", "origin": {"source": "node", "id": "0"},
                               "pointer": "/data"})
        );
        assert_eq!(CustodyRecordV2::parse(&json.to_string()), Ok(r.clone()));
        r.reasons.clear();
        assert_eq!(
            CustodyRecordV2::parse(&serde_json::to_string(&r).unwrap()),
            Err(RecordError::Verdict)
        );
    }
}
