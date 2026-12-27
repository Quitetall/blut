// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A launch's custody: what it was judged on, its verdict, and the records
//! that keep both (docs/EXPORT_BOUNDARY.md §3–§5).
//!
//! - [`LaunchInputs`] is a launch's full argument set, each value with its
//!   [`Origin`] (§3.1).
//! - The judge resolves every leaf through an [`Authorities`] (the stores'
//!   side) into reads, grants and a [`Verdict`] ([`Judgement`], §3.3–§3.5).
//! - [`record::record_launch`] is the only writer of a job's
//!   `custody.json`, its inputs and its markers, and returns the
//!   [`CustodyReceipt`] a run start requires (§4.1, §5).
//! - [`markers`] is the one restriction-marker classifier (§3.3), shared
//!   with the registry.
//! - [`schema`] is the registry's and the lineage index's custody DDL (§5.5,
//!   §5.6).
//!
//! The wire types (the v2 record, its log, `effective`) live in
//! `blut_types::trust`, so the sidecars read records without the engine.

pub mod attest;
mod config_files;
mod engine_fields;
pub mod env;
mod forms;
pub mod gate;
pub mod inputs;
pub mod judge;
pub mod markers;
pub mod names;
pub mod record;
mod resolve;
pub mod roots;
pub mod schema;
mod shell;
mod spans;
pub mod sweep;
mod walk;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub use blut_types::trust::{
    CUSTODY_INPUTS, CUSTODY_INPUTS_DIR, CUSTODY_INPUTS_SCHEMA_V2, CUSTODY_LOG, CUSTODY_RECORD,
    CUSTODY_REMOTE, CUSTODY_SCHEMA_V2, CUSTODY_VALIDATED, CUSTODY_VALIDATED_SCHEMA,
    CUSTODY_WORD_V2, Cause, CustodyRecordV2, CustodyValidated, FileFingerprint, Grant, LaunchBase,
    LogEntry, MIN_ACCEPTED_JUDGE, MarkerPart, Origin, Read, Reason, ReasonCode, StatIdentity,
    StoreEpoch, VerdictWord, effective,
};

pub use env::StageEnv;
pub use judge::{Bounds, JudgeBase, judge_launch};
pub use names::NameIndex;

use crate::tenant::Tenant;

/// The judge's version. A record judged by an older judge than
/// [`MIN_ACCEPTED_JUDGE`] (in `blut_types::trust`, so the sidecars hold to
/// it too) is Restricted until rejudged (§12).
pub const JUDGE_VERSION: u32 = 1;

const _: () = assert!(MIN_ACCEPTED_JUDGE <= JUDGE_VERSION);

/// The resolver's version (`custody.json` `resolver`).
pub const RESOLVER_VERSION: u32 = 1;

/// The registry handle schemes, the one table every reader of a handle asks
/// (§3.3): the run scheme before 0.4 (`experiment://`), which the engine
/// still resolves, among them. Matched at any offset, in any case.
pub const HANDLE_SCHEMES: [&str; 5] = [
    "dataset://",
    "model://",
    "model-path://",
    crate::experiment_registry::RUN_SCHEME,
    crate::experiment_registry::LEGACY_RUN_SCHEME,
];

/// A launch's full argument set: every value a stage may be handed, with
/// where it came from (§3.1).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LaunchInputs {
    pub values: Vec<(Origin, serde_json::Value)>,
    /// The registered stage whose args a value is, by its index in
    /// `values`: set only by the engine, from the compiled plan, for a plan
    /// node's own args. The judge reads a command node's engine-owned
    /// fields only from a value whose stage is a command stage
    /// (`engine_fields`, §3.3); a value with none is judged leaf by leaf.
    pub stages: BTreeMap<usize, String>,
}

impl LaunchInputs {
    /// Add `value` from `origin`.
    pub fn push(&mut self, origin: Origin, value: serde_json::Value) {
        self.values.push((origin, value));
    }

    /// Add `value` from `origin`, the args of the registered stage `stage`
    /// when it is one.
    pub fn push_staged(&mut self, origin: Origin, value: serde_json::Value, stage: Option<&str>) {
        if let Some(stage) = stage {
            self.stages.insert(self.values.len(), stage.to_string());
        }
        self.values.push((origin, value));
    }

    /// The registered stage whose args value `index` is, when the engine
    /// recorded one.
    pub fn stage(&self, index: usize) -> Option<&str> {
        self.stages.get(&index).map(String::as_str)
    }

    /// Add every value of `other`, with its stage.
    pub fn append(&mut self, other: LaunchInputs) {
        let offset = self.values.len();
        self.stages.extend(
            other
                .stages
                .into_iter()
                .map(|(index, stage)| (index + offset, stage)),
        );
        self.values.extend(other.values);
    }
}

/// A launch's verdict (§3.5).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Open,
    Restricted(Vec<Reason>),
}

impl Verdict {
    /// The word a record spells it with.
    pub fn word(&self) -> VerdictWord {
        match self {
            Self::Open => VerdictWord::Open,
            Self::Restricted(_) => VerdictWord::Restricted,
        }
    }

    /// Its reasons (none when Open).
    pub fn reasons(&self) -> &[Reason] {
        match self {
            Self::Open => &[],
            Self::Restricted(reasons) => reasons,
        }
    }

    /// The line every launch prints on stderr (§3.5).
    pub fn stderr_line(&self, job_id: &str) -> String {
        match self {
            Self::Open => "custody: open".to_string(),
            Self::Restricted(reasons) => {
                let first: Vec<String> = reasons
                    .iter()
                    .take(3)
                    .map(|reason| {
                        serde_json::to_value(reason.code)
                            .ok()
                            .and_then(|code| code.as_str().map(str::to_string))
                            .unwrap_or_default()
                    })
                    .collect();
                format!(
                    "custody: restricted ({}; blut export why {job_id})",
                    first.join(", ")
                )
            }
        }
    }
}

/// The class the judge gave one leaf, by its JSON pointer into the inputs
/// (§3.3, §5.2).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "class", rename_all = "kebab-case", deny_unknown_fields)]
pub enum LeafClass {
    /// A single word that names nothing.
    Token,
    /// Several words that name nothing.
    Text,
    /// The reads it names.
    Reads { reads: Vec<Read> },
    /// An engine-owned field (§3.3) that names something, or that cannot
    /// be judged: the engine alone reads it, so it restricts nothing, but
    /// no export shows it.
    Engine,
}

/// What the judge found for one launch: its verdict, the grants and reads
/// behind it, and each leaf's class keyed by `<origin index><pointer>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Judgement {
    pub verdict: Verdict,
    pub grants: Vec<Grant>,
    pub reads: Vec<Read>,
    pub leaves: BTreeMap<String, LeafClass>,
}

/// Proof that a launch's custody record was written: only
/// [`record::record_launch`] returns one, and a run start takes it (§4.1).
#[derive(Debug)]
pub struct CustodyReceipt {
    job_id: String,
    record_digest: String,
    verdict: VerdictWord,
}

impl CustodyReceipt {
    /// The job whose record was written.
    pub fn job_id(&self) -> &str {
        &self.job_id
    }

    /// The SHA-256 of the `custody.json` bytes written.
    pub fn record_digest(&self) -> &str {
        &self.record_digest
    }

    /// The verdict recorded.
    pub fn verdict(&self) -> VerdictWord {
        self.verdict
    }
}

/// The job a judgement is for: its own directory is open to it (`self`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobScope {
    pub job_id: String,
    pub job_dir: PathBuf,
}

/// What the stores answer about one read (§3.4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    /// The read is open, and why.
    Open(Grant),
    /// It is not, and why.
    Withheld(ReasonCode),
}

/// A registered name a handle's text begins with (the longest wins), and
/// the reads it resolves to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HandleMatch {
    /// How many bytes of the text after the scheme the name takes.
    pub len: usize,
    pub reads: Vec<Read>,
}

/// A registered record name found in running text (§3.3), as a byte span.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NameMatch {
    pub start: usize,
    pub end: usize,
    pub record_id: String,
}

/// The stores' side of the judge: the resolver asks, the predicate answers
/// (§3.4, §6). Every method fails with an error only when a store cannot be
/// read; the judge then makes the launch Restricted (`store`).
pub trait Authorities {
    /// An existing canonical path: a record, open-root or job grant, and
    /// nothing refused at, inside or around it.
    fn path(&self, path: &Path, scope: &JobScope) -> crate::error::Result<Answer>;

    /// An absent span: the existing canonical ancestor and the rest.
    fn write_target(
        &self,
        ancestor: &Path,
        rest: &str,
        scope: &JobScope,
    ) -> crate::error::Result<Answer>;

    /// Another job, by id.
    fn job(&self, id: &str, scope: &JobScope) -> crate::error::Result<Answer>;

    /// A content hash (64 lowercase hex digits).
    fn hash(&self, hash: &str) -> crate::error::Result<Answer>;

    /// A registry record or pin, by id.
    fn record(&self, id: &str) -> crate::error::Result<Answer>;

    /// A registered model, by hash, as the launch tenant sees it.
    fn model(&self, tenant: &Tenant, hash: &str) -> crate::error::Result<Answer>;

    /// A remote URL.
    fn url(&self, url: &str) -> crate::error::Result<Answer>;

    /// The registered name `rest` (the text after `scheme`) begins with, in
    /// the launch tenant; `None` when it begins none.
    fn handle(
        &self,
        scheme: &str,
        rest: &str,
        tenant: &Tenant,
    ) -> crate::error::Result<Option<HandleMatch>>;

    /// Every hash the lineage index, the dataset registry or the model
    /// registry knows, or an artifact sidecar in the job directories holds
    /// (a running job's, which no index holds yet), that begins with
    /// `prefix` (12 to 63 hex digits): every hash `blut artifact inspect`
    /// could resolve it to.
    fn hashes_known_with_prefix(&self, prefix: &str) -> crate::error::Result<Vec<String>>;

    /// Every job id the job store holds that begins with `prefix` (the
    /// start of a job id, `jobs::JOB_PREFIX_MIN` to 24 characters), as
    /// `jobs::resolve_job_id` would resolve it (§3.3 item 3).
    fn jobs_with_prefix(&self, prefix: &str) -> crate::error::Result<Vec<String>>;

    /// Every span of `text` that names a registry record, by each spelling
    /// [`record_spellings`] gives for it: its name, its name before `@`,
    /// its id, each source id it declares and the base name of its path,
    /// matched without case at word boundaries, multi-word names included
    /// (§3.3 item 5). The test-only `custody::conformance::names_in_misses`
    /// checks an implementation against that rule.
    fn names_in(&self, text: &str) -> crate::error::Result<Vec<NameMatch>>;
}

/// Every spelling that names `record` in running text (§3.3 item 5): its
/// name, its name before `@`, its id, each source id its metadata declares
/// (`sources[*].id`, read leniently: a declaration the registry would
/// refuse still names its ids) and the base name of its path. The launch
/// judge's name index and the export's token check (§7.2) both build from
/// this; an empty spelling is left out.
pub fn record_spellings(record: &crate::datasets_db::DatasetRecord) -> Vec<String> {
    let mut spellings = vec![record.name.clone(), record.id.clone()];
    if let Some((before, _)) = record.name.split_once('@') {
        spellings.push(before.to_string());
    }
    if let Some(metadata) = record.metadata.as_deref()
        && let Ok(serde_json::Value::Object(metadata)) = serde_json::from_str(metadata)
        && let Some(serde_json::Value::Array(sources)) =
            metadata.get(crate::dataset_sources::SOURCES_KEY)
    {
        spellings.extend(
            sources
                .iter()
                .filter_map(|source| source.get("id")?.as_str().map(str::to_string)),
        );
    }
    if let Some(base) = record
        .source_path
        .file_name()
        .and_then(|name| name.to_str())
    {
        spellings.push(base.to_string());
    }
    spellings.retain(|spelling| !spelling.trim().is_empty());
    spellings.sort();
    spellings.dedup();
    spellings
}

/// The conformance check every [`Authorities`] implementation runs in its
/// tests: whatever else it answers, its `names_in` must find a record by
/// each of its spellings.
#[cfg(test)]
pub(crate) mod conformance {
    use super::{Authorities, record_spellings};
    use crate::datasets_db::DatasetRecord;

    /// Each spelling of `record` that `authorities.names_in` does not find
    /// as that record's span, alone, inside prose, in another case and as a
    /// JSON value's text. `authorities` must know `record`.
    pub(crate) fn names_in_misses(
        authorities: &dyn Authorities,
        record: &DatasetRecord,
    ) -> Vec<String> {
        let mut misses = Vec::new();
        for spelling in record_spellings(record) {
            let upper = spelling.to_uppercase();
            let texts = [
                (spelling.clone(), 0),
                (format!("read {spelling} first"), 5),
                (format!("read {upper} first"), 5),
                (format!(r#"{{"dataset_id":"{spelling}"}}"#), 15),
            ];
            for (text, start) in texts {
                let end = start + spelling.len();
                let found = authorities.names_in(&text).is_ok_and(|matches| {
                    matches
                        .iter()
                        .any(|m| m.record_id == record.id && m.start <= start && m.end >= end)
                });
                if !found {
                    misses.push(format!("{spelling} in {text}"));
                }
            }
        }
        misses
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datasets_db::DatasetRecord;

    fn ward() -> DatasetRecord {
        DatasetRecord {
            id: "3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f".into(),
            name: "Ward 7 ICU@v2".into(),
            kind: "edf".into(),
            source_path: "/srv/data/ward7-icu.edf".into(),
            sha256: "a".repeat(64),
            n_examples: 1,
            n_tokens: None,
            created_at: 0,
            metadata: Some(
                r#"{"clinical":true,"sources":[{"id":"chbmit","licence":"x"},{"id":"tuh-eeg"}]}"#
                    .into(),
            ),
        }
    }

    /// An [`Authorities`] whose `names_in` matches `spellings` of one
    /// record, without case; every other question is a store error.
    struct Names {
        record: DatasetRecord,
        spellings: fn(&DatasetRecord) -> Vec<String>,
    }

    impl Authorities for Names {
        fn path(&self, _: &Path, _: &JobScope) -> crate::error::Result<Answer> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn write_target(&self, _: &Path, _: &str, _: &JobScope) -> crate::error::Result<Answer> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn job(&self, _: &str, _: &JobScope) -> crate::error::Result<Answer> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn hash(&self, _: &str) -> crate::error::Result<Answer> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn record(&self, _: &str) -> crate::error::Result<Answer> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn model(&self, _: &Tenant, _: &str) -> crate::error::Result<Answer> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn url(&self, _: &str) -> crate::error::Result<Answer> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn handle(
            &self,
            _: &str,
            _: &str,
            _: &Tenant,
        ) -> crate::error::Result<Option<HandleMatch>> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn hashes_known_with_prefix(&self, _: &str) -> crate::error::Result<Vec<String>> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn jobs_with_prefix(&self, _: &str) -> crate::error::Result<Vec<String>> {
            Err(crate::error::TrainError::other("no store"))
        }
        fn names_in(&self, text: &str) -> crate::error::Result<Vec<NameMatch>> {
            let lower = text.to_lowercase();
            let mut found = Vec::new();
            for spelling in (self.spellings)(&self.record) {
                let spelling = spelling.to_lowercase();
                found.extend(lower.match_indices(&spelling).map(|(start, _)| NameMatch {
                    start,
                    end: start + spelling.len(),
                    record_id: self.record.id.clone(),
                }));
            }
            Ok(found)
        }
    }

    /// §3.3 item 5: a record is named by its name, its name before `@`, its
    /// id (a UUID, which no hex rule catches), each source id it declares
    /// and its path's base name; an Authorities that finds only names and
    /// base names fails the conformance check on the rest.
    #[test]
    fn names_in_finds_ids_name_prefixes_and_source_ids() {
        let record = ward();
        assert_eq!(
            record_spellings(&record),
            [
                "3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f",
                "Ward 7 ICU",
                "Ward 7 ICU@v2",
                "chbmit",
                "tuh-eeg",
                "ward7-icu.edf",
            ]
        );
        let full = Names {
            record: record.clone(),
            spellings: record_spellings,
        };
        assert_eq!(
            conformance::names_in_misses(&full, &record),
            Vec::<String>::new()
        );

        // The contract this replaced: names and base names only.
        let names_only = Names {
            record: record.clone(),
            spellings: |record| {
                let base = record.source_path.file_name().unwrap().to_str().unwrap();
                vec![record.name.clone(), base.to_string()]
            },
        };
        let misses = conformance::names_in_misses(&names_only, &record);
        for spelling in [
            "3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f in",
            "chbmit in",
            "tuh-eeg in",
            "Ward 7 ICU in",
        ] {
            assert!(
                misses.iter().any(|miss| miss.starts_with(spelling)),
                "{spelling}: {misses:#?}"
            );
        }
        // Unparseable metadata names no source; an empty name is no spelling.
        let mut bare = ward();
        bare.metadata = Some("{".into());
        bare.name = "@v1".into();
        assert_eq!(
            record_spellings(&bare),
            [
                "3f2a9c1e-7b4d-4e8a-9c2f-1a2b3c4d5e6f",
                "@v1",
                "ward7-icu.edf"
            ]
        );
    }

    #[test]
    fn the_verdict_line_names_three_reasons() {
        let reason = |code| Reason {
            code,
            origin: None,
            pointer: String::new(),
        };
        assert_eq!(Verdict::Open.stderr_line("j"), "custody: open");
        let restricted = Verdict::Restricted(vec![
            reason(ReasonCode::UnknownPath),
            reason(ReasonCode::Marker),
            reason(ReasonCode::Bound),
            reason(ReasonCode::Store),
        ]);
        assert_eq!(
            restricted.stderr_line("20270101-000000-000000001"),
            "custody: restricted (unknown-path, marker, bound; \
             blut export why 20270101-000000-000000001)"
        );
        assert_eq!(restricted.word(), VerdictWord::Restricted);
        assert_eq!(restricted.reasons().len(), 4);
    }
}
