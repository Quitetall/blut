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

pub mod markers;
pub mod record;
pub mod schema;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub use blut_types::trust::{
    CUSTODY_INPUTS, CUSTODY_INPUTS_DIR, CUSTODY_INPUTS_SCHEMA_V2, CUSTODY_LOG, CUSTODY_RECORD,
    CUSTODY_REMOTE, CUSTODY_SCHEMA_V2, CUSTODY_VALIDATED, CUSTODY_VALIDATED_SCHEMA,
    CUSTODY_WORD_V2, Cause, CustodyRecordV2, CustodyValidated, FileFingerprint, Grant, LaunchBase,
    LogEntry, MarkerPart, Origin, Read, Reason, ReasonCode, StatIdentity, StoreEpoch, VerdictWord,
    effective,
};

use crate::tenant::Tenant;

/// The judge's version. A record judged by an older judge than
/// [`MIN_ACCEPTED_JUDGE`] counts as legacy (§12).
pub const JUDGE_VERSION: u32 = 1;

/// The oldest judge whose records are still read as v2 records.
pub const MIN_ACCEPTED_JUDGE: u32 = 1;

/// The resolver's version (`custody.json` `resolver`).
pub const RESOLVER_VERSION: u32 = 1;

/// The registry handle schemes, the one table every reader of a handle asks
/// (§3.3). Matched at any offset, in any case.
pub const HANDLE_SCHEMES: [&str; 4] = ["dataset://", "model://", "model-path://", "run://"];

/// A launch's full argument set: every value a stage may be handed, with
/// where it came from (§3.1).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LaunchInputs {
    pub values: Vec<(Origin, serde_json::Value)>,
}

impl LaunchInputs {
    /// Add `value` from `origin`.
    pub fn push(&mut self, origin: Origin, value: serde_json::Value) {
        self.values.push((origin, value));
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
    /// registry knows that begins with `prefix` (12 to 63 hex digits).
    fn hashes_known_with_prefix(&self, prefix: &str) -> crate::error::Result<Vec<String>>;

    /// Every registered record name and base name in `text`.
    fn names_in(&self, text: &str) -> crate::error::Result<Vec<NameMatch>>;
}

#[cfg(test)]
mod tests {
    use super::*;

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
