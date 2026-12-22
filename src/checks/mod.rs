// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Built-in `checks` cookbook (ADR 0091): data-quality / assertion PASSTHROUGH
//! stages.
//!
//! A check stage takes an input artifact, validates it, and:
//!   * on PASS — returns the input BYTE-IDENTICAL (same content hash), so a
//!     downstream node sees exactly what it would without the guard, and the
//!     content-addressed cache keys (ADR 0078) are unchanged;
//!   * on a BLOCK-severity breach — returns `StageError::Backend(StageFailure)`
//!     in the `checks` domain, FAILING the node so the executor never runs the
//!     downstream (fail-closed data-quality gate — the whole point);
//!   * on a WARN-severity breach — emits a `StageStep` breach event (recorded in
//!     lineage / `status.jsonl`) and PASSES THROUGH, so the DAG continues but the
//!     breach is on the record.
//!
//! Charter: checks are ORDINARY cookbook stages — no engine change. The block
//! path rides the existing `StageError` → downstream-skip machinery; the
//! passthrough output keeps cache keys identical. This is the standard `checks`
//! cookbook the way `p2p-smoke` is a built-in cookbook.
//!
//! # The input contract
//!
//! Both stages take and return [`JsonlArtifact`] (kind `checks.jsonl`), and a
//! graph kind-checks edges by exact kind. The engine is domain-agnostic and
//! cannot know a cookbook's own artifact types, so a check cannot sit directly
//! after a stage that emits another kind (for example the standard cookbook's
//! `dataset.jsonl`): `plan check` refuses that edge as a kind break. To guard a
//! cookbook's JSONL, either emit [`JsonlArtifact`] from the producing stage, or
//! add a one-line adapter stage that re-labels the file:
//!
//! ```
//! use async_trait::async_trait;
//! use blut::checks::JsonlArtifact;
//! use blut::framework::{Resource, Stage, StageContext, StageError};
//! # use blut::framework::{Artifact, ContentHash};
//! # #[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
//! # struct MyJsonl { path: std::path::PathBuf }
//! # impl Artifact for MyJsonl {
//! #     const KIND: &'static str = "my.jsonl";
//! #     const SCHEMA: u32 = 1;
//! #     fn content_hash(&self) -> ContentHash { ContentHash::hash_file(&self.path).unwrap() }
//! #     fn primary_path(&self) -> &std::path::Path { &self.path }
//! # }
//!
//! /// `my.jsonl` -> `checks.jsonl`: the same file, so `check_jsonl` can guard it.
//! struct ToChecks;
//!
//! #[async_trait]
//! impl Stage for ToChecks {
//!     const NAME: &'static str = "my_jsonl_to_checks";
//!     const SCHEMA: u32 = 1;
//!     const RESOURCES: &'static [Resource] = &[Resource::Cpu];
//!     type Input = MyJsonl;
//!     type Output = JsonlArtifact;
//!     type Args = ();
//!     async fn run(&self, _: &StageContext, input: MyJsonl, _: &()) -> Result<JsonlArtifact, StageError> {
//!         JsonlArtifact::from_file(&input.path)
//!             .map_err(|e| StageError::BadInput(format!("hash {}: {e}", input.path.display())))
//!     }
//! }
//! ```
//!
//! [`Assert`] compares the literal `actual` it is given; the engine does not
//! read a stage's emitted metrics into it.
//!
//! # `check_jsonl` line checks
//!
//! A plan's `check_jsonl` resolves to [`CheckJsonlLines`], which besides the
//! row-count bounds (`min_rows`, `max_rows`) can check every row (ADR 0091's
//! `check_jsonl{schema, min_rows, max_rows, required_fields}`):
//!
//! ```json
//! { "min_rows": 1000,
//!   "required_fields": ["id", "text"],
//!   "schema": { "id": "integer",
//!               "text": "string",
//!               "label": { "type": "string", "nullable": true, "optional": true } },
//!   "max_reported": 10 }
//! ```
//!
//! **`schema`** maps a top-level field name to its rule. A rule is a type name,
//! or an object `{"type": T, "nullable": bool, "optional": bool}` (both flags
//! default to `false`; no other keys are accepted). `T` is one of:
//!
//! | type | a value matches when it is |
//! |---|---|
//! | `string` | a JSON string |
//! | `number` | any JSON number |
//! | `integer` | a JSON number with no fractional part (`3` and `3.0`, as JSON Schema counts them; not `3.5`) |
//! | `boolean` | `true` or `false` |
//! | `object` | a JSON object (its contents are not checked) |
//! | `array` | a JSON array (its elements are not checked) |
//! | `null` | `null` |
//!
//! A schema field must be present unless it is `optional`, and must not be
//! `null` unless it is `nullable` (or of type `null`). Fields the schema does
//! not name are not checked. Names are top-level keys taken literally: `a.b` is
//! the key `"a.b"`, not a path. With `schema` set, even to `{}`, every row must
//! be a JSON object.
//!
//! **`required_fields`** lists keys every row must carry, non-`null` unless
//! `schema` allows `null` for that field. Listing a field here makes it
//! required even if `schema` marks it `optional`: the two arguments are
//! separate constraints and both must hold.
//!
//! **Breaches.** Each row is checked in this order and stops at its first
//! problem, so a row is counted once: it must be valid JSON
//! (`DATA_QUALITY_INVALID_JSON`; a line that is not UTF-8 counts as invalid),
//! then a JSON object (`DATA_QUALITY_SCHEMA`), then carry each required field
//! in the order listed (`DATA_QUALITY_MISSING_FIELD`), then match each schema
//! rule in name order (absent and not `optional` ⇒ `DATA_QUALITY_MISSING_FIELD`,
//! wrong type or a disallowed `null` ⇒ `DATA_QUALITY_SCHEMA`). The whole file is
//! read: every breaching row is counted, and each breach code names its first
//! `max_reported` rows by line number and field. The default is 10 and the
//! ceiling 1000; the first breaching row is always named, so `0` acts as `1`.
//!
//! Line numbers are 1-based physical lines of the file, blank lines included,
//! so they match an editor or `sed -n '<N>p'`. Blank lines (empty or whitespace
//! only) are not rows: they are skipped by the row count and by the line checks
//! alike, so the rows counted are exactly the rows checked. An empty file has
//! no rows to break a rule, so only `min_rows` can refuse it.
//!
//! Memory is bounded by the longest line, not by the file: the scan holds one
//! line and its parsed value at a time, plus the rows named in the breach
//! message. A file with no newlines is one line, and is read whole.
//!
//! The row-count bounds are checked first, then the line checks. Under `block`
//! the first failing one is the node's failure: a line-check failure carries the
//! code of the earliest breaching line, and its message summarizes every
//! code found. Under `warn` each failing bound, and each line-breach code, is
//! its own breach event, and the input passes through. A breach message names
//! line numbers, field names from the args and JSON type names only, never a
//! row's contents.
//!
//! Without `schema` and `required_fields` the stage counts rows exactly as it
//! always has: no line is parsed, so a row that is not JSON is still a row.
//!
//! The arguments are validated when a plan is built (`plan check`, a `.toml`,
//! `.json` or `.star` recipe): an unknown type, an empty field name, a
//! repeated field in `required_fields` or an unknown key in a rule is refused
//! before any stage runs.
//!
//! `check_tensor_stats` from ADR 0091 is not here: the engine has no tensor
//! artifact type for it to check yet.
//!
//! # Two Rust types, one stage
//!
//! [`CheckJsonl`] and [`CheckJsonlArgs`] are the row-count stage as published:
//! `CheckJsonlArgs` is a struct every field of which a caller may name, so it
//! cannot gain a field without breaking that caller. They stay as they were,
//! and delegate to [`CheckJsonlLines`], the stage registered as `check_jsonl`.
//! New arguments go on [`CheckJsonlLinesArgs`], which is `#[non_exhaustive]`
//! for that reason. Both stages share a name, schema and artifact kinds, and
//! args that name only the row bounds mean the same to either. A Rust caller
//! wanting line checks uses `CheckJsonlLines`: `CheckJsonl` has no such args.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::framework::artifact::{Artifact, ContentHash};
use crate::framework::cookbook::{Catalog, Cookbook};
use crate::framework::error::StageError;
use crate::framework::error_domain::{ErrorDomain, ErrorDomainDef, Severity, StageFailure};
use crate::framework::resource::Resource;
use crate::framework::stage::{ErasedStageCtor, Stage, StageContext, StageExecutionBoundary};
use crate::framework::status::StageEvent;
use crate::recipes::recipe::RecipeDef;

mod assert;
mod jsonl;
mod lines;
mod report;

pub use assert::*;
pub use jsonl::*;
use lines::*;
pub use report::*;

// ── error domain ───────────────────────────────────────────────────

/// The `checks` cookbook's data-quality error catalog (ADR 0091). The ADR refers
/// to this loosely as "ErrorDomain::DataQuality"; `ErrorDomain` is a per-cookbook
/// catalog (a trait, not an enum), so it materialises as the `checks` domain
/// whose codes are all data-quality breaches.
pub struct ChecksErrorDomain;

impl ErrorDomain for ChecksErrorDomain {
    const NAME: &'static str = "checks";
    const CODES: &[(&'static str, &'static str)] = &[
        (
            "DATA_QUALITY_MIN_ROWS",
            "jsonl row count below the required minimum",
        ),
        (
            "DATA_QUALITY_MAX_ROWS",
            "jsonl row count above the allowed maximum",
        ),
        (
            "DATA_QUALITY_INVALID_JSON",
            "a jsonl row is not valid JSON (or not UTF-8)",
        ),
        (
            "DATA_QUALITY_MISSING_FIELD",
            "a jsonl row lacks a required field, or carries it as null",
        ),
        (
            "DATA_QUALITY_SCHEMA",
            "a jsonl row is not an object, or a field does not match its schema type",
        ),
        (
            "ASSERT_FAILED",
            "a numeric assertion predicate did not hold",
        ),
    ];
}

crate::register_error_domain!(ChecksErrorDomain);

/// The domain string every check `StageFailure` carries.
const DOMAIN: &str = "checks";

// ── breach policy ──────────────────────────────────────────────────

/// How a check treats a breach. `Block` fails the node (fail-closed — the
/// executor skips every downstream); `Warn` records a lineage breach event and
/// passes through so the DAG continues.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum OnBreach {
    #[default]
    Block,
    Warn,
}

/// Apply the breach policy. `Block` → a `checks`-domain `StageFailure` (fails the
/// node, downstream skipped). `Warn` → emit a lineage breach event + `Ok(())` to
/// continue. Returns `Err` only for the fail-closed path.
fn handle_breach(
    ctx: &StageContext,
    stage: &'static str,
    code: &'static str,
    on_breach: OnBreach,
    detail: String,
    context: &[(&'static str, String)],
) -> Result<(), StageError> {
    match on_breach {
        OnBreach::Block => {
            let mut f = StageFailure::new(code, DOMAIN)
                .severity(Severity::Major)
                .stage(stage);
            for (k, v) in context {
                f = f.context(*k, v.clone());
            }
            Err(StageError::Backend(f.into_error(detail)))
        }
        OnBreach::Warn => {
            tracing::warn!(target: "checks", stage, code, %detail, "data-quality WARN breach (continuing)");
            // Best-effort lineage breach row; a dropped receiver is not fatal
            // (a check with no subscribers still passes through correctly).
            let _ = ctx.status_tx.send(StageEvent::StageStep {
                node_idx: ctx.node_idx,
                stage_name: stage.to_string(),
                update: serde_json::json!({
                    "checks_breach": {
                        "code": code,
                        "severity": "warn",
                        "detail": detail,
                        "context": context
                            .iter()
                            .map(|(k, v)| (k.to_string(), v.clone()))
                            .collect::<Vec<_>>(),
                    }
                }),
            });
            Ok(())
        }
    }
}

// ── cookbook ───────────────────────────────────────────────────────

/// The built-in `checks` cookbook: `check_jsonl` + `assert` passthrough guards
/// and the `checks` error domain.
pub struct ChecksCookbook;

impl Cookbook for ChecksCookbook {
    fn name(&self) -> &'static str {
        "checks"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }
    fn identity(&self) -> Option<crate::framework::code_identity::BuildIdentity> {
        Some(crate::framework::code_identity::BuildIdentity::engine())
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static S: &[(&str, ErasedStageCtor)] = &[
            (CHECK_JSONL, || std::sync::Arc::new(CheckJsonlLines)),
            (ASSERT, || std::sync::Arc::new(Assert)),
        ];
        S
    }
    fn error_domains(&self) -> &'static [&'static ErrorDomainDef] {
        static DOMAINS: &[&ErrorDomainDef] = &[&ERROR_DOMAIN_DEF];
        DOMAINS
    }
}

/// Register the built-in `checks` cookbook into `reg`.
pub fn register(reg: &mut Catalog) {
    reg.register(Box::new(ChecksCookbook));
}

// ── tests ──────────────────────────────────────────────────────────

#[cfg(test)]
mod contract_tests {
    use super::JsonlArtifact;
    use crate::framework::{Artifact, ContentHash};

    #[test]
    fn from_file_hashes_the_bytes_it_points_at() {
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("rows.jsonl");
        std::fs::write(&path, "{}\n{}\n").unwrap();
        let a = JsonlArtifact::from_file(&path).unwrap();
        assert_eq!(a.primary_path(), path.as_path());
        assert_eq!(a.content_hash(), ContentHash::hash_file(&path).unwrap());
        assert!(JsonlArtifact::from_file(td.path().join("missing.jsonl")).is_err());
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod line_check_tests;
