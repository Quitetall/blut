// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch judge (docs/EXPORT_BOUNDARY.md §3).
//!
//! PLACEHOLDER until the resolver package lands its judge here, with the
//! same API ([`JudgeBase`], [`Bounds`], [`judge_launch`]). It resolves no
//! path, so it opens only what needs no path resolving: a launch is Open
//! when its tenant is open, no marker is set, and every string leaf and
//! object key of every origin is a single word (§3.3) that names no file or
//! directory under any base (§3.2) and is not hash-shaped, and every job id
//! and registry name such a word holds (§3.3 items 3 and 5) is one the
//! stores answer Open for. Anything else is Restricted (`tenant`, `marker`,
//! the stores' code, `store` or `unjudgeable`), which fails closed: such a
//! launch runs, but nothing of it leaves the box.

use std::collections::BTreeMap;
use std::time::Duration;

use super::{
    Answer, Authorities, Grant, JobScope, Judgement, LaunchBase, LaunchInputs, LeafClass, Read,
    Reason, ReasonCode, Verdict,
};
use crate::tenant::Tenant;

/// The judge's bounds (§3.6). Past any of them the launch is Restricted
/// (`bound`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// Bytes of string leaves, keys included, over every origin.
    pub string_bytes: usize,
    /// Leaves, over every origin.
    pub leaves: usize,
    /// Candidate spans the finders may produce.
    pub candidates: usize,
    /// Nesting depth of a value.
    pub depth: usize,
    /// Forms of one leaf.
    pub forms: usize,
    /// How long the judge may take.
    pub deadline: Duration,
}

impl Bounds {
    /// The bounds of §3.6: 16 MiB of strings, 65,536 leaves and candidate
    /// spans, depth 256, 16 forms per leaf, 30 s.
    pub const DEFAULT: Self = Self {
        string_bytes: 16 * 1024 * 1024,
        leaves: 65_536,
        candidates: 65_536,
        depth: 256,
        forms: 16,
        deadline: Duration::from_secs(30),
    };
}

impl Default for Bounds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What a launch is judged in (§3.2).
#[derive(Clone, Copy, Debug)]
pub struct JudgeBase<'a> {
    /// The bases recorded in `custody.json`: the working directory, home,
    /// GUI workspace and node working directories.
    pub launch: &'a LaunchBase,
    /// The stage environment, for `$NAME`: the launch environment plus the
    /// run-facts variables. Never recorded.
    pub env: &'a BTreeMap<String, String>,
    /// The job judged; its own directory is a base and is open to it.
    pub scope: &'a JobScope,
    pub bounds: Bounds,
}

/// The JSON pointer an object key's leaf is recorded at: its member's
/// pointer followed by `~key`. No member pointer ends that way, because a
/// `~` in a pointer is always escaped as `~0` or `~1`.
pub fn key_pointer(member: &str) -> String {
    format!("{member}~key")
}

/// Judge one launch: its verdict, its grants and reads, and the class of
/// each leaf of `inputs`, keyed by `/<input index><JSON pointer>` (§3.3,
/// §5.2). `tenant` is the launch tenant; `stores` answers for the
/// registries, the lineage index and the jobs.
pub fn judge_launch(
    base: &JudgeBase<'_>,
    inputs: &LaunchInputs,
    tenant: &Tenant,
    stores: &dyn Authorities,
) -> Judgement {
    let mut judge = Placeholder {
        stores,
        scope: base.scope,
        reasons: Vec::new(),
        grants: Vec::new(),
        reads: Vec::new(),
        leaves: BTreeMap::new(),
    };
    if tenant.is_restricted() {
        judge.reasons.push(Reason {
            code: ReasonCode::Tenant,
            origin: None,
            pointer: String::new(),
        });
    }
    let mut bases: Vec<&std::path::Path> =
        vec![base.launch.cwd.as_path(), base.scope.job_dir.as_path()];
    bases.extend(base.launch.workspace.as_deref());
    bases.extend(
        base.launch
            .node_cwds
            .iter()
            .map(std::path::PathBuf::as_path),
    );
    for (index, (origin, value)) in inputs.values.iter().enumerate() {
        if super::markers::marked(value) {
            judge.reasons.push(Reason {
                code: ReasonCode::Marker,
                origin: Some(origin.clone()),
                pointer: String::new(),
            });
        }
        let mut pending = vec![(String::new(), value)];
        while let Some((pointer, value)) = pending.pop() {
            let mut words: Vec<(String, &str)> = Vec::new();
            match value {
                serde_json::Value::String(text) => words.push((pointer.clone(), text)),
                serde_json::Value::Array(values) => {
                    for (i, value) in values.iter().enumerate() {
                        pending.push((format!("{pointer}/{i}"), value));
                    }
                }
                serde_json::Value::Object(object) => {
                    for (key, value) in object {
                        let member = format!("{pointer}/{}", escape(key));
                        words.push((key_pointer(&member), key));
                        pending.push((member, value));
                    }
                }
                serde_json::Value::Null
                | serde_json::Value::Bool(_)
                | serde_json::Value::Number(_) => {}
            }
            for (at, word) in words {
                let class = if shaped(word, &bases) {
                    judge.word(word)
                } else {
                    Err(ReasonCode::Unjudgeable)
                };
                match class {
                    Ok(class) => {
                        judge.leaves.insert(format!("/{index}{at}"), class);
                    }
                    Err(code) => judge.reasons.push(Reason {
                        code,
                        origin: Some(origin.clone()),
                        pointer: at,
                    }),
                }
            }
        }
    }
    Judgement {
        verdict: if judge.reasons.is_empty() {
            Verdict::Open
        } else {
            Verdict::Restricted(judge.reasons)
        },
        grants: judge.grants,
        reads: judge.reads,
        leaves: judge.leaves,
    }
}

/// The placeholder's state over one launch.
struct Placeholder<'a> {
    stores: &'a dyn Authorities,
    scope: &'a JobScope,
    reasons: Vec<Reason>,
    grants: Vec<Grant>,
    reads: Vec<Read>,
    leaves: BTreeMap<String, LeafClass>,
}

impl Placeholder<'_> {
    /// The class of a single word: what each job id it holds (§3.3 item 3)
    /// and each registry name in it (item 5) reads, every one of which the
    /// stores must answer Open; else the first code that is not.
    fn word(&mut self, word: &str) -> Result<LeafClass, ReasonCode> {
        let mut reads = Vec::new();
        let mut grants = Vec::new();
        let mut take = |read: Read, answer: crate::error::Result<Answer>| match answer {
            Ok(Answer::Open(grant)) => {
                reads.push(read);
                grants.push(grant);
                Ok(())
            }
            Ok(Answer::Withheld(code)) => Err(code),
            Err(error) => {
                tracing::warn!("custody: a store cannot answer: {error}");
                Err(ReasonCode::Store)
            }
        };
        for id in job_ids(word) {
            let answer = self.stores.job(&id, self.scope);
            take(Read::Run { value: id }, answer)?;
        }
        let named = self.stores.names_in(word).map_err(|error| {
            tracing::warn!("custody: the registry's names cannot be read: {error}");
            ReasonCode::Store
        })?;
        for found in named {
            let answer = self.stores.record(&found.record_id);
            take(
                Read::Record {
                    value: found.record_id,
                },
                answer,
            )?;
        }
        self.grants.extend(grants);
        self.reads.extend(reads.iter().cloned());
        Ok(if reads.is_empty() {
            LeafClass::Token
        } else {
            LeafClass::Reads { reads }
        })
    }
}

/// A JSON pointer segment.
fn escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// Whether `word` is empty or a single word
/// (`[A-Za-z0-9_][A-Za-z0-9_.+-]*`, at most 64 bytes) that is not
/// hash-shaped and names nothing under any of `bases`.
fn shaped(word: &str, bases: &[&std::path::Path]) -> bool {
    if word.is_empty() {
        return true;
    }
    let shaped = word.len() <= 64
        && !word.starts_with(['.', '+', '-'])
        && word
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'));
    let hex = word.len() >= 12 && word.bytes().all(|b| b.is_ascii_hexdigit());
    shaped
        && !hex
        && !bases
            .iter()
            .any(|base| base.join(word).symlink_metadata().is_ok())
}

/// Every 25-byte window of `word` shaped as a job id
/// (`YYYYMMDD-HHMMSS-NNNNNNNNN`), at any offset (§3.3 item 3).
fn job_ids(word: &str) -> Vec<String> {
    const SHAPE: &[u8; 25] = b"dddddddd-dddddd-ddddddddd";
    word.as_bytes()
        .windows(SHAPE.len())
        .filter(|window| {
            window.iter().zip(SHAPE).all(|(byte, shape)| match shape {
                b'd' => byte.is_ascii_digit(),
                dash => byte == dash,
            })
        })
        .filter_map(|window| std::str::from_utf8(window).ok().map(str::to_string))
        .collect()
}
