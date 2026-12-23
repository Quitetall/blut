// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The launch judge (docs/EXPORT_BOUNDARY.md §3).
//!
//! PLACEHOLDER until the resolver package lands its judge here. It resolves
//! nothing, so it opens only what needs no resolving: a launch is Open when
//! its tenant is open, no marker is set and every string leaf and object key
//! of every origin is a single word (§3.3) that names no file or directory
//! under any base (§3.2) and is not hash-shaped. Anything else is Restricted
//! (`tenant`, `marker` or `unjudgeable`), which fails closed: such a launch
//! runs, but nothing of it leaves the box.

use super::{
    Authorities, JobScope, Judgement, LaunchBase, LaunchInputs, LeafClass, Reason, ReasonCode,
    Verdict,
};
use crate::tenant::Tenant;

/// Judge one launch: its full argument set `inputs`, resolved against
/// `base`, for the job `scope` in `tenant`. The placeholder asks
/// `authorities` nothing.
pub fn judge_launch(
    base: &LaunchBase,
    inputs: &LaunchInputs,
    tenant: &Tenant,
    scope: &JobScope,
    _authorities: &dyn Authorities,
) -> Judgement {
    let mut reasons = Vec::new();
    let mut leaves = std::collections::BTreeMap::new();
    if tenant.is_restricted() {
        reasons.push(Reason {
            code: ReasonCode::Tenant,
            origin: None,
            pointer: String::new(),
        });
    }
    let mut bases: Vec<&std::path::Path> = vec![base.cwd.as_path(), scope.job_dir.as_path()];
    bases.extend(base.workspace.as_deref());
    bases.extend(base.node_cwds.iter().map(std::path::PathBuf::as_path));
    for (index, (origin, value)) in inputs.values.iter().enumerate() {
        if super::markers::marked(value) {
            reasons.push(Reason {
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
                        let child = format!("{pointer}/{}", escape(key));
                        words.push((child.clone(), key));
                        pending.push((child, value));
                    }
                }
                serde_json::Value::Null
                | serde_json::Value::Bool(_)
                | serde_json::Value::Number(_) => {}
            }
            for (at, word) in words {
                if inert(word, &bases) {
                    leaves.insert(format!("{index}{at}"), LeafClass::Token);
                } else {
                    reasons.push(Reason {
                        code: ReasonCode::Unjudgeable,
                        origin: Some(origin.clone()),
                        pointer: at,
                    });
                }
            }
        }
    }
    Judgement {
        verdict: if reasons.is_empty() {
            Verdict::Open
        } else {
            Verdict::Restricted(reasons)
        },
        grants: Vec::new(),
        reads: Vec::new(),
        leaves,
    }
}

/// A JSON pointer segment.
fn escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

/// A single word (`[A-Za-z0-9_][A-Za-z0-9_.+-]*`, at most 64 bytes) that is
/// not hash-shaped and names nothing under any of `bases`, or empty.
fn inert(word: &str, bases: &[&std::path::Path]) -> bool {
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
