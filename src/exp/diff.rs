// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What differs between an arm and its parent or the champion.
//! Written by package EX-arms.
//!
//! An arm's own deltas say what it changes about its parent and why
//! ([`DeltaOrigin`]). Against `@champion`, a row nobody asked for is
//! [`DeltaOrigin::Drift`]: the parent is not the champion, or the champion
//! moved. A script arm also has a code delta (files added, removed, changed)
//! and the data files and packages that differ.

use std::collections::BTreeMap;

use blut_types::experiment::{ArgDelta, DeltaOrigin, ParentRef, ResolvedArm};
use serde::Serialize;
use serde_json::Value;

use super::arms::{self, ArmContext};
use super::parent;
use crate::framework::Registry;

/// One file of a script arm's code that differs from its parent's.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CodeChange {
    /// The file, relative to the project.
    pub path: String,
    /// `added`, `removed`, or `+<lines> -<lines>`.
    pub change: String,
}

/// What differs between an arm and its parent, and the champion.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ArmDiff {
    /// The arm.
    pub arm: String,
    /// Its parent.
    pub parent: ParentRef,
    /// What it changes about its parent.
    pub deltas: Vec<ArgDelta>,
    /// The champion it was compared with, when there is one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub champion: Option<String>,
    /// What differs from the champion. Rows nobody asked for are drift.
    pub against_champion: Vec<ArgDelta>,
    /// Files of a script arm's code that differ from its parent's.
    pub code: Vec<CodeChange>,
    /// Data files and packages that differ from the parent's.
    pub inputs: Vec<String>,
    /// What could not be compared, and why.
    pub notes: Vec<String>,
}

/// Every leaf that differs between `from` and `to`, by dotted path. A list is
/// one leaf. A path among `own` keeps that delta's origin; any other is
/// drift.
pub fn leaf_deltas(from: &Value, to: &Value, own: &[ArgDelta]) -> Vec<ArgDelta> {
    let (mut a, mut b) = (BTreeMap::new(), BTreeMap::new());
    leaves(from, "", &mut a);
    leaves(to, "", &mut b);
    let mut paths: Vec<&String> = a.keys().chain(b.keys()).collect();
    paths.sort();
    paths.dedup();
    paths
        .into_iter()
        .filter(|path| a.get(*path) != b.get(*path))
        .map(|path| {
            let origin = own
                .iter()
                .find(|d| &d.path == path)
                .map_or(DeltaOrigin::Drift, |d| d.origin);
            ArgDelta::new(path.clone(), origin)
                .with_parent(a.get(path).cloned())
                .with_arm(b.get(path).cloned())
        })
        .collect()
}

fn leaves(value: &Value, prefix: &str, out: &mut BTreeMap<String, Value>) {
    match value {
        Value::Object(map) if !map.is_empty() || prefix.is_empty() => {
            for (key, child) in map {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                leaves(child, &path, out);
            }
        }
        Value::Null if prefix.is_empty() => {}
        other => {
            out.insert(prefix.to_string(), other.clone());
        }
    }
}

/// What differs between `resolved` and its parent, and between it and the
/// current champion of `ctx`.
pub fn diff(reg: &Registry, ctx: &ArmContext, resolved: &ResolvedArm) -> ArmDiff {
    let mut out = ArmDiff {
        arm: resolved.arm.clone(),
        parent: resolved.parent.clone(),
        deltas: resolved.deltas.clone(),
        champion: None,
        against_champion: Vec::new(),
        code: Vec::new(),
        inputs: Vec::new(),
        notes: Vec::new(),
    };
    match parent::resolve(reg, ctx, "@champion", &mut vec![resolved.arm.clone()]) {
        Ok(champion) if champion.target_id == resolved.target_id => {
            let args = arms::normalised_args(reg, ctx, &champion)
                .unwrap_or_else(|| champion.args.clone());
            out.champion = champion.reference.model.clone();
            out.against_champion = leaf_deltas(&args, &resolved.args, &resolved.deltas);
        }
        Ok(champion) => {
            out.champion = champion.reference.model.clone();
            out.notes.push(format!(
                "the champion trains `{}` and this arm `{}`: their arguments do not compare",
                champion.target_id, resolved.target_id
            ));
        }
        Err(errors) => out.notes.push(format!(
            "no comparison with @champion: {}",
            errors.join("; ")
        )),
    }
    let Some(code) = resolved.target.as_ref().and_then(|t| t.code.as_deref()) else {
        return out;
    };
    let parent = parent::resolve(
        reg,
        ctx,
        &resolved.parent.reference,
        &mut vec![resolved.arm.clone()],
    );
    let parent_arm = match parent {
        Ok(parent) => parent.resolved,
        Err(errors) => {
            out.notes
                .push(format!("no code comparison: {}", errors.join("; ")));
            None
        }
    };
    let Some(parent_arm) = parent_arm else {
        return out;
    };
    match parent_arm.target.as_ref().and_then(|t| t.code.as_deref()) {
        Some(from) if from != code => match crate::snapshot::code::diff(from, code) {
            Ok(changes) => out.code = changes.into_iter().map(code_change).collect(),
            Err(e) => out.notes.push(format!("no code comparison: {e:#}")),
        },
        _ => {}
    }
    out.inputs = super::target::changed(resolved, &parent_arm);
    out
}

fn code_change((path, change): (String, crate::snapshot::code::FileChange)) -> CodeChange {
    use crate::snapshot::code::FileChange;
    let change = match change {
        FileChange::Added => "added".to_string(),
        FileChange::Removed => "removed".to_string(),
        FileChange::Changed { plus, minus } => format!("+{plus} -{minus}"),
    };
    CodeChange { path, change }
}

/// The rows of `deltas` as text, one per line: `path: parent -> arm (origin)`.
pub fn render_deltas(deltas: &[ArgDelta]) -> String {
    let shown = |v: &Option<Value>| v.as_ref().map_or("(absent)".to_string(), Value::to_string);
    deltas
        .iter()
        .map(|d| {
            let origin = match d.origin {
                DeltaOrigin::Set => "set",
                DeltaOrigin::Override => "override",
                DeltaOrigin::Fixed => "fixed",
                DeltaOrigin::Drift => "drift",
                _ => "other",
            };
            format!(
                "  {}: {} -> {} ({origin})\n",
                d.path,
                shown(&d.parent),
                shown(&d.arm)
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn leaves_differ_by_path_and_keep_their_origin() {
        let own = vec![ArgDelta::new("lr", DeltaOrigin::Set)];
        let rows = leaf_deltas(
            &json!({"lr": 0.1, "opt": {"wd": 1}, "list": [1]}),
            &json!({"lr": 0.2, "opt": {"wd": 2}, "list": [1], "new": true}),
            &own,
        );
        let got: Vec<(&str, DeltaOrigin)> =
            rows.iter().map(|d| (d.path.as_str(), d.origin)).collect();
        assert_eq!(
            got,
            [
                ("lr", DeltaOrigin::Set),
                ("new", DeltaOrigin::Drift),
                ("opt.wd", DeltaOrigin::Drift)
            ]
        );
        assert_eq!(rows[1].parent, None);
        assert!(render_deltas(&rows).contains("new: (absent) -> true (drift)"));
    }
}
