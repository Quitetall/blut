// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Two jobs' recipe/args PROVENANCE plus a one-line outcome each: the
//! provenance half of `blut compare` (before 0.4, `blut runs diff`).
//! Provenance (what was launched) is BLUT's noun; metric curves stay in the
//! sidecars and mirrors (ADR 0034). All data is already on disk per job dir:
//! `recipe.json` (recipe + args) or `spec.json` (legacy TrainSpec), and the
//! job state / last metric in the summary.

use std::collections::BTreeMap;

use crate::error::{Result, TrainError};
use crate::{jobs, paths};

/// Flatten a JSON value into dot-path → scalar-string pairs so two runs'
/// args can be diffed key-by-key. Arrays index by position
/// (`extra_args.0`); objects recurse; scalars stringify.
fn flatten(prefix: &str, v: &serde_json::Value, out: &mut BTreeMap<String, String>) {
    match v {
        serde_json::Value::Object(map) => {
            for (k, val) in map {
                let key = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten(&key, val, out);
            }
        }
        serde_json::Value::Array(arr) => {
            for (i, val) in arr.iter().enumerate() {
                flatten(&format!("{prefix}.{i}"), val, out);
            }
        }
        other => {
            out.insert(prefix.to_string(), scalar(other));
        }
    }
}

fn scalar(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// One run's provenance: where it came from + the flattened args.
struct Provenance {
    source: String, // "recipe.json" | "spec.json" | "(none)"
    /// `recipe` is `Some(name)` for a recipe run, `None` for legacy spec.
    recipe: Option<String>,
    flat: BTreeMap<String, String>,
}

fn load_provenance(job_id: &str) -> Result<Provenance> {
    let dir = paths::job_dir(job_id)?;
    // Prefer the recipe marker (the modern path).
    let recipe_json = dir.join("recipe.json");
    if let Ok(body) = std::fs::read(&recipe_json) {
        let v: serde_json::Value = serde_json::from_slice(&body)
            .map_err(|e| TrainError::other(format!("parse recipe.json: {e}")))?;
        let recipe = v.get("name").and_then(|n| n.as_str()).map(String::from);
        let mut flat = BTreeMap::new();
        if let Some(args) = v.get("args") {
            flatten("", args, &mut flat);
        }
        return Ok(Provenance {
            source: "recipe.json".into(),
            recipe,
            flat,
        });
    }
    // Fall back to the legacy spec.
    let spec_json = dir.join("spec.json");
    if let Ok(body) = std::fs::read(&spec_json) {
        let v: serde_json::Value = serde_json::from_slice(&body)
            .map_err(|e| TrainError::other(format!("parse spec.json: {e}")))?;
        let mut flat = BTreeMap::new();
        flatten("", &v, &mut flat);
        return Ok(Provenance {
            source: "spec.json".into(),
            recipe: None,
            flat,
        });
    }
    Ok(Provenance {
        source: "(none)".into(),
        recipe: None,
        flat: BTreeMap::new(),
    })
}

/// [`outcome_line`] without the column padding, for `--json`: it emitted
/// `"done       -"`.
fn outcome_json(job_id: &str) -> String {
    let line = outcome_line(job_id);
    let mut words: Vec<&str> = line.split_whitespace().collect();
    if words.len() > 1 && words.last() == Some(&"-") {
        words.pop();
    }
    words.join(" ")
}

fn outcome_line(job_id: &str) -> String {
    // Find the summary among all jobs (single-box scale: cheap scan).
    let summary = jobs::list_jobs()
        .ok()
        .and_then(|all| all.into_iter().find(|j| j.id == job_id));
    match summary {
        Some(j) => {
            let metric = match (j.final_loss, j.last_loss, j.last_step) {
                (Some(fl), _, _) => format!("final_loss={fl:.4}"),
                (_, Some(loss), Some(step)) => format!("step={step} loss={loss:.4}"),
                _ => "-".into(),
            };
            format!("{:<10} {metric}", j.state.as_str())
        }
        None => "(no summary)".into(),
    }
}

/// One key of two jobs' flattened args.
#[derive(serde::Serialize)]
struct KeyDiff {
    key: String,
    left: Option<String>,
    right: Option<String>,
    changed: bool,
}

/// Two jobs' launch provenance, key by key: the provenance half of `blut
/// compare`.
pub(crate) struct ProvenanceDiff {
    id1: String,
    id2: String,
    p1: Provenance,
    p2: Provenance,
    keys: Vec<KeyDiff>,
}

impl ProvenanceDiff {
    /// Read both jobs' provenance. The ids are already resolved.
    pub(crate) fn load(id1: &str, id2: &str) -> Result<Self> {
        let p1 = load_provenance(id1)?;
        let p2 = load_provenance(id2)?;
        // Union of keys, sorted (BTreeMap iteration is already sorted; merge).
        let mut names: Vec<&String> = p1.flat.keys().chain(p2.flat.keys()).collect();
        names.sort();
        names.dedup();
        let keys = names
            .iter()
            .map(|k| {
                let l = p1.flat.get(*k).cloned();
                let r = p2.flat.get(*k).cloned();
                let changed = l != r;
                KeyDiff {
                    key: (*k).clone(),
                    left: l,
                    right: r,
                    changed,
                }
            })
            .collect();
        Ok(Self {
            id1: id1.to_string(),
            id2: id2.to_string(),
            p1,
            p2,
            keys,
        })
    }

    /// The `--json` object: `left`, `right` and `diff` (changed keys only
    /// unless `all`).
    pub(crate) fn to_json(&self, all: bool) -> serde_json::Value {
        let (id1, id2, p1, p2) = (&self.id1, &self.id2, &self.p1, &self.p2);
        serde_json::json!({
            "left":  { "job": id1, "source": p1.source, "recipe": p1.recipe, "outcome": outcome_json(id1) },
            "right": { "job": id2, "source": p2.source, "recipe": p2.recipe, "outcome": outcome_json(id2) },
            "diff": self.keys.iter().filter(|d| all || d.changed).collect::<Vec<_>>(),
        })
    }

    /// The human table: recipe, changed args (every arg if `all`), outcomes.
    pub(crate) fn render(&self, all: bool) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let r1 = self.p1.recipe.as_deref().unwrap_or("(spec)");
        let r2 = self.p2.recipe.as_deref().unwrap_or("(spec)");
        if r1 == r2 {
            let _ = writeln!(out, "recipe   {r1} == {r2}");
        } else {
            let _ = writeln!(out, "recipe   {r1}  →  {r2}");
        }
        let mut elided = 0usize;
        for d in &self.keys {
            if !d.changed {
                if all {
                    let _ = writeln!(
                        out,
                        "  {:<24} {}  ==",
                        d.key,
                        d.left.as_deref().unwrap_or("-")
                    );
                } else {
                    elided += 1;
                }
                continue;
            }
            let l = d.left.as_deref().unwrap_or("(absent)");
            let r = d.right.as_deref().unwrap_or("(absent)");
            let _ = writeln!(out, "  {:<24} {}  →  {}", d.key, l, r);
        }
        if elided > 0 {
            let _ = writeln!(out, "  ({elided} identical key(s) elided; --all to show)");
        }
        let _ = writeln!(out, "─ outcome ─");
        let _ = writeln!(out, "  {}   {}", self.id1, outcome_line(&self.id1));
        let _ = writeln!(out, "  {}   {}", self.id2, outcome_line(&self.id2));
        out
    }
}

/// Print two jobs' provenance diff. `all` shows identical keys too; `json`
/// emits a machine-readable diff instead of the human table. This was `blut
/// runs diff`; the CLI now prints it as part of `blut compare`.
pub fn diff(id1_query: &str, id2_query: &str, all: bool, json: bool) -> Result<()> {
    let id1 = jobs::resolve_job_id(id1_query)?;
    let id2 = jobs::resolve_job_id(id2_query)?;
    let pd = ProvenanceDiff::load(&id1, &id2)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&pd.to_json(all))
                .map_err(|e| TrainError::other(format!("serialize diff: {e}")))?
        );
    } else {
        print!("{}", pd.render(all));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{flatten, scalar};
    use std::collections::BTreeMap;

    #[test]
    fn flatten_dot_paths_and_arrays() {
        let v = serde_json::json!({
            "tier": 6,
            "preset": "fast",
            "extra_args": ["--encoder-width", "256"],
        });
        let mut out = BTreeMap::new();
        flatten("", &v, &mut out);
        assert_eq!(out.get("tier").unwrap(), "6");
        assert_eq!(out.get("preset").unwrap(), "fast");
        assert_eq!(out.get("extra_args.0").unwrap(), "--encoder-width");
        assert_eq!(out.get("extra_args.1").unwrap(), "256");
    }

    #[test]
    fn scalar_strings_unquoted() {
        assert_eq!(scalar(&serde_json::json!("hi")), "hi");
        assert_eq!(scalar(&serde_json::json!(3)), "3");
        assert_eq!(scalar(&serde_json::json!(true)), "true");
    }
}
