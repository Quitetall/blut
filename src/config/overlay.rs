// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Applies an arm's changes to its parent's arguments, strictly: every path must
//! exist in the recipe's schema. Written by package EX-overlay.
//!
//! An arm is its parent's arguments plus a `[set]` table and a list of
//! overrides (`k=v`, `+k=v`, `~k`). [`apply_arm`] turns those into the arm's
//! arguments and refuses what `blut recipe run --set` lets through:
//!
//! - **Merging** ([`merge_tables`]): a table onto a table merges key by key;
//!   anything else, a list or a list of tables included, replaces the value
//!   whole. This is Hydra's merge and KnightLM's `arms/` inheritance.
//! - **`k=v`** changes a key that is in the arguments or that the schema
//!   declares. Anything else is an error that names the closest declared key
//!   (at most two edits away). Under a map or an untyped value the schema
//!   cannot vouch for a new key, so there the error says to add it with
//!   `+k=v`.
//! - **`+k=v`** adds a key that is not there, and is an error when it is.
//!   **`~k`** removes a key, and is an error when it is not there; `~k=v`
//!   removes it only when its value is `v`.
//! - **A missing table on the way is an error**, for every kind of override.
//!   Hydra's `recipe run --set` skips such an override without a word.
//! - **Typing follows the schema.** A string argument keeps the text
//!   (`run=42` is `"42"`; one layer of matching quotes is removed); an integer
//!   or a number must parse; an integral value of a `number` argument is
//!   stored as a float, so `lr=1` and `lr=1.0` give the same canonical bytes;
//!   a list argument takes `[a,b]`, each item typed by the item type; a table
//!   takes a JSON object. A path the schema cannot check
//!   ([`PathStatus::Open`]) is typed the Hydra way and listed as unchecked.
//! - **Trial keys belong to the experiment.** The seed and run-name keys are
//!   removed from the parent first, an arm may touch neither them nor a fixed
//!   or locked key, and the fixed values are applied last.
//!
//! `recipe run --set`, partitions and the cookbook prefill keep their lenient
//! Hydra reading (`config::hydra`); docs/EXPERIMENTS.md §9 "EX-overlay"
//! compares the two.

use std::collections::BTreeSet;

use blut_types::experiment::{ArgDelta, DeltaOrigin, TrialKeys};
use serde_json::{Map, Value};

use crate::config::config_to_json;
use crate::config::hydra::{OverrideOp, parse_override, parse_override_value};
use crate::recipes::recipe::{ArgKind, ArgType, PathStatus, closest_name, schema_path_status};

/// What went wrong with one part of an arm.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OverlayErrorKind {
    /// An override does not parse, or `[set]` or the parent is not a table.
    Syntax,
    /// The path is neither in the arguments nor declared by the schema.
    UnknownPath,
    /// A table on the way to the path does not exist.
    MissingParent,
    /// A value on the way to the path is not a table.
    NotATable,
    /// `+k=v` for a key that is there.
    AlreadyExists,
    /// `~k` for a key that is not there.
    Missing,
    /// `~k=v` for a key whose value is not `v`.
    DeleteMismatch,
    /// The value does not fit the argument's declared type.
    BadValue,
    /// The arm touches a trial, fixed or locked key.
    Protected,
    /// The schema cannot check the path, and open paths are not allowed.
    OpenPath,
}

/// One reason an arm could not be applied.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct OverlayError {
    /// What kind of problem.
    pub kind: OverlayErrorKind,
    /// The dotted path, or the override's text when it does not parse.
    pub path: String,
    /// What a person reads: what is wrong and what to write instead.
    pub message: String,
}

impl OverlayError {
    /// A `kind` problem at `path`.
    pub fn new(
        kind: OverlayErrorKind,
        path: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            path: path.into(),
            message: message.into(),
        }
    }
}

/// What [`apply_overrides`] changed.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Touched {
    /// Every path an override named, in order, each once.
    pub paths: Vec<String>,
    /// The paths the schema could not check, sorted.
    pub unchecked: Vec<String>,
}

/// An arm's arguments, and how they differ from its parent's.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Applied {
    /// The full arguments without the trial keys, the fixed values applied.
    pub args: Value,
    /// Every leaf that differs from the parent's arguments (trial keys
    /// removed), by dotted path, with where the difference comes from.
    pub deltas: Vec<ArgDelta>,
    /// Paths the schema could not check, sorted.
    pub unchecked: Vec<String>,
    /// Every path the `[set]` leaves and the overrides touched, in order,
    /// each once.
    pub touched: Vec<String>,
}

/// Merge `top` into `base`: a table onto a table merges key by key; every
/// other value of `top`, lists and lists of tables included, replaces
/// `base`'s whole.
pub fn merge_tables(base: &mut Value, top: &Value) {
    let (Value::Object(base_map), Value::Object(top_map)) = (&mut *base, top) else {
        *base = top.clone();
        return;
    };
    for (key, value) in top_map {
        match base_map.get_mut(key) {
            Some(slot) if slot.is_object() && value.is_object() => merge_tables(slot, value),
            _ => {
                base_map.insert(key.clone(), value.clone());
            }
        }
    }
}

/// Apply `overrides` to `args`, in order, against `schema` (a recipe's args
/// schema; `true` checks nothing). Every override is tried and every
/// problem returned; a failed override changes nothing. `args` must be a
/// table, or null for an empty one.
pub fn apply_overrides(
    args: &mut Value,
    overrides: &[String],
    schema: &Value,
) -> Result<Touched, Vec<OverlayError>> {
    if args.is_null() {
        *args = Value::Object(Map::new());
    }
    if !args.is_object() {
        return Err(vec![OverlayError::new(
            OverlayErrorKind::Syntax,
            "",
            format!("the arguments are {}, not a table", kind_of(args)),
        )]);
    }
    let mut touched = Vec::new();
    let mut unchecked = BTreeSet::new();
    let mut errors = Vec::new();
    apply_overrides_into(
        args,
        overrides,
        schema,
        &mut touched,
        &mut unchecked,
        &mut errors,
    );
    if errors.is_empty() {
        Ok(Touched {
            paths: dedup(touched),
            unchecked: unchecked.into_iter().collect(),
        })
    } else {
        Err(errors)
    }
}

/// An arm's arguments: `base` (its parent's) with the trial keys removed,
/// `set` merged, `overrides` applied in order, and `trial.fixed` applied
/// last. Refuses a touched trial, fixed or locked key and, unless
/// `allow_open_paths`, a path `schema` cannot check. Returns every problem,
/// not only the first.
pub fn apply_arm(
    base: &Value,
    set: &Value,
    overrides: &[String],
    trial: &TrialKeys,
    schema: &Value,
    allow_open_paths: bool,
) -> Result<Applied, Vec<OverlayError>> {
    let mut errors = Vec::new();
    let mut args = match base {
        Value::Null => Value::Object(Map::new()),
        Value::Object(_) => base.clone(),
        other => {
            return Err(vec![OverlayError::new(
                OverlayErrorKind::Syntax,
                "",
                format!("the parent's arguments are {}, not a table", kind_of(other)),
            )]);
        }
    };

    // 1. The trial keys are the experiment's; a parent's values do not carry.
    for key in trial.per_trial() {
        if !key.is_empty() {
            remove_path(&mut args, &key);
        }
    }
    normalise_numbers(&mut args, schema);
    let parent = args.clone();

    // 2. `[set]`.
    let mut touched = Vec::new();
    let mut unchecked = BTreeSet::new();
    let mut set_leaves = Vec::new();
    match set {
        Value::Null => {}
        Value::Object(table) => {
            leaf_paths(table, "", &mut set_leaves);
            for leaf in &set_leaves {
                let in_tree = get_path(&args, leaf).is_some();
                match schema_path_status(schema, leaf) {
                    PathStatus::Known { .. } => {}
                    PathStatus::Unknown {
                        suggestion,
                        accepted,
                    } if !in_tree => errors.push(unknown_path(
                        leaf,
                        &format!("[set] `{leaf}`"),
                        suggestion,
                        &accepted,
                        None,
                    )),
                    _ => {
                        unchecked.insert(leaf.clone());
                    }
                }
                touched.push(leaf.clone());
            }
            merge_tables(&mut args, set);
        }
        other => errors.push(OverlayError::new(
            OverlayErrorKind::Syntax,
            "",
            format!("[set] is {}, not a table", kind_of(other)),
        )),
    }

    // 3. The overrides, in order.
    let override_paths: Vec<String> = overrides
        .iter()
        .filter_map(|text| parse_override(text).ok())
        .map(|parsed| parsed.path)
        .collect();
    apply_overrides_into(
        &mut args,
        overrides,
        schema,
        &mut touched,
        &mut unchecked,
        &mut errors,
    );
    let touched = dedup(touched);

    // 4. What an arm may not touch.
    let mut protected: Vec<(&str, &str)> = vec![(trial.seed_arg.as_str(), "trial.seed_arg")];
    if let Some(run_arg) = &trial.run_arg {
        protected.push((run_arg.as_str(), "trial.run_arg"));
    }
    protected.extend(trial.fixed.keys().map(|k| (k.as_str(), "trial.fixed")));
    protected.extend(trial.locked.iter().map(|k| (k.as_str(), "trial.locked")));
    for path in &touched {
        for (key, list) in &protected {
            if key.is_empty() || !overlaps(path, key) {
                continue;
            }
            let why = match *list {
                "trial.fixed" => "every trial gets the experiment's value",
                "trial.locked" => "the experiment does not let an arm change it",
                _ => "each trial sets it",
            };
            let what = if path == key {
                format!("`{path}` is")
            } else {
                format!("`{path}` changes `{key}`, which is")
            };
            errors.push(OverlayError::new(
                OverlayErrorKind::Protected,
                path.clone(),
                format!("{what} in {list}: {why}"),
            ));
        }
    }
    if !allow_open_paths {
        for path in &unchecked {
            errors.push(OverlayError::new(
                OverlayErrorKind::OpenPath,
                path.clone(),
                format!(
                    "`{path}`: the recipe's schema cannot check this path (it is under a map or \
                     an untyped value, or only the parent's arguments have it), and open paths \
                     are not allowed here"
                ),
            ));
        }
    }

    // 5. The fixed values, last.
    for (path, value) in &trial.fixed {
        if let Err(e) = set_path_creating(&mut args, path, value.clone()) {
            errors.push(e);
        }
    }
    normalise_numbers(&mut args, schema);

    if !errors.is_empty() {
        return Err(errors);
    }
    let deltas =
        deltas(&parent, &args, trial, &override_paths, &set_leaves).map_err(|e| vec![e])?;
    Ok(Applied {
        args,
        deltas,
        unchecked: unchecked.into_iter().collect(),
        touched,
    })
}

// ── overrides ───────────────────────────────────────────────────────

fn apply_overrides_into(
    args: &mut Value,
    overrides: &[String],
    schema: &Value,
    touched: &mut Vec<String>,
    unchecked: &mut BTreeSet<String>,
    errors: &mut Vec<OverlayError>,
) {
    for text in overrides {
        let parsed = match parse_override(text) {
            Ok(parsed) => parsed,
            Err(message) => {
                errors.push(OverlayError::new(
                    OverlayErrorKind::Syntax,
                    text.clone(),
                    message,
                ));
                continue;
            }
        };
        let path = parsed.path.as_str();
        let keys: Vec<&str> = path.split('.').collect();
        let Some((last, parents)) = keys.split_last() else {
            continue; // parse_override refuses an empty path
        };
        let table = match table_at(args, parents, path) {
            Ok(table) => table,
            Err(e) => {
                errors.push(e);
                continue;
            }
        };
        let status = schema_path_status(schema, path);
        let exists = table.contains_key(*last);
        let near_in_tree =
            || closest_name(last, table.keys().map(String::as_str)).map(|n| replace_last(path, n));
        let raw = parsed.raw_value.as_deref().unwrap_or("");
        match parsed.op {
            OverrideOp::Delete => {
                if !exists {
                    let mut message = format!("`{text}`: there is no `{path}` to remove");
                    if let Some(near) = near_in_tree() {
                        message.push_str(&format!("; did you mean `~{near}`?"));
                    }
                    errors.push(OverlayError::new(OverlayErrorKind::Missing, path, message));
                    continue;
                }
                if let Some(expected) = &parsed.raw_value {
                    let expected = match type_value(expected, &status) {
                        Ok(value) => value,
                        Err(why) => {
                            errors.push(bad_value(text, path, &why));
                            continue;
                        }
                    };
                    let current = &table[*last];
                    if !same_value(current, &expected) {
                        errors.push(OverlayError::new(
                            OverlayErrorKind::DeleteMismatch,
                            path,
                            format!(
                                "`{text}`: `{path}` is {current}, not {expected}; write `~{path}` \
                                 to remove it whatever its value"
                            ),
                        ));
                        continue;
                    }
                }
                table.remove(*last);
                touched.push(path.to_string());
            }
            OverrideOp::Add | OverrideOp::Set => {
                let adding = parsed.op == OverrideOp::Add;
                if adding && exists {
                    errors.push(OverlayError::new(
                        OverlayErrorKind::AlreadyExists,
                        path,
                        format!(
                            "`{text}`: `{path}` is already there; write `{path}={raw}` to \
                             change it"
                        ),
                    ));
                    continue;
                }
                let checked = match &status {
                    PathStatus::Known { .. } => true,
                    PathStatus::Unknown {
                        suggestion,
                        accepted,
                    } if !exists => {
                        let near = suggestion.clone().or_else(near_in_tree);
                        errors.push(unknown_path(
                            path,
                            &format!("`{text}`"),
                            near,
                            accepted,
                            None,
                        ));
                        continue;
                    }
                    _ if adding || exists => false,
                    _ => {
                        errors.push(unknown_path(
                            path,
                            &format!("`{text}`"),
                            near_in_tree(),
                            &[],
                            Some(format!("+{path}={raw}")),
                        ));
                        continue;
                    }
                };
                let value = match type_value(raw, &status) {
                    Ok(value) => value,
                    Err(why) => {
                        errors.push(bad_value(text, path, &why));
                        continue;
                    }
                };
                table.insert((*last).to_string(), value);
                touched.push(path.to_string());
                if !checked {
                    unchecked.insert(path.to_string());
                }
            }
        }
    }
}

/// The table at `keys` under `args`. A missing or non-table step is an
/// error about `path`, the override's whole path.
fn table_at<'a>(
    args: &'a mut Value,
    keys: &[&str],
    path: &str,
) -> Result<&'a mut Map<String, Value>, OverlayError> {
    if !args.is_object() {
        return Err(OverlayError::new(
            OverlayErrorKind::NotATable,
            path,
            format!("the arguments are {}, not a table", kind_of(args)),
        ));
    }
    let Value::Object(root) = args else {
        unreachable!("checked above");
    };
    let mut table = root;
    for (i, key) in keys.iter().enumerate() {
        let here = keys[..=i].join(".");
        if !table.contains_key(*key) {
            let near = closest_name(key, table.keys().map(String::as_str)).map(|n| {
                let mut fixed = keys[..=i].to_vec();
                fixed[i] = n;
                fixed.join(".")
            });
            let mut message = format!(
                "`{path}`: `{here}` does not exist; set the whole table in the arm's [set] \
                 instead"
            );
            if let Some(near) = near {
                message.push_str(&format!(" (did you mean `{near}`?)"));
            }
            return Err(OverlayError::new(
                OverlayErrorKind::MissingParent,
                path,
                message,
            ));
        }
        match table.get_mut(*key) {
            Some(Value::Object(next)) => table = next,
            Some(other) => {
                return Err(OverlayError::new(
                    OverlayErrorKind::NotATable,
                    path,
                    format!("`{path}`: `{here}` is {}, not a table", kind_of(other)),
                ));
            }
            None => unreachable!("checked above"),
        }
    }
    Ok(table)
}

fn unknown_path(
    path: &str,
    what: &str,
    suggestion: Option<String>,
    accepted: &[String],
    add_hint: Option<String>,
) -> OverlayError {
    let mut message = format!("{what}: unknown path `{path}`");
    if let Some(near) = suggestion {
        message.push_str(&format!("; did you mean `{near}`?"));
    }
    if let Some(add) = add_hint {
        message.push_str(&format!(
            " It is not in the arguments, and the recipe's schema does not describe it: to add \
             it, write `{add}`"
        ));
    } else if !accepted.is_empty() {
        message.push_str(&format!(" (accepted there: {})", accepted.join(", ")));
    }
    OverlayError::new(OverlayErrorKind::UnknownPath, path, message)
}

fn bad_value(text: &str, path: &str, why: &str) -> OverlayError {
    OverlayError::new(
        OverlayErrorKind::BadValue,
        path,
        format!("`{text}`: `{path}` {why}"),
    )
}

fn replace_last(path: &str, last: &str) -> String {
    match path.rsplit_once('.') {
        Some((head, _)) => format!("{head}.{last}"),
        None => last.to_string(),
    }
}

// ── typing ──────────────────────────────────────────────────────────

/// Type an override's text by what the schema says about its path.
fn type_value(raw: &str, status: &PathStatus) -> Result<Value, String> {
    match status {
        PathStatus::Known { ty } => typed(raw, ty),
        _ => Ok(hydra_typed(raw)),
    }
}

/// Hydra's typing: `true`, `null`, `42`, `1e-3`, `[a,b]`, else a string.
fn hydra_typed(raw: &str) -> Value {
    config_to_json(&parse_override_value(raw))
}

fn typed(raw: &str, ty: &ArgType) -> Result<Value, String> {
    let text = raw.trim();
    if ty.nullable && text == "null" {
        return Ok(Value::Null);
    }
    match ty.kind {
        ArgKind::String => Ok(Value::String(unquote(text).to_string())),
        ArgKind::Integer => {
            parse_integer(text).ok_or_else(|| format!("takes an integer, not `{text}`"))
        }
        ArgKind::Number => parse_number(text)
            .map(Value::Number)
            .ok_or_else(|| format!("takes a number, not `{text}`")),
        ArgKind::Boolean => match text {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(format!("takes true or false, not `{text}`")),
        },
        ArgKind::Array => {
            let Some(inner) = text.strip_prefix('[').and_then(|t| t.strip_suffix(']')) else {
                return Err(format!("takes a list like [a,b], not `{text}`"));
            };
            if inner.trim().is_empty() {
                return Ok(Value::Array(Vec::new()));
            }
            inner
                .split(',')
                .enumerate()
                .map(|(i, item)| match ty.items.as_deref() {
                    Some(item_ty) => typed(item, item_ty).map_err(|why| format!("item {i} {why}")),
                    None => Ok(hydra_typed(item)),
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array)
        }
        ArgKind::Object => match serde_json::from_str::<Value>(text) {
            Ok(table @ Value::Object(_)) => Ok(table),
            _ => Err(format!(
                "is a table: set its keys one at a time (`<path>.<key>=…`) or give a JSON \
                 object, not `{text}`"
            )),
        },
        ArgKind::Any => Ok(hydra_typed(text)),
    }
}

fn unquote(text: &str) -> &str {
    let bytes = text.as_bytes();
    if bytes.len() >= 2 {
        let (first, last) = (bytes[0], bytes[bytes.len() - 1]);
        if first == last && (first == b'"' || first == b'\'') {
            return &text[1..text.len() - 1];
        }
    }
    text
}

fn parse_integer(text: &str) -> Option<Value> {
    if let Ok(i) = text.parse::<i64>() {
        return Some(Value::from(i));
    }
    if let Ok(u) = text.parse::<u64>() {
        return Some(Value::from(u));
    }
    // `1e3` and `8.0` are whole numbers too.
    let f = parse_number(text)?.as_f64()?;
    (f.fract() == 0.0 && f.abs() < 9.0e15).then(|| Value::from(f as i64))
}

/// A finite number. A digit is required, so `inf` and `nan` are refused.
fn parse_number(text: &str) -> Option<serde_json::Number> {
    if !text.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    serde_json::Number::from_f64(text.parse::<f64>().ok()?)
}

/// Store every integral value of a `number` argument (and of a list of
/// numbers) as a float, so `1` and `1.0` are one value.
fn normalise_numbers(args: &mut Value, schema: &Value) {
    let mut leaves = Vec::new();
    if let Value::Object(table) = &*args {
        leaf_paths(table, "", &mut leaves);
    }
    for leaf in leaves {
        let Some(value) = get_path_mut(args, &leaf) else {
            continue;
        };
        if !matches!(value, Value::Number(_) | Value::Array(_)) {
            continue;
        }
        let PathStatus::Known { ty } = schema_path_status(schema, &leaf) else {
            continue;
        };
        match (ty.kind, value) {
            (ArgKind::Number, number) => to_float(number),
            (ArgKind::Array, Value::Array(items))
                if ty.items.as_ref().is_some_and(|i| i.kind == ArgKind::Number) =>
            {
                items.iter_mut().for_each(to_float);
            }
            _ => {}
        }
    }
}

fn to_float(value: &mut Value) {
    if let Value::Number(n) = value
        && !n.is_f64()
        && let Some(float) = n.as_f64().and_then(serde_json::Number::from_f64)
    {
        *n = float;
    }
}

/// Equal as arguments: numbers compare by value, so `~lr=1` removes `1.0`.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

// ── paths ───────────────────────────────────────────────────────────

/// The dotted paths of `table`'s leaves. A non-empty table is not a leaf;
/// a list is one leaf.
fn leaf_paths(table: &Map<String, Value>, prefix: &str, out: &mut Vec<String>) {
    for (key, value) in table {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        match value {
            Value::Object(inner) if !inner.is_empty() => leaf_paths(inner, &path, out),
            _ => out.push(path),
        }
    }
}

fn get_path<'a>(args: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(args, |value, key| value.get(key))
}

fn get_path_mut<'a>(args: &'a mut Value, path: &str) -> Option<&'a mut Value> {
    path.split('.')
        .try_fold(args, |value, key| value.get_mut(key))
}

fn remove_path(args: &mut Value, path: &str) {
    let (parents, last) = match path.rsplit_once('.') {
        Some((parents, last)) => (Some(parents), last),
        None => (None, path),
    };
    let table = match parents {
        Some(parents) => get_path_mut(args, parents),
        None => Some(args),
    };
    if let Some(Value::Object(table)) = table {
        table.remove(last);
    }
}

/// Set `path` to `value`, creating missing tables: for `trial.fixed`, which
/// the experiment declares.
fn set_path_creating(args: &mut Value, path: &str, value: Value) -> Result<(), OverlayError> {
    let keys: Vec<&str> = path.split('.').collect();
    let Some((last, parents)) = keys.split_last() else {
        return Ok(());
    };
    let mut table = match args {
        Value::Object(table) => table,
        other => {
            return Err(OverlayError::new(
                OverlayErrorKind::NotATable,
                path,
                format!("the arguments are {}, not a table", kind_of(other)),
            ));
        }
    };
    for (i, key) in parents.iter().enumerate() {
        let slot = table
            .entry((*key).to_string())
            .or_insert_with(|| Value::Object(Map::new()));
        match slot {
            Value::Object(next) => table = next,
            other => {
                return Err(OverlayError::new(
                    OverlayErrorKind::NotATable,
                    path,
                    format!(
                        "trial.fixed `{path}`: `{}` is {}, not a table",
                        keys[..=i].join("."),
                        kind_of(other)
                    ),
                ));
            }
        }
    }
    table.insert((*last).to_string(), value);
    Ok(())
}

/// Whether one path is the other or contains it.
fn overlaps(a: &str, b: &str) -> bool {
    let contains = |outer: &str, inner: &str| {
        inner
            .strip_prefix(outer)
            .is_some_and(|rest| rest.starts_with('.'))
    };
    a == b || contains(a, b) || contains(b, a)
}

fn touches<'a>(mut paths: impl Iterator<Item = &'a String>, path: &str) -> bool {
    paths.any(|p| overlaps(p, path))
}

fn dedup(paths: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    paths
        .into_iter()
        .filter(|p| seen.insert(p.clone()))
        .collect()
}

fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "a list",
        Value::Object(_) => "a table",
    }
}

// ── deltas ──────────────────────────────────────────────────────────

/// The leaves that differ between `parent` and `arm`, by the run diff's own
/// walk (`lineage_db::diff_args_json`), each with its origin: a fixed key
/// first, then an override, then `[set]`, else drift.
fn deltas(
    parent: &Value,
    arm: &Value,
    trial: &TrialKeys,
    override_paths: &[String],
    set_leaves: &[String],
) -> Result<Vec<ArgDelta>, OverlayError> {
    let internal =
        |e: String| OverlayError::new(OverlayErrorKind::Syntax, "", format!("arm deltas: {e}"));
    let parent_json = serde_json::to_string(parent).map_err(|e| internal(e.to_string()))?;
    let arm_json = serde_json::to_string(arm).map_err(|e| internal(e.to_string()))?;
    let diffs =
        crate::lineage_db::diff_args_json(Some(&parent_json), Some(&arm_json), "parent", "arm")
            .map_err(|e| internal(e.to_string()))?;
    Ok(diffs
        .into_iter()
        .map(|diff| {
            let path = dotted(&diff.path);
            let origin = if touches(trial.fixed.keys(), &path) {
                DeltaOrigin::Fixed
            } else if touches(override_paths.iter(), &path) {
                DeltaOrigin::Override
            } else if touches(set_leaves.iter(), &path) {
                DeltaOrigin::Set
            } else {
                DeltaOrigin::Drift
            };
            ArgDelta::new(path, origin)
                .with_parent(diff.a)
                .with_arm(diff.b)
        })
        .collect())
}

/// `$/a/b~1c` (the run diff's pointer) as `a.b/c`.
fn dotted(pointer: &str) -> String {
    let body = pointer.strip_prefix("$/").unwrap_or("");
    body.split('/')
        .map(|key| key.replace("~1", "/").replace("~0", "~"))
        .collect::<Vec<_>>()
        .join(".")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::hydra::Override;

    fn ok(text: &str) -> Override {
        parse_override(text).unwrap_or_else(|e| panic!("{text}: {e}"))
    }

    #[test]
    fn parse_override_splits_the_three_forms() {
        assert_eq!(ok("a.b=1").op, OverrideOp::Set);
        assert_eq!(ok("a.b=1").path, "a.b");
        assert_eq!(ok("a.b=1").raw_value.as_deref(), Some("1"));
        assert_eq!(ok("+a=x=y").op, OverrideOp::Add);
        assert_eq!(ok("+a=x=y").raw_value.as_deref(), Some("x=y"));
        assert_eq!(ok("~a.b").op, OverrideOp::Delete);
        assert_eq!(ok("~a.b").raw_value, None);
        assert_eq!(ok("~a=3").raw_value.as_deref(), Some("3"));
        assert_eq!(ok("k=").raw_value.as_deref(), Some(""));
    }

    #[test]
    fn parse_override_refuses_what_is_not_a_path() {
        for bad in [
            "a", "+a", "=1", "a..b=1", ".a=1", "a.=1", "++a=1", "a b=1", "+~a=1", "",
        ] {
            assert!(parse_override(bad).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn dotted_unescapes_the_run_diff_pointer() {
        assert_eq!(dotted("$/a/b"), "a.b");
        assert_eq!(dotted("$/a~1b/c~0d"), "a/b.c~d");
    }

    #[test]
    fn overlaps_works_on_whole_keys() {
        assert!(overlaps("a", "a.b"));
        assert!(overlaps("a.b", "a"));
        assert!(overlaps("a.b", "a.b"));
        assert!(!overlaps("a", "ab"));
        assert!(!overlaps("a.b", "a.bc"));
    }
}
