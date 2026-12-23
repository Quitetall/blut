// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The one restriction-marker classifier (docs/EXPORT_BOUNDARY.md §3.3).
//!
//! A registry record's metadata (whether its bytes may be pinned into a
//! tenant or resolved off the box), a partition cell's args and the
//! launch judge all ask [`marked`]; `export::args_marked` is this function.

use serde_json::Value;

use crate::tenant::Tenant;

/// Whether `value` carries a restriction marker anywhere, at any depth,
/// failing closed. An object (keys trimmed, in any case) is marked by:
///
/// - `restricted` or `clinical` set to anything but `false` (`null`, a
///   string or a number cannot say "not restricted");
/// - a `tenant` that is not a string (`null` included), does not parse, or
///   is restricted;
/// - a `classification`, `data_class`, `security_class` or `access_class`
///   that is `restricted`, `clinical` or `phi` (trimmed, any case), or that
///   is not a word (`[A-Za-z0-9_][A-Za-z0-9_.+-]*`: a number, a bool, an
///   object, text with a space). A list is judged entry by entry; `null` is
///   no class.
pub fn marked(value: &Value) -> bool {
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        match value {
            Value::Object(object) => {
                if object_marked(object) {
                    return true;
                }
                pending.extend(object.values());
            }
            Value::Array(values) => pending.extend(values),
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
        }
    }
    false
}

/// Whether one object's own members mark it ([`marked`]).
fn object_marked(object: &serde_json::Map<String, Value>) -> bool {
    object.iter().any(
        |(key, value)| match key.trim().to_ascii_lowercase().as_str() {
            "restricted" | "clinical" => !matches!(value, Value::Bool(false)),
            "tenant" => match value {
                Value::String(tag) => {
                    Tenant::parse(tag).is_none_or(|tenant| tenant.is_restricted())
                }
                _ => true,
            },
            "classification" | "data_class" | "security_class" | "access_class" => {
                class_marked(value)
            }
            _ => false,
        },
    )
}

/// Whether a class value marks: a restricted word, or anything that is not
/// a word; a list when an entry does; `null` never.
fn class_marked(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::String(class) => {
            let class = class.trim();
            !word(class)
                || matches!(
                    class.to_ascii_lowercase().as_str(),
                    "restricted" | "clinical" | "phi"
                )
        }
        Value::Array(classes) => classes.iter().any(class_marked),
        Value::Bool(_) | Value::Number(_) | Value::Object(_) => true,
    }
}

/// A word: `[A-Za-z0-9_][A-Za-z0-9_.+-]*` (§3.3's token).
fn word(text: &str) -> bool {
    let mut bytes = text.bytes();
    bytes
        .next()
        .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::marked;

    /// The E5 table: each value, and whether it is marked.
    fn rows() -> Vec<(serde_json::Value, bool)> {
        vec![
            // restricted / clinical: anything but false marks.
            (json!({"restricted": true}), true),
            (json!({"restricted": "yes"}), true),
            (json!({"restricted": 1}), true),
            (json!({"restricted": "false"}), true),
            (json!({"restricted": {}}), true),
            (json!({"restricted": null}), true),
            (json!({"Restricted ": true}), true),
            (json!({"clinical": true}), true),
            (json!({"CLINICAL": 0}), true),
            (json!({"clinical": null}), true),
            (json!({"restricted": false}), false),
            (json!({"clinical": false}), false),
            // Class words in any case, under every class key.
            (json!({"classification": "PHI"}), true),
            (json!({"data_class": " Clinical "}), true),
            (json!({"security_class": "restricted"}), true),
            (json!({"access_class": "phi"}), true),
            (json!({"data_class": ["public", "PHI"]}), true),
            (json!({"data_class": "internal"}), false),
            (json!({"classification": "public"}), false),
            (json!({"classification": ["cat", "dog"]}), false),
            (json!({"data_class": null}), false),
            (json!({"classification": null}), false),
            (json!({"access_class": []}), false),
            // A class that is not a word marks.
            (json!({"classification": true}), true),
            (json!({"classification": 3}), true),
            (json!({"classification": {"n_classes": 3}}), true),
            (json!({"data_class": false}), true),
            (json!({"data_class": "patient data"}), true),
            (json!({"data_class": ""}), true),
            (json!({"security_class": ["public", 1]}), true),
            (json!({"heads": {"classification": {"n_classes": 3}}}), true),
            // Tenant: restricted, unparseable or not a string marks.
            (json!({"tenant": "clinical/prod"}), true),
            (json!({"tenant": "Restricted/dev"}), true),
            (json!({"tenant": "a b/c"}), true),
            (json!({"tenant": "a/b/c"}), true),
            (json!({"tenant": null}), true),
            (json!({"tenant": 7}), true),
            (json!({"tenant": ["research/dev"]}), true),
            (json!({"tenant": "research/dev"}), false),
            (json!({"tenant": ""}), false),
            // At any depth, in lists too.
            (json!([{"a": [{"b": {"restricted": true}}]}]), true),
            (
                json!({"stages": [{"args": {"tenant": "clinical/x"}}]}),
                true,
            ),
            // Nothing that names no marker.
            (
                json!({"path": "/srv/clinical/x", "lr": 0.1, "restricted_ok": true}),
                false,
            ),
            (json!("restricted"), false),
            (json!(null), false),
            (json!([true, 1, "clinical"]), false),
        ]
    }

    /// E5: the registry, partitions and the launch judge share this rule,
    /// and it fails closed.
    #[test]
    fn one_marker_classifier() {
        let wrong: Vec<String> = rows()
            .iter()
            .filter(|(value, want)| marked(value) != *want)
            .map(|(value, want)| format!("{value} should be marked: {want}"))
            .collect();
        assert!(wrong.is_empty(), "{wrong:#?}");
    }

    /// `export::args_marked`, the registry's metadata rule and the
    /// partition rule are this classifier, not copies of it: each answers
    /// the whole E5 table as it does, and no shipped engine source but this
    /// one spells a class key, which a copy would have to. (The sidecars'
    /// status lines carry a `data_class` field of their own.)
    #[test]
    fn the_registry_asks_this_classifier() {
        let tenant = crate::tenant::Tenant::default();
        let mut wrong = Vec::new();
        for (value, want) in rows() {
            let answers = [
                ("export::args_marked", crate::export::args_marked(&value)),
                (
                    "dataset_registry::metadata_restricted",
                    crate::dataset_registry::metadata_restricted(Some(&value.to_string())),
                ),
                (
                    "partition_args_are_restricted",
                    crate::config::partition::partition_args_are_restricted(&value, &tenant),
                ),
            ];
            for (who, answer) in answers {
                if answer != want {
                    wrong.push(format!("{who}: {value} should be marked: {want}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");

        use crate::export::token::source_guard;
        let watch = source_guard::Watch {
            literals: &["data_class", "security_class", "access_class"],
            ..source_guard::Watch::default()
        };
        let mut spelled = Vec::new();
        for (file, ast) in source_guard::sources() {
            if !file.starts_with("src/") {
                continue;
            }
            for what in source_guard::uses(&ast, watch) {
                spelled.push(format!("{file}: {what}"));
            }
        }
        assert_eq!(
            spelled,
            [
                "src/custody/markers.rs: \"access_class\"",
                "src/custody/markers.rs: \"data_class\"",
                "src/custody/markers.rs: \"security_class\"",
            ]
        );
    }
}
