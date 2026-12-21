// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! F2 per-field form helpers: the recipe's args schema to editable rows and back.

use super::*;

// ── F2 per-field form helpers (free fns, schema/JSON only) ──────────────
//
// These bridge the recipe's args JSON schema + the prefill JSON to the
// editable form rows and back. They are pure (no &self) so the render code
// and the key handler can call them with disjoint borrows.

/// Resolve a `schema_of`-shaped schema (`{"$ref":"#/definitions/<Name>",
/// "definitions":{…}}`) to its root args object (the `<Name>` definition,
/// falling back to `"Args"`). Mirrors `recipe::schema_root` (which is
/// private to that module).
fn schema_args_root(
    schema: &serde_json::Value,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    let defs = schema.get("definitions").and_then(|d| d.as_object());
    if let Some(defs) = defs {
        let name = schema
            .get("$ref")
            .and_then(|r| r.as_str())
            .and_then(|r| r.rsplit('/').next())
            .unwrap_or("Args");
        if let Some(obj) = defs
            .get(name)
            .or_else(|| defs.get("Args"))
            .and_then(|d| d.as_object())
        {
            return Some(obj);
        }
    }
    // An inline (non-$ref) object schema — used by fixtures + simple recipes.
    schema.as_object().filter(|o| o.contains_key("properties"))
}

/// Ordered list of the recipe schema's top-level property names. Used by the
/// dataset-picker injection to find the recipe's input arg.
pub(super) fn schema_prop_names(schema: &serde_json::Value) -> Vec<String> {
    schema_args_root(schema)
        .and_then(|root| root.get("properties"))
        .and_then(|p| p.as_object())
        .map(|props| props.keys().cloned().collect())
        .unwrap_or_default()
}

/// The scalar `type` string a schema declares for `field` (e.g. `"number"`),
/// or `"any"` when it declares none / a union (`Option<T>` → `["T","null"]`).
pub(super) fn schema_field_type(schema: &serde_json::Value, field: &str) -> String {
    schema_args_root(schema)
        .and_then(|root| root.get("properties"))
        .and_then(|p| p.as_object())
        .and_then(|props| props.get(field))
        .and_then(|d| d.get("type"))
        .and_then(|t| t.as_str())
        .map(String::from)
        .unwrap_or_else(|| "any".into())
}

/// Build the per-field form rows for a recipe from its schema `properties`,
/// seeding each row's value from the prefill JSON (the schema-default
/// template ⊕ cookbook overlay). Field ORDER follows the schema's
/// `properties` order so the form reads like the recipe's `Args` struct.
/// A field present in the prefill but absent from `properties` (e.g. an
/// overlay-only key) is appended after the declared fields so nothing the
/// prefill set is silently dropped.
pub(super) fn build_fields(schema: &serde_json::Value, prefill: &str) -> Vec<EditorField> {
    let prefill_obj: serde_json::Map<String, serde_json::Value> =
        match serde_json::from_str::<serde_json::Value>(prefill) {
            Ok(serde_json::Value::Object(m)) => m,
            _ => serde_json::Map::new(),
        };
    let mut rows = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(props) = schema_args_root(schema)
        .and_then(|root| root.get("properties"))
        .and_then(|p| p.as_object())
    {
        for (name, def) in props {
            let ty = def
                .get("type")
                .and_then(|t| t.as_str())
                .map(String::from)
                .unwrap_or_else(|| "any".into());
            // Seed from the prefill value (already the merged default), else
            // leave blank — a blank optional field is omitted on assembly.
            let value = prefill_obj
                .get(name)
                .map(value_to_field_text)
                .unwrap_or_default();
            rows.push(EditorField {
                name: name.clone(),
                ty,
                value,
            });
            seen.insert(name.clone());
        }
    }
    // Overlay-only / extra prefill keys not declared in the schema.
    for (name, v) in &prefill_obj {
        if !seen.contains(name) {
            rows.push(EditorField {
                name: name.clone(),
                ty: "any".into(),
                value: value_to_field_text(v),
            });
        }
    }
    rows
}

/// Render a JSON value as the text a form row shows. Strings drop their
/// surrounding quotes (the operator edits the raw text); everything else is
/// its compact JSON form (so `true` / `8` / `["a","b"]` round-trip).
pub(super) fn value_to_field_text(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Parse a form row's text back into a typed JSON value, guided by the
/// field's schema `type`. The point is to NOT make every value a string:
///   * `number`/`integer` → a JSON number (falls back to a string if the
///     text isn't numeric, so the schema preflight reports the precise
///     "expected number, got string" rather than a parse panic);
///   * `boolean` → `true`/`false` (case-insensitive), else string;
///   * `array`/`object` → parsed JSON (else string, so malformed JSON is
///     caught by the preflight, not here);
///   * `string` → the text verbatim;
///   * `any`/union → best-effort `serde_json::from_str`, else a string (so
///     an Option<number> typed `8` becomes `8`, while free text stays text).
fn field_value_json(ty: &str, text: &str) -> serde_json::Value {
    use serde_json::Value;
    let t = text.trim();
    match ty {
        "string" => Value::String(text.to_string()),
        "number" | "integer" => serde_json::from_str::<serde_json::Number>(t)
            .map(Value::Number)
            .unwrap_or_else(|_| Value::String(text.to_string())),
        "boolean" => match t.to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(text.to_string()),
        },
        "array" | "object" => {
            serde_json::from_str::<Value>(t).unwrap_or_else(|_| Value::String(text.to_string()))
        }
        // "any" / unknown / union (Option) — try JSON, fall back to string.
        _ => serde_json::from_str::<Value>(t).unwrap_or_else(|_| Value::String(text.to_string())),
    }
}

/// Assemble the form rows back into a pretty-printed args JSON object. A row
/// left BLANK is omitted (so an untouched optional field doesn't force a
/// `null` / empty value into the args — the recipe's serde default applies).
/// Blank strings are omitted too; a recipe that genuinely needs an empty
/// string is vanishingly rare and the raw-JSON fallback covers it.
pub(super) fn assemble_fields(fields: &[EditorField]) -> String {
    let mut map = serde_json::Map::new();
    for f in fields {
        if f.value.trim().is_empty() {
            continue;
        }
        map.insert(f.name.clone(), field_value_json(&f.ty, &f.value));
    }
    serde_json::to_string_pretty(&serde_json::Value::Object(map)).unwrap_or_else(|_| "{}".into())
}
