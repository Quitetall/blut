// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The JSON Schema of a node's declared arguments, so `registry export`, an
//! arm's overlay and the TUI's args editor read them as they read a compiled
//! recipe's.

use std::collections::BTreeMap;

use blut_types::cookbook::{ArgDecl, ArgType};
use serde_json::{Map, Value, json};

/// The definition name the schema's `$ref` points at.
const ROOT: &str = "Args";

/// The schema of `args`, in the `$ref` and `definitions` shape that
/// [`validate_args_against_schema`](crate::recipes::recipe::validate_args_against_schema)
/// reads. A schema without `definitions` is not checked there at all, so the
/// shape matters. It lists every argument, so a misspelled one is refused;
/// an argument without a default is required.
pub fn args_schema(args: &BTreeMap<String, ArgDecl>) -> Value {
    let mut properties = Map::new();
    let mut required: Vec<Value> = Vec::new();
    for (name, decl) in args {
        properties.insert(name.clone(), property(decl));
        if decl.default.is_none() {
            required.push(Value::String(name.clone()));
        }
    }
    let mut root = Map::new();
    root.insert("type".to_string(), json!("object"));
    root.insert("properties".to_string(), Value::Object(properties));
    if !required.is_empty() {
        root.insert("required".to_string(), Value::Array(required));
    }
    root.insert("additionalProperties".to_string(), Value::Bool(false));
    json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": ROOT,
        "$ref": format!("#/definitions/{ROOT}"),
        "definitions": { ROOT: Value::Object(root) },
    })
}

/// One argument's schema.
fn property(decl: &ArgDecl) -> Value {
    let mut out = Map::new();
    let ty = match decl.ty {
        ArgType::Int => Some("integer"),
        ArgType::Float => Some("number"),
        ArgType::Str => Some("string"),
        ArgType::Bool => Some("boolean"),
        ArgType::List => Some("array"),
        _ => None,
    };
    if let Some(ty) = ty {
        out.insert("type".to_string(), json!(ty));
    }
    if let Some(default) = &decl.default {
        out.insert("default".to_string(), default.clone());
    }
    if !decl.choices.is_empty() {
        out.insert("enum".to_string(), Value::Array(decl.choices.clone()));
    }
    if let Some(min) = decl.min {
        out.insert("minimum".to_string(), json!(min));
    }
    if let Some(max) = decl.max {
        out.insert("maximum".to_string(), json!(max));
    }
    if let Some(about) = &decl.about {
        out.insert("description".to_string(), json!(about));
    }
    Value::Object(out)
}
