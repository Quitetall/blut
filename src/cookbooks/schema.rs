// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The JSON Schema of a node's declared arguments. Written by package
//! CF-manifest.

use std::collections::BTreeMap;

use blut_types::cookbook::ArgDecl;
use serde_json::Value;

/// The schema of `args`, in the `$ref` and `definitions` shape that
/// [`validate_args_against_schema`](crate::recipes::recipe::validate_args_against_schema)
/// reads.
pub fn args_schema(_args: &BTreeMap<String, ArgDecl>) -> Value {
    // Until there is one: the schema that accepts nothing.
    Value::Bool(false)
}
