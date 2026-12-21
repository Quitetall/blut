// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Body of `test_fixtures`: see its declaration in lib.rs.

use blut::framework::{Catalog, Cookbook};
use blut::recipes::recipe::{RecipeCategory, RecipeDef};

fn empty_object_schema() -> serde_json::Value {
    serde_json::json!({"type": "object", "properties": {}})
}

/// A `schema_of`-shaped schema with real typed fields, so the per-field
/// form (F2) tests have editable rows + scalar types to round-trip. Two
/// typed fields (`lr: number` default 0.001, `tag: string` no default).
fn typed_args_schema() -> serde_json::Value {
    serde_json::json!({
        "$ref": "#/definitions/Args",
        "definitions": {
            "Args": {
                "type": "object",
                "properties": {
                    "lr": { "type": "number", "default": 0.001 },
                    "tag": { "type": "string" }
                }
            }
        }
    })
}

pub(super) static TRAIN_ALPHA: RecipeDef = RecipeDef {
    name: "train_alpha",
    description: "fixture training recipe alpha",
    backend_id: "fixture",
    category: RecipeCategory::Train,
    input_kinds: &["dataset.jsonl"],
    output_kind: "checkpoint.hf",
    schedule: None,
    args_schema_fn: empty_object_schema,
    compile_fn: |_| {
        Err(blut::framework::error::RecipeError::CompileFailed(
            "fixture".into(),
        ))
    },
};
pub(super) static TRAIN_BETA: RecipeDef = RecipeDef {
    name: "train_beta",
    description: "fixture training recipe beta",
    backend_id: "fixture",
    category: RecipeCategory::Train,
    input_kinds: &["dataset.jsonl"],
    output_kind: "checkpoint.hf",
    schedule: None,
    args_schema_fn: empty_object_schema,
    compile_fn: |_| {
        Err(blut::framework::error::RecipeError::CompileFailed(
            "fixture".into(),
        ))
    },
};
pub(super) static EVAL_GAMMA: RecipeDef = RecipeDef {
    name: "eval_gamma",
    description: "fixture evaluation recipe gamma",
    backend_id: "fixture",
    category: RecipeCategory::Eval,
    input_kinds: &["checkpoint.hf"],
    output_kind: "eval.report",
    schedule: None,
    args_schema_fn: empty_object_schema,
    compile_fn: |_| {
        Err(blut::framework::error::RecipeError::CompileFailed(
            "fixture".into(),
        ))
    },
};

/// A `dataset.jsonl`-consuming recipe whose schema declares the
/// `registered_name` input convention — so the F3 picker→inject tests can
/// assert the picked dataset lands in the right form field.
fn dataset_input_schema() -> serde_json::Value {
    serde_json::json!({
        "$ref": "#/definitions/Args",
        "definitions": {
            "Args": {
                "type": "object",
                "properties": {
                    "registered_name": { "type": "string" },
                    "epochs": { "type": "integer", "default": 1 }
                }
            }
        }
    })
}

pub(super) static TRAIN_EPSILON: RecipeDef = RecipeDef {
    name: "train_epsilon",
    description: "fixture recipe consuming a registered dataset",
    backend_id: "fixture",
    category: RecipeCategory::Train,
    input_kinds: &["dataset.jsonl"],
    output_kind: "checkpoint.hf",
    schedule: None,
    args_schema_fn: dataset_input_schema,
    compile_fn: |_| {
        Err(blut::framework::error::RecipeError::CompileFailed(
            "fixture".into(),
        ))
    },
};

/// A graph-input recipe (empty `input_kinds` → skips the F3 dataset
/// picker, opens the form directly) WITH a real typed args schema, so the
/// F2 per-field form tests have editable rows.
pub(super) static TRAIN_DELTA: RecipeDef = RecipeDef {
    name: "train_delta",
    description: "fixture training recipe delta (graph-input, typed args)",
    backend_id: "fixture",
    category: RecipeCategory::Train,
    input_kinds: &[],
    output_kind: "checkpoint.hf",
    schedule: None,
    args_schema_fn: typed_args_schema,
    compile_fn: |_| {
        Err(blut::framework::error::RecipeError::CompileFailed(
            "fixture".into(),
        ))
    },
};

/// The fixture catalog the TUI tests index (stands in for the recipes
/// a real cookbook crate registers at runtime). Train + Eval
/// categories exercise the category-grouped cockpit/menu paths.
pub(super) static FIXTURE: &[&RecipeDef] = &[&TRAIN_ALPHA, &TRAIN_BETA, &EVAL_GAMMA, &TRAIN_DELTA];

struct FixtureCookbook;
impl Cookbook for FixtureCookbook {
    fn name(&self) -> &'static str {
        "fixture"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        FIXTURE
    }
}

/// A registry holding exactly the fixture cookbook — what the TUI
/// tests build their `App` from (stands in for a real cookbook crate's
/// `registry()`).
pub(super) fn test_registry() -> Catalog {
    let mut r = Catalog::new();
    r.register(Box::new(FixtureCookbook));
    r
}
