// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The recipe `node`, which runs one node: its args are the node's
//! [`NodeArgs`]. A node that holds GPUs runs as `node_gpu`, else as `node`. A
//! node whose only output is of kind `blut.items` is followed by
//! `node_to_eval_report`, so the plan ends in an `eval.report`.

use std::sync::Arc;

use blut_types::cookbook::{ITEMS_KIND, NODE_RECIPE, NodeArgs};

use super::adapters::{ItemsReportArgs, NodeToEvalReport};
use super::output::NODE_OUTPUT_KIND;
use super::stage::{NodeGpuStage, NodeStage};
use crate::framework::error::RecipeError;
use crate::framework::plan::CompiledPlan;
use crate::framework::stage::StageDyn;
use crate::recipes::recipe::{RecipeCategory, RecipeDef};

/// The recipe `node`.
pub static NODE_RECIPE_DEF: RecipeDef = RecipeDef {
    name: NODE_RECIPE,
    description: "Run one node of a cookbook or a script, from its pinned arguments",
    backend_id: "commands",
    category: RecipeCategory::Pipeline,
    input_kinds: &[],
    output_kind: NODE_OUTPUT_KIND,
    schedule: None,
    args_schema_fn: crate::recipes::recipe::schema_of::<NodeArgs>,
    compile_fn: compile,
};

/// Whether `args` scores items: its only output is of kind `blut.items`.
pub fn scores_items(args: &NodeArgs) -> bool {
    args.outputs.len() == 1 && args.outputs.values().all(|out| out.kind == ITEMS_KIND)
}

/// The plan of one node, and its report stage when it scores items.
pub fn compile(raw: serde_json::Value) -> Result<CompiledPlan, RecipeError> {
    let args: NodeArgs =
        serde_json::from_value(raw.clone()).map_err(|e| RecipeError::InvalidArgs {
            field: None,
            message: format!("the args of recipe `{NODE_RECIPE}` are a node's arguments: {e}"),
        })?;
    let stage: Arc<dyn StageDyn> = if args.gpus > 0 {
        Arc::new(NodeGpuStage)
    } else {
        Arc::new(NodeStage)
    };
    let mut chain = vec![(stage, raw.clone())];
    if scores_items(&args) {
        let report = serde_json::to_value(ItemsReportArgs::default())
            .map_err(|e| RecipeError::CompileFailed(e.to_string()))?;
        chain.push((Arc::new(NodeToEvalReport) as Arc<dyn StageDyn>, report));
    }
    CompiledPlan::from_erased_chain(NODE_RECIPE, raw, chain)
        .map_err(|e| RecipeError::CompileFailed(format!("recipe `{NODE_RECIPE}`: {e}")))
}
