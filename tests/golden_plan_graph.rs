// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! G0 plan-shape goldens (blut#146): the persisted plan structure
//! (`CompiledPlan::graph_structure`, written to `<job>/plan.json`) and the
//! serialized `PlanSpec` of a three-node spec, recorded from unmodified
//! behaviour. A field added later must stay off the wire when unset, or
//! these goldens change.
//!
//! The goldens live in `tests/goldens/plan_graph.json` and
//! `tests/goldens/plan_spec.json`; there is no bless switch, and a mismatch
//! prints the actual text.

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::StageError;
use blut::framework::plan_spec::PlanSpec;
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use serde::{Deserialize, Serialize};
use serde_json::json;

const GRAPH_GOLDEN: &str = include_str!("goldens/plan_graph.json");
const SPEC_GOLDEN: &str = include_str!("goldens/plan_spec.json");

/// Free-form args: the plan-shape goldens care about how args are carried,
/// not what a stage does with them.
type LooseArgs = serde_json::Value;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Word(String);

impl Artifact for Word {
    const KIND: &'static str = "golden-plan-graph.word";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(self.0.as_bytes())
    }

    fn primary_path(&self) -> &Path {
        Path::new("")
    }
}

/// Graph root.
struct EmitStage;

#[async_trait]
impl Stage for EmitStage {
    const NAME: &'static str = "golden_graph_emit";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Word;
    type Args = LooseArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &LooseArgs,
    ) -> Result<Word, StageError> {
        Ok(Word("emitted".into()))
    }
}

/// Two-input merge.
struct ConcatStage;

#[async_trait]
impl Stage for ConcatStage {
    const NAME: &'static str = "golden_graph_concat";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = (Word, Word);
    type Output = Word;
    type Args = LooseArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: (Word, Word),
        _args: &LooseArgs,
    ) -> Result<Word, StageError> {
        Ok(Word(format!("{}{}", input.0.0, input.1.0)))
    }
}

struct GraphCookbook;

impl Cookbook for GraphCookbook {
    fn name(&self) -> &'static str {
        "golden-plan-graph"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("golden_graph_emit", || Arc::new(EmitStage)),
            ("golden_graph_concat", || Arc::new(ConcatStage)),
        ];
        STAGES
    }
}

/// Two roots feeding one merge, with scalar, nested and array args. The
/// second root lists its edge first so the golden pins edge order too.
fn spec() -> PlanSpec {
    serde_json::from_value(json!({
        "name": "golden-plan-graph",
        "nodes": [
            {"stage": "golden_graph_emit", "args": {"label": "left", "seed": 7}},
            {"stage": "golden_graph_emit", "args": {"label": "right", "opts": {"deep": true}, "rate": 0.5}},
            {"stage": "golden_graph_concat", "args": {"label": "join", "weights": [1, 2]}}
        ],
        "edges": [[1, 2], [0, 2]]
    }))
    .expect("golden PlanSpec parses")
}

fn assert_golden(name: &str, golden: &str, actual: &str) {
    let golden = golden.replace("\r\n", "\n");
    assert!(
        golden == actual,
        "golden {name} differs from current behaviour; fix the change, or update \
         tests/goldens/{name} only if the change is intended.\n--- golden ---\n{golden}\
         --- actual ---\n{actual}--- end ---"
    );
}

#[test]
fn compiled_graph_structure_matches_golden() {
    let mut registry = Registry::new();
    registry.register(Box::new(GraphCookbook));
    let plan = spec().compile(&registry).expect("golden PlanSpec compiles");
    let graph = plan
        .graph_structure()
        .expect("acyclic plan has a structure");
    let actual = serde_json::to_string_pretty(&graph).expect("PlanGraph serializes") + "\n";
    assert_golden("plan_graph.json", GRAPH_GOLDEN, &actual);
}

#[test]
fn parsed_plan_spec_serializes_to_golden() {
    let actual = serde_json::to_string(&spec()).expect("PlanSpec serializes") + "\n";
    assert_golden("plan_spec.json", SPEC_GOLDEN, &actual);
}
