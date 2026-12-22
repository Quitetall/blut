// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
use crate::backends::LamuTrainerBackend;
use crate::framework::Compatible;
use crate::framework::artifact::{Artifact, ContentHash};
use crate::framework::cookbook::Cookbook;
use crate::framework::error::StageError;
use crate::framework::resource::Resource;
use crate::framework::stage::{ErasedStageCtor, Stage, StageContext};
use crate::recipes::recipe::RecipeDef;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Unit;
impl Artifact for Unit {
    const KIND: &'static str = "cli_toy.unit";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(b"cli_toy.unit")
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct ToyArgs {
    #[serde(default)]
    n: u32,
}

struct MakeUnit;
impl Compatible<LamuTrainerBackend> for MakeUnit {}
#[async_trait]
impl Stage for MakeUnit {
    const NAME: &'static str = "cli_toy_make_unit";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Unit;
    type Args = ToyArgs;
    async fn run(&self, _c: &StageContext, _i: (), _a: &ToyArgs) -> Result<Unit, StageError> {
        Ok(Unit)
    }
}

static ERASED: &[(&str, ErasedStageCtor)] = &[("cli_toy_make_unit", || Arc::new(MakeUnit))];
static NO_RECIPES: &[&RecipeDef] = &[];
struct ToyCookbook;
impl Cookbook for ToyCookbook {
    fn name(&self) -> &'static str {
        "cli_toy"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        NO_RECIPES
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        ERASED
    }
}

/// A registry holding only the toy cookbook.
pub(super) fn registry() -> crate::framework::Catalog {
    let mut reg = crate::framework::Catalog::new();
    reg.register(Box::new(ToyCookbook));
    reg
}

/// A one-node spec named `name`.
pub(super) fn spec(name: &str) -> crate::framework::plan_spec::PlanSpec {
    spec_with(name, 0)
}

/// A one-node spec whose stage arg `n` makes its fingerprint distinct.
pub(super) fn spec_with(name: &str, n: u32) -> crate::framework::plan_spec::PlanSpec {
    serde_json::from_value(serde_json::json!({
        "name": name,
        "version": 1,
        "edges": [],
        "nodes": [{"stage": "cli_toy_make_unit", "args": {"n": n}}],
    }))
    .expect("toy spec")
}
