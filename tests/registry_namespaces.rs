// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Stage and recipe names never silently resolve to the wrong cookbook
//! (Quitetall/blut#174).
//!
//! Two test cookbooks, `a` and `b`, both register a stage `verify`. Each
//! writes its own cookbook's name, so a run shows which one ran, and a cache
//! hit shows which entry it read.

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use blut::checks::JsonlArtifact;
use blut::framework::Registry;
use blut::framework::artifact::ContentHash;
use blut::framework::cache::CacheHandle;
use blut::framework::cookbook::{Cookbook, NameError, RegistryError, ResolvedStage};
use blut::framework::error::StageError;
use blut::framework::executor::{ExecCtx, SequentialExecutor};
use blut::framework::plan::CompiledPlan;
use blut::framework::plan_spec::{PlanSpec, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::declarative::DeclarativeRecipe;
use blut::recipes::recipe::{RecipeCategory, RecipeDef};

fn write_line(ctx: &StageContext, line: &str) -> Result<JsonlArtifact, StageError> {
    std::fs::create_dir_all(&ctx.stage_dir).ok();
    let path = ctx.stage_dir.join("out.jsonl");
    std::fs::write(&path, format!("{{\"from\":\"{line}\"}}\n"))
        .map_err(|e| StageError::Backend(anyhow::anyhow!("write: {e}")))?;
    let content_hash = ContentHash::hash_file(&path)
        .map_err(|e| StageError::Backend(anyhow::anyhow!("hash: {e}")))?;
    Ok(JsonlArtifact { path, content_hash })
}

/// Declares a graph-source stage named `$name` that writes `$line`.
macro_rules! source_stage {
    ($ty:ident, $name:literal, $line:literal) => {
        struct $ty;
        #[async_trait]
        impl Stage for $ty {
            const NAME: &'static str = $name;
            const SCHEMA: u32 = 1;
            const RESOURCES: &'static [Resource] = &[Resource::Cpu];
            type Input = ();
            type Output = JsonlArtifact;
            type Args = ();
            async fn run(
                &self,
                ctx: &StageContext,
                _input: (),
                _args: &(),
            ) -> Result<JsonlArtifact, StageError> {
                write_line(ctx, $line)
            }
        }
    };
}

source_stage!(VerifyA, "verify", "a");
source_stage!(VerifyB, "verify", "b");
source_stage!(OnlyA, "only_a", "only-a");
source_stage!(Dotted, "x.dotted", "dotted");

fn fail_compile(_: serde_json::Value) -> Result<CompiledPlan, blut::framework::error::RecipeError> {
    Err(blut::framework::error::RecipeError::CompileFailed(
        "fixture".into(),
    ))
}

fn schema() -> serde_json::Value {
    serde_json::json!({"type": "object", "properties": {}})
}

macro_rules! recipe {
    ($id:ident, $name:literal) => {
        static $id: RecipeDef = RecipeDef {
            name: $name,
            description: "fixture",
            backend_id: "fixture",
            category: RecipeCategory::Eval,
            input_kinds: &[],
            output_kind: "checks.jsonl",
            schedule: None,
            args_schema_fn: schema,
            compile_fn: fail_compile,
        };
    };
}

recipe!(RECIPE_A, "report");
recipe!(RECIPE_B, "report");
recipe!(RECIPE_A_ONLY, "a_only");

struct CookbookA;
impl Cookbook for CookbookA {
    fn name(&self) -> &'static str {
        "a"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        static R: &[&RecipeDef] = &[&RECIPE_A, &RECIPE_A_ONLY];
        R
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static S: &[(&str, ErasedStageCtor)] = &[
            ("verify", || Arc::new(VerifyA)),
            ("only_a", || Arc::new(OnlyA)),
            ("x.dotted", || Arc::new(Dotted)),
        ];
        S
    }
    fn default_args(&self, recipe: &str) -> Option<String> {
        (recipe == "report").then(|| r#"{"from":"a"}"#.to_string())
    }
}

struct CookbookB;
impl Cookbook for CookbookB {
    fn name(&self) -> &'static str {
        "b"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        static R: &[&RecipeDef] = &[&RECIPE_B];
        R
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static S: &[(&str, ErasedStageCtor)] = &[("verify", || Arc::new(VerifyB))];
        S
    }
    fn default_args(&self, recipe: &str) -> Option<String> {
        (recipe == "report").then(|| r#"{"from":"b"}"#.to_string())
    }
}

fn registry() -> Registry {
    let mut reg = Registry::new();
    reg.register(Box::new(CookbookA));
    reg.register(Box::new(CookbookB));
    reg
}

fn spec(stage: &str) -> PlanSpec {
    PlanSpec {
        name: "ns".into(),
        nodes: vec![SpecNode {
            stage: stage.into(),
            args: serde_json::Value::Null,
            ..Default::default()
        }],
        edges: Vec::new(),
        condition_gates: Vec::new(),
        expansions: Vec::new(),
        version: 1,
    }
}

fn toml_recipe(stage: &str) -> DeclarativeRecipe {
    let body = format!("name = \"ns\"\nbackend = \"local\"\n\n[[stages]]\nstage = \"{stage}\"\n");
    DeclarativeRecipe::parse(&body, "ns.toml").expect("parse")
}

/// Run `plan` with `cache` as the shared cache; return the line its output
/// holds and the number of cache hits.
async fn run(plan: CompiledPlan, job: &Path, cache: &Path) -> (String, usize) {
    let mut ctx = ExecCtx::new(job.to_path_buf());
    ctx.cache = Arc::new(CacheHandle::job_local(job.join("_cache")).with_global(cache.into()));
    let result = SequentialExecutor::execute(plan, ctx)
        .await
        .expect("plan executes");
    let out: JsonlArtifact = result
        .final_output
        .expect("an output")
        .into_typed()
        .expect("a jsonl artifact");
    let text = std::fs::read_to_string(&out.path).expect("read output");
    (text.trim().to_string(), result.n_cache_hits)
}

fn line(from: &str) -> String {
    format!("{{\"from\":\"{from}\"}}")
}

fn ambiguous_verify() -> NameError {
    registry().resolve_stage("verify").unwrap_err()
}

#[test]
fn a_shared_short_name_is_ambiguous_and_lists_the_candidates() {
    match ambiguous_verify() {
        NameError::Ambiguous { name, candidates } => {
            assert_eq!(name, "verify");
            assert_eq!(candidates, vec!["a.verify", "b.verify"]);
        }
        other => panic!("expected Ambiguous, got {other:?}"),
    }
    let reg = registry();
    assert!(reg.find_erased_stage("verify").is_none(), "never picks one");
    assert!(reg.find_erased_stage("a.verify").is_some());
    assert!(matches!(
        reg.resolve_stage("nope"),
        Err(NameError::Unknown { .. })
    ));
}

#[test]
fn qualified_ids_resolve_to_their_own_cookbook() {
    let reg = registry();
    for cookbook in ["a", "b"] {
        let resolved = reg
            .resolve_stage(&format!("{cookbook}.verify"))
            .expect("resolves");
        assert_eq!(resolved.cookbook(), cookbook);
        assert_eq!(resolved.name(), "verify");
        assert!(matches!(
            resolved,
            ResolvedStage::Compiled { shared: true, .. }
        ));
    }
    let only = reg.resolve_stage("only_a").expect("unique short name");
    assert_eq!(only.qualified_id(), "a.only_a");
    assert!(matches!(
        only,
        ResolvedStage::Compiled { shared: false, .. }
    ));
}

#[test]
fn a_unique_short_name_that_contains_a_dot_still_resolves() {
    let reg = registry();
    let resolved = reg.resolve_stage("x.dotted").expect("dotted short name");
    assert_eq!(resolved.cookbook(), "a");
    assert_eq!(resolved.name(), "x.dotted");
    assert!(reg.resolve_stage("a.x.dotted").is_ok());
}

#[test]
fn recipes_resolve_by_the_same_rule() {
    let reg = registry();
    match reg.resolve_recipe("report") {
        Err(NameError::Ambiguous { candidates, .. }) => {
            assert_eq!(candidates, vec!["a.report", "b.report"]);
        }
        other => panic!("expected Ambiguous, got {other:?}"),
    }
    assert!(reg.find("report").is_none());
    let b = reg.resolve_recipe("b.report").expect("qualified recipe");
    assert_eq!(b.cookbook, "b");
    assert_eq!(b.def.name, "report");
    assert!(std::ptr::eq(reg.find("b.report").unwrap(), &RECIPE_B));
    assert!(std::ptr::eq(reg.find("a_only").unwrap(), &RECIPE_A_ONLY));
    // Defaults come from the cookbook that registers the named recipe.
    assert_eq!(
        reg.default_args("a.report").as_deref(),
        Some(r#"{"from":"a"}"#)
    );
    assert_eq!(
        reg.default_args("b.report").as_deref(),
        Some(r#"{"from":"b"}"#)
    );
    assert_eq!(
        reg.default_args("report"),
        None,
        "ambiguous: never picks one"
    );
    assert_eq!(reg.recipe_id("a", "report"), "a.report");
    assert_eq!(reg.recipe_id("a", "a_only"), "a_only");
}

#[test]
fn the_palette_lists_both_verify_stages_with_their_cookbooks() {
    let reg = registry();
    let palette = reg.ingredient_palette();
    let verify: Vec<(&str, &str)> = palette
        .iter()
        .filter(|i| i.stage == "verify")
        .map(|i| (i.cookbook.as_str(), i.stage.as_str()))
        .collect();
    assert_eq!(verify, vec![("a", "verify"), ("b", "verify")]);
    assert_eq!(palette.len(), 4, "every entry, none de-duplicated");
    assert_eq!(reg.stage_id("a", "verify"), "a.verify");
    assert_eq!(reg.stage_id("a", "only_a"), "only_a");
}

#[test]
fn an_ambiguous_stage_fails_in_a_toml_recipe_and_a_plan_spec() {
    let reg = registry();
    let toml = toml_recipe("verify").compile(&reg).err().expect("refused");
    let plan = spec("verify").compile(&reg).err().expect("refused");
    for message in [toml.to_string(), plan.to_string()] {
        assert!(
            message.contains("a.verify") && message.contains("b.verify"),
            "the error names both candidates: {message}"
        );
    }
}

#[test]
fn the_engine_cookbooks_pass_validation_and_share_no_stage_name() {
    let mut reg = Registry::new();
    blut::checks::register(&mut reg);
    blut::connectors::register(&mut reg);
    blut::commands::register(&mut reg);
    #[cfg(feature = "p2p")]
    blut::p2p::smoke::register(&mut reg);
    reg.validate().expect("engine cookbooks are valid");
    let palette = reg.ingredient_palette();
    assert!(!palette.is_empty());
    for i in &palette {
        assert_eq!(reg.stage_id(&i.cookbook, &i.stage), i.stage, "unique");
        assert!(matches!(
            reg.resolve_stage(&i.stage),
            Ok(ResolvedStage::Compiled { shared: false, .. })
        ));
    }
}

/// A cookbook with a chosen name and tables, for the validation cases.
struct Custom {
    name: &'static str,
    stages: &'static [(&'static str, ErasedStageCtor)],
    recipes: &'static [&'static RecipeDef],
}
impl Cookbook for Custom {
    fn name(&self) -> &'static str {
        self.name
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        self.recipes
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        self.stages
    }
}

fn invalid_registries() -> Vec<(&'static str, Registry, RegistryError)> {
    static TWICE: &[(&str, ErasedStageCtor)] = &[
        ("verify", || Arc::new(VerifyA)),
        ("verify", || Arc::new(VerifyA)),
    ];
    static RECIPE_TWICE: &[&RecipeDef] = &[&RECIPE_A, &RECIPE_A];
    let custom = |name, stages, recipes| Custom {
        name,
        stages,
        recipes,
    };

    let mut duplicate_cookbook = registry();
    duplicate_cookbook.register(Box::new(CookbookA));
    let mut stage_twice = Registry::new();
    stage_twice.register(Box::new(custom("c", TWICE, &[])));
    let mut recipe_twice = Registry::new();
    recipe_twice.register(Box::new(custom("c", &[], RECIPE_TWICE)));
    let mut dotted = Registry::new();
    dotted.register(Box::new(custom("c.d", &[], &[])));
    let mut empty = Registry::new();
    empty.register(Box::new(custom("", &[], &[])));
    vec![
        (
            "duplicate cookbook",
            duplicate_cookbook,
            RegistryError::DuplicateCookbook {
                name: "a".into(),
                first: 1,
                second: 3,
            },
        ),
        (
            "stage twice",
            stage_twice,
            RegistryError::DuplicateStage {
                cookbook: "c".into(),
                stage: "verify".into(),
                first: 1,
                second: 2,
            },
        ),
        (
            "recipe twice",
            recipe_twice,
            RegistryError::DuplicateRecipe {
                cookbook: "c".into(),
                recipe: "report".into(),
                first: 1,
                second: 2,
            },
        ),
        (
            "dotted cookbook name",
            dotted,
            RegistryError::BadCookbookName {
                name: "c.d".into(),
                registration: 1,
            },
        ),
        (
            "empty cookbook name",
            empty,
            RegistryError::BadCookbookName {
                name: String::new(),
                registration: 1,
            },
        ),
    ]
}

#[test]
fn validate_refuses_each_naming_conflict_and_names_both_sides() {
    registry().validate().expect("a and b are valid");
    for (case, reg, expected) in invalid_registries() {
        assert_eq!(reg.validate(), Err(expected), "{case}");
    }
}

#[test]
fn run_from_exits_with_the_usage_code_for_an_invalid_registry() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for (case, reg, expected) in invalid_registries() {
        let error = rt
            .block_on(blut::cli::run_from(reg, ["blut", "recipe", "list"]))
            .expect_err(case);
        assert_eq!(blut::cli::exit_code_of(&error), 2, "{case}");
        assert!(
            error.to_string().contains(&expected.to_string()),
            "{case}: {error}"
        );
    }
}

#[tokio::test]
async fn qualified_ids_run_their_own_stage_and_never_share_a_cache_entry() {
    let reg = registry();
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    // Same short name, schema, args and input: only the cookbook differs.
    let (out, hits) = run(
        toml_recipe("a.verify").compile(&reg).unwrap(),
        &td.path().join("j1"),
        &cache,
    )
    .await;
    assert_eq!((out, hits), (line("a"), 0));
    let (out, hits) = run(
        spec("b.verify").compile(&reg).unwrap(),
        &td.path().join("j2"),
        &cache,
    )
    .await;
    assert_eq!((out, hits), (line("b"), 0), "b never reads a's entry");
    // A second run of each hits its own entry.
    let (out, hits) = run(
        spec("a.verify").compile(&reg).unwrap(),
        &td.path().join("j3"),
        &cache,
    )
    .await;
    assert_eq!((out, hits), (line("a"), 1));
    let (out, hits) = run(
        toml_recipe("b.verify").compile(&reg).unwrap(),
        &td.path().join("j4"),
        &cache,
    )
    .await;
    assert_eq!((out, hits), (line("b"), 1));
}

#[tokio::test]
async fn a_qualified_id_hits_the_entry_its_unique_short_name_wrote() {
    let reg = registry();
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    let (out, hits) = run(
        spec("only_a").compile(&reg).unwrap(),
        &td.path().join("j1"),
        &cache,
    )
    .await;
    assert_eq!((out, hits), (line("only-a"), 0));
    let (out, hits) = run(
        toml_recipe("a.only_a").compile(&reg).unwrap(),
        &td.path().join("j2"),
        &cache,
    )
    .await;
    assert_eq!((out, hits), (line("only-a"), 1));
}

#[test]
fn remote_dispatch_refuses_a_shared_short_name() {
    let reg = registry();
    // Locally `a.verify` is fine; on the wire it would be `verify`, which the
    // receiver could not tell from `b.verify`.
    assert!(reg.instantiate_stage("a.verify").is_ok());
    match reg.instantiate_remote_stage("a.verify") {
        Err(NameError::Ambiguous { candidates, .. }) => {
            assert_eq!(candidates, vec!["a.verify", "b.verify"]);
        }
        Err(other) => panic!("expected Ambiguous, got {other:?}"),
        Ok(_) => panic!("expected a refusal"),
    }
    let only = reg
        .instantiate_remote_stage("a.only_a")
        .expect("a unique short name travels");
    assert_eq!(only.name(), "only_a");
}
