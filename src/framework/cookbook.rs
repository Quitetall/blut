// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cookbook seam (the engine's recipe-registry mechanism).
//!
//! A "cookbook" is the unit a domain hands BLUT (ADR 0034 / ADR 0037):
//! a bundle of recipes plus the stages / artifacts they reference.
//! blut-core ships ZERO concrete cookbooks and ZERO recipes — it owns
//! only the [`Cookbook`] trait + the [`Registry`] that composes the live
//! catalog. The cookbook crates (`cookbook-lamu`, moved out at C2b;
//! `cookbook-lamquant`, moved out at C2a) define concrete `Cookbook`
//! impls and register their recipes at runtime; the binary in each
//! cookbook crate builds the registry and hands it to [`crate::cli::run`].
//!
//! Remaining lanes (`[[project_blut_cookbook_split]]`): split each
//! cookbook crate to its own repo (C2c); populate [`Cookbook::stages`] /
//! [`Cookbook::artifacts`] (today DESCRIPTORS only — name / kind /
//! schema, not executable handles).

use blut_types::experiment::{ExperimentHints, MetricDef, SuiteDef};

use crate::framework::error_domain::ErrorDomainDef;
use crate::recipes::recipe::{RecipeCategory, RecipeDef};
use std::future::Future;
use std::pin::Pin;

/// A cookbook's optional bespoke TUI, launched from inside the BLUT console.
///
/// BLUT's own surface is the engine console (mesh / DAG / broker / ε / cache /
/// governance). A cookbook MAY additionally ship a domain TUI — a training
/// cockpit, a dataset browser, a domain dashboard — and expose it here. The
/// console DETECTS the cookbooks that provide one (via [`Registry::cookbook_tuis`])
/// and offers them in its selector, so an operator can open a cookbook's TUI or
/// stay in BLUT. A cookbook without one is still fully usable from the console
/// (build + inspect a DAG, run via the CLI); the TUI is a convenience, not a
/// requirement.
pub trait CookbookTui: Send + Sync {
    /// Short label shown in the console's cookbook selector (e.g. "LamQuant").
    fn label(&self) -> &str;
    /// One-line description of what this cookbook's TUI does.
    fn about(&self) -> &str {
        ""
    }
    /// Run the cookbook's TUI to completion. It owns the terminal while active
    /// (BLUT restores its own console on return). `reg` is the live registry
    /// (the cookbook's ingredients / courses / recipes), passed by shared `Arc`
    /// so the impl can hand it straight to a `blut::tui` entry that owns it.
    /// Returned as a boxed future so the trait stays object-safe without an
    /// `async_trait` dep.
    fn run<'a>(
        &'a self,
        reg: std::sync::Arc<Registry>,
    ) -> Pin<Box<dyn Future<Output = anyhow::Result<()>> + 'a>>;
}

/// Lightweight descriptor for a stage a cookbook declares. Name /
/// kind / schema only — NOT an executable handle (extraction
/// deferred).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageDescriptor {
    pub name: &'static str,
    pub input_kind: &'static str,
    pub output_kind: &'static str,
    pub schema: u32,
}

/// Descriptor for an artifact KIND a cookbook's stages produce /
/// consume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArtifactDescriptor {
    pub kind: &'static str,
    pub schema: u32,
}

/// One ingredient in the DAG-builder palette: a registered stage plus its
/// resolved artifact kinds. `input_kind == "()"` marks a graph-input (seed)
/// stage that can start a plan; `element_kind` is `Some` for a list-producing
/// stage (a `map_output` parent). Produced by [`Registry::ingredient_palette`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ingredient {
    pub stage: String,
    pub input_kind: String,
    pub output_kind: String,
    pub element_kind: Option<String>,
}

/// A cookbook is a self-contained bundle of recipes (plus the stages /
/// artifacts they reference). The seam for ADR-0034 "BLUT owns
/// recipes / artifacts". blut-core defines the trait; concrete impls
/// live in cookbook crates.
pub trait Cookbook: Send + Sync + 'static {
    fn name(&self) -> &'static str;
    fn recipes(&self) -> &'static [&'static RecipeDef];
    /// Descriptors only (deferred: executable dispatch). Default empty
    /// so a cookbook can declare recipes without yet enumerating its
    /// stages.
    fn stages(&self) -> &'static [StageDescriptor] {
        &[]
    }
    /// Descriptors only (deferred). Default empty.
    fn artifacts(&self) -> &'static [ArtifactDescriptor] {
        &[]
    }
    /// EXECUTABLE erased stage constructors keyed by name (Phase G / C3) —
    /// the dispatch side of [`stages`](Self::stages). A declarative `.toml`
    /// recipe resolves a stage NAME here, calls the ctor to get a fresh
    /// `Arc<dyn StageDyn>`, and wires a runtime-kind-checked chain. Default
    /// empty so a cookbook opts in; each entry's ctor MUST yield a stage
    /// that is `Compatible` with the cookbook's backend (the cookbook owns
    /// both, so this holds by construction).
    fn stages_erased(&self) -> &'static [(&'static str, crate::framework::stage::ErasedStageCtor)] {
        &[]
    }
    /// Pre-baked args JSON for one of this cookbook's recipes (domain
    /// data — e.g. default corpus paths), used to prefill the TUI args
    /// editor. Default `None` so non-domain cookbooks need no impl; the
    /// TUI falls back to the schemars template. Keeps domain paths OUT of
    /// blut-core (they live with the cookbook).
    fn default_args(&self, _recipe: &str) -> Option<String> {
        None
    }
    /// Error-code catalogs this cookbook registers via
    /// [`crate::register_error_domain!`] (ADR 0072 A4). Default empty —
    /// most cookbooks don't need one, and none does yet (a later
    /// cookbook-side workflow adds the first one); `blut errors list`
    /// prints "no error domains registered" when the union across every
    /// registered cookbook is empty rather than assuming one exists.
    fn error_domains(&self) -> &'static [&'static ErrorDomainDef] {
        &[]
    }
    /// This cookbook's optional bespoke TUI (see [`CookbookTui`]). Default
    /// `None` — a cookbook is fully usable from the BLUT console without one.
    /// The `Some` cookbooks surface in the console's cookbook selector.
    fn tui(&self) -> Option<Box<dyn CookbookTui>> {
        None
    }
    /// The build this cookbook came from, folded into every stage cache key
    /// ([`crate::framework::code_identity`]). Implement it as
    /// `Some(blut::cookbook_identity!())`. The default `None` leaves the
    /// cache unable to tell two builds of this cookbook apart, and the CLI
    /// warns about it.
    fn identity(&self) -> Option<crate::framework::code_identity::BuildIdentity> {
        None
    }
    /// The benchmark suites this cookbook offers to experiments, which name one
    /// in `[suite] name` (docs/EXPERIMENTS.md). The engine knows no suite.
    fn eval_suites(&self) -> Vec<SuiteDef> {
        Vec::new()
    }
    /// The metrics this cookbook's suites report: which way each is better, its
    /// unit, what it means.
    fn metric_defs(&self) -> Vec<MetricDef> {
        Vec::new()
    }
    /// How an experiment should use `recipe`, one of this cookbook's: the stage
    /// that makes the model and the arguments that take the seed and the run
    /// name. The engine never guesses them.
    fn experiment_hints(&self, _recipe: &str) -> Option<ExperimentHints> {
        None
    }
}

/// Runtime registry that ingests cookbooks: holds boxed cookbooks and
/// exposes `find` / `by_category` / `all` over their union. This is the
/// live catalog source for the CLI (the cookbook binary builds one and
/// passes it to [`crate::cli::run`]) and the TUI (which indexes the
/// composed catalog, not any static slice).
pub struct Registry {
    cookbooks: Vec<Box<dyn Cookbook>>,
    store_backends: Vec<Box<dyn crate::framework::store_backend::StoreBackend>>,
}

impl Registry {
    pub fn new() -> Self {
        Self {
            cookbooks: Vec::new(),
            store_backends: Vec::new(),
        }
    }

    pub fn register(&mut self, c: Box<dyn Cookbook>) {
        self.cookbooks.push(c);
    }

    /// Register a remote cache store backend (#143). `BLUT_REMOTE_CACHE`
    /// locations with its [`scheme`](crate::framework::store_backend::StoreBackend::scheme)
    /// open through it; a later registration of the same scheme replaces an
    /// earlier one. A registered `file` backend also takes plain paths.
    pub fn register_store_backend(
        &mut self,
        backend: Box<dyn crate::framework::store_backend::StoreBackend>,
    ) {
        self.store_backends.push(backend);
    }

    /// The backend registered last for `scheme` (case-insensitive).
    pub(crate) fn store_backend(
        &self,
        scheme: &str,
    ) -> Option<&dyn crate::framework::store_backend::StoreBackend> {
        self.store_backends
            .iter()
            .rev()
            .find(|backend| backend.scheme().eq_ignore_ascii_case(scheme))
            .map(|backend| backend.as_ref())
    }

    /// The code these cookbooks and this engine make up: what
    /// [`crate::cli::run`] installs as the process's cache identity.
    pub fn code_identity(&self) -> crate::framework::code_identity::CodeIdentity {
        use crate::framework::code_identity::{BuildIdentity, CodeIdentity};
        let engine = BuildIdentity::engine();
        let mut id = CodeIdentity::with_engine(engine.clone());
        for c in &self.cookbooks {
            match c.identity() {
                // The engine's own cookbooks add nothing the engine does not.
                Some(b) if b == engine => {}
                Some(b) => id = id.with_cookbook(b),
                None => id = id.with_unidentified(c.name()),
            }
        }
        id
    }

    /// A registry with the same erased stages and nothing else, owned
    /// independently of `self`. Every cookbook's stage table is `'static`, so
    /// this copies pointers; it is what an execution adapter that resolves
    /// stages by name needs to outlive a borrowed registry.
    #[cfg(feature = "cloud")]
    pub(crate) fn stages_only(&self) -> Registry {
        struct Stages {
            name: &'static str,
            stages: &'static [(&'static str, crate::framework::stage::ErasedStageCtor)],
        }
        impl Cookbook for Stages {
            fn name(&self) -> &'static str {
                self.name
            }
            fn recipes(&self) -> &'static [&'static RecipeDef] {
                &[]
            }
            fn stages_erased(
                &self,
            ) -> &'static [(&'static str, crate::framework::stage::ErasedStageCtor)] {
                self.stages
            }
        }
        let mut out = Registry::new();
        for c in &self.cookbooks {
            out.register(Box::new(Stages {
                name: c.name(),
                stages: c.stages_erased(),
            }));
        }
        out
    }

    pub fn all(&self) -> impl Iterator<Item = &'static RecipeDef> + '_ {
        self.cookbooks
            .iter()
            .flat_map(|c| c.recipes().iter().copied())
    }

    pub fn find(&self, name: &str) -> Option<&'static RecipeDef> {
        self.all().find(|r| r.name == name)
    }

    pub fn by_category(
        &self,
        cat: RecipeCategory,
    ) -> impl Iterator<Item = &'static RecipeDef> + '_ {
        self.all().filter(move |r| r.category == cat)
    }

    /// Every registered `ErrorDomain` catalog, unioned across every
    /// registered cookbook (ADR 0072 A4) — mirrors [`Registry::all`]'s
    /// composition over `Cookbook::recipes`. Empty until a cookbook calls
    /// [`crate::register_error_domain!`]; `blut errors list` handles that
    /// gracefully rather than assuming a catalog exists.
    pub fn all_error_domains(&self) -> impl Iterator<Item = &'static ErrorDomainDef> + '_ {
        self.cookbooks
            .iter()
            .flat_map(|c| c.error_domains().iter().copied())
    }

    /// The ingredient palette: every registered stage (across all cookbooks),
    /// with its resolved input/output kinds, sorted + de-duplicated by name —
    /// the building blocks the console DAG builder composes into a `PlanSpec`.
    /// Each stage is constructed once to read its kinds (ctors are trivial
    /// `Arc::new`); nothing runs.
    pub fn ingredient_palette(&self) -> Vec<Ingredient> {
        let mut out: Vec<Ingredient> = self
            .cookbooks
            .iter()
            .flat_map(|c| c.stages_erased().iter().copied())
            .map(|(name, ctor)| {
                let s = ctor();
                Ingredient {
                    stage: name.to_string(),
                    input_kind: s.input_kind().to_string(),
                    output_kind: s.output_kind().to_string(),
                    element_kind: s.output_element_kind().map(str::to_string),
                }
            })
            .collect();
        out.sort_by(|a, b| a.stage.cmp(&b.stage));
        out.dedup_by(|a, b| a.stage == b.stage);
        out
    }

    /// Detect the registered cookbooks that ship their own TUI (in registration
    /// order). BLUT's console lists these in its selector so an operator can open
    /// a cookbook's TUI or stay in the console. Empty when no cookbook provides
    /// one — the console is then the whole surface.
    pub fn cookbook_tuis(&self) -> Vec<Box<dyn CookbookTui>> {
        self.cookbooks.iter().filter_map(|c| c.tui()).collect()
    }

    /// Pre-baked args JSON for a recipe, from whichever registered
    /// cookbook owns it (first match wins). `None` if no cookbook
    /// supplies defaults — the caller falls back to the schema template.
    pub fn default_args(&self, recipe: &str) -> Option<String> {
        self.cookbooks.iter().find_map(|c| c.default_args(recipe))
    }

    /// Every suite the registered cookbooks offer, in registration order.
    pub fn eval_suites(&self) -> Vec<SuiteDef> {
        self.cookbooks
            .iter()
            .flat_map(|c| c.eval_suites())
            .collect()
    }

    /// The suite named `name` (first match wins).
    pub fn suite(&self, name: &str) -> Option<SuiteDef> {
        self.eval_suites()
            .into_iter()
            .find(|suite| suite.name == name)
    }

    /// Every metric the registered cookbooks describe, in registration order.
    pub fn metric_defs(&self) -> Vec<MetricDef> {
        self.cookbooks
            .iter()
            .flat_map(|c| c.metric_defs())
            .collect()
    }

    /// The description of the metric `name` (first match wins).
    pub fn metric_def(&self, name: &str) -> Option<MetricDef> {
        self.metric_defs()
            .into_iter()
            .find(|metric| metric.name == name)
    }

    /// How an experiment should use `recipe`, from whichever cookbook says so
    /// (first match wins).
    pub fn experiment_hints(&self, recipe: &str) -> Option<ExperimentHints> {
        self.cookbooks
            .iter()
            .find_map(|c| c.experiment_hints(recipe))
    }

    /// Resolve an erased stage CONSTRUCTOR by name across all registered
    /// cookbooks (C3 / declarative recipes; first match wins). `None` if no
    /// cookbook exposes a stage with that name in [`Cookbook::stages_erased`].
    pub fn find_erased_stage(
        &self,
        name: &str,
    ) -> Option<crate::framework::stage::ErasedStageCtor> {
        self.cookbooks
            .iter()
            .flat_map(|c| c.stages_erased().iter().copied())
            .find(|(n, _)| *n == name)
            .map(|(_, ctor)| ctor)
    }

    /// The best starting-point args JSON for a recipe (E2): the schema-derived
    /// template (every `#[serde(default)]` value + a `<TODO>` for each required
    /// field) with the owning cookbook's `default_args` overlay merged ON TOP
    /// (domain paths + curated non-default starts win). This makes the serde
    /// defaults the single source — a cookbook overlay no longer duplicates
    /// them, so they can't drift. Pretty-printed; `"{}"` if the recipe is
    /// unknown and no overlay exists.
    pub fn prefill_args(&self, recipe: &str) -> String {
        use serde_json::Value;
        let mut merged = match self.find(recipe).map(crate::recipes::recipe::args_template) {
            Some(Value::Object(m)) => m,
            _ => serde_json::Map::new(),
        };
        if let Some(overlay) = self.default_args(recipe) {
            // Shallow merge (top-level keys only) — args are flat today; a
            // future nested-arg recipe would need a deep merge here.
            match serde_json::from_str::<Value>(&overlay) {
                Ok(Value::Object(ov)) => {
                    for (k, v) in ov {
                        merged.insert(k, v); // overlay wins
                    }
                }
                other => tracing::warn!(
                    "cookbook overlay for '{recipe}' is not a JSON object ({other:?}); \
                     using schema template only"
                ),
            }
        }
        serde_json::to_string_pretty(&Value::Object(merged)).unwrap_or_else(|_| "{}".into())
    }
}

impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test-only `RecipeDef` fixture (domain-free) so the registry
    /// composition logic can be exercised without any concrete cookbook.
    static FIXTURE_A: RecipeDef = RecipeDef {
        name: "alpha_train",
        description: "fixture train recipe",
        backend_id: "fixture",
        category: RecipeCategory::Train,
        input_kinds: &["dataset.jsonl"],
        output_kind: "checkpoint.hf",
        schedule: None,
        args_schema_fn: || serde_json::json!({"type": "object", "properties": {}}),
        compile_fn: |_| {
            Err(crate::framework::error::RecipeError::CompileFailed(
                "fixture".into(),
            ))
        },
    };
    static FIXTURE_B: RecipeDef = RecipeDef {
        name: "beta_eval",
        description: "fixture eval recipe",
        backend_id: "fixture",
        category: RecipeCategory::Eval,
        input_kinds: &["checkpoint.hf"],
        output_kind: "eval.report",
        schedule: None,
        args_schema_fn: || serde_json::json!({"type": "object", "properties": {}}),
        compile_fn: |_| {
            Err(crate::framework::error::RecipeError::CompileFailed(
                "fixture".into(),
            ))
        },
    };
    static FIXTURES: &[&RecipeDef] = &[&FIXTURE_A, &FIXTURE_B];

    /// A test-only cookbook wrapping the fixture recipes. blut-core ships
    /// no concrete cookbook, so the registry tests bring their own.
    struct FixtureCookbook;
    impl Cookbook for FixtureCookbook {
        fn name(&self) -> &'static str {
            "fixture"
        }
        fn recipes(&self) -> &'static [&'static RecipeDef] {
            FIXTURES
        }
    }

    fn registry() -> Registry {
        let mut r = Registry::new();
        r.register(Box::new(FixtureCookbook));
        r
    }

    #[test]
    fn empty_registry_has_no_recipes() {
        let r = Registry::new();
        assert_eq!(r.all().count(), 0, "blut-core ships no recipes");
        assert!(r.find("anything").is_none());
    }

    /// ADR 0072 A4: no cookbook has called `register_error_domain!` yet (a
    /// later cookbook-side workflow adds the first one), so the union must
    /// be empty and iterable without panicking — the composition `blut
    /// errors list` runs before it can print "no error domains
    /// registered".
    #[test]
    fn empty_registry_has_no_error_domains() {
        let r = Registry::new();
        assert_eq!(r.all_error_domains().count(), 0);
    }

    /// A registered cookbook that only declares recipes (no
    /// `error_domains()` override, per the default-empty trait method)
    /// contributes nothing to the union either.
    #[test]
    fn registered_cookbook_with_no_error_domains_contributes_none() {
        let r = registry();
        assert_eq!(r.all_error_domains().count(), 0);
    }

    #[test]
    fn registry_finds_registered_recipe() {
        let r = registry();
        assert!(r.find("alpha_train").is_some());
        assert!(r.find("nope").is_none());
    }

    #[test]
    fn registry_by_category_filters() {
        let r = registry();
        assert!(
            r.by_category(RecipeCategory::Train)
                .any(|r| r.name == "alpha_train")
        );
        assert!(
            r.by_category(RecipeCategory::Eval)
                .any(|r| r.name == "beta_eval")
        );
        assert!(
            !r.by_category(RecipeCategory::Eval)
                .any(|r| r.name == "alpha_train")
        );
    }

    #[test]
    fn prefill_args_merges_schema_template_then_overlay() {
        // E2: schema defaults (single source) ⊕ cookbook domain overlay,
        // overlay wins. Proves `preset` no longer needs hand-duplicating and
        // that a curated non-default (`subband: true`) overrides the type
        // default (`false`).
        fn dfp() -> String {
            "production".into()
        }
        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        struct PrefillArgs {
            #[serde(default = "dfp")]
            preset: String,
            #[serde(default)]
            subband: bool, // type default false
            lma_root: String, // required → <TODO> in template, overlaid below
        }
        static DEF: RecipeDef = RecipeDef {
            name: "prefill_recipe",
            description: "d",
            backend_id: "b",
            category: RecipeCategory::Train,
            input_kinds: &[],
            output_kind: "k",
            schedule: None,
            args_schema_fn: || crate::recipes::recipe::schema_of::<PrefillArgs>(),
            compile_fn: |_| {
                Err(crate::framework::error::RecipeError::CompileFailed(
                    "x".into(),
                ))
            },
        };
        static DEFS: &[&RecipeDef] = &[&DEF];
        struct PrefillCookbook;
        impl Cookbook for PrefillCookbook {
            fn name(&self) -> &'static str {
                "prefill"
            }
            fn recipes(&self) -> &'static [&'static RecipeDef] {
                DEFS
            }
            fn default_args(&self, recipe: &str) -> Option<String> {
                (recipe == "prefill_recipe")
                    .then(|| r#"{"lma_root":"/data/lma","subband":true}"#.to_string())
            }
        }
        let mut r = Registry::new();
        r.register(Box::new(PrefillCookbook));
        let v: serde_json::Value = serde_json::from_str(&r.prefill_args("prefill_recipe")).unwrap();
        assert_eq!(
            v["preset"],
            serde_json::json!("production"),
            "template default"
        );
        assert_eq!(
            v["lma_root"],
            serde_json::json!("/data/lma"),
            "overlay path"
        );
        assert_eq!(
            v["subband"],
            serde_json::json!(true),
            "overlay must win over the template's type default (false)"
        );
    }

    #[test]
    fn registry_all_composes_union() {
        use std::collections::BTreeSet;
        let r = registry();
        let composed: BTreeSet<&str> = r.all().map(|r| r.name).collect();
        let expected: BTreeSet<&str> = FIXTURES.iter().map(|r| r.name).collect();
        assert_eq!(composed, expected);
    }

    #[test]
    fn descriptors_default_empty() {
        // Documents the deferred stage/artifact extraction.
        assert!(FixtureCookbook.stages().is_empty());
        assert!(FixtureCookbook.artifacts().is_empty());
    }

    #[test]
    fn default_args_defaults_to_none() {
        // A cookbook with no override returns None (TUI falls back to the
        // schemars template).
        let r = registry();
        assert!(r.default_args("alpha_train").is_none());
    }
}
