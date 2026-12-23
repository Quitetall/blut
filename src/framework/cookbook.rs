// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cookbook seam (the engine's recipe-registry mechanism).
//!
//! A "cookbook" is the unit a domain hands BLUT (ADR 0034 / ADR 0037):
//! a bundle of recipes plus the stages / artifacts they reference.
//! blut-core ships ZERO concrete cookbooks and ZERO recipes — it owns
//! only the [`Cookbook`] trait + the [`Catalog`] that composes the live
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

use crate::framework::artifact::ContentHash;
use crate::framework::async_io::TrainingIoHints;
use crate::framework::error::StageError;
use crate::framework::error_domain::ErrorDomainDef;
use crate::framework::resource::Resource;
use crate::framework::stage::{
    ErasedArtifact, InProcessArtifact, PipelineManifest, StageContext, StageExecutionBoundary,
    StagePlacement,
};
use crate::recipes::recipe::{RecipeCategory, RecipeDef};
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;

/// A cookbook's optional bespoke TUI, launched from inside the BLUT console.
///
/// BLUT's own surface is the engine console (mesh / DAG / broker / ε / cache /
/// governance). A cookbook MAY additionally ship a domain TUI — a training
/// cockpit, a dataset browser, a domain dashboard — and expose it here. The
/// console DETECTS the cookbooks that provide one (via [`Catalog::cookbook_tuis`])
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
        reg: std::sync::Arc<Catalog>,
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

/// One stage in the DAG-builder palette: a registered stage plus its
/// resolved artifact kinds. ("Ingredient" is this type's name from an older
/// taxonomy; it is a stage, see docs/GLOSSARY.md.) `input_kind == "()"` marks a graph-input (seed)
/// stage that can start a plan; `element_kind` is `Some` for a list-producing
/// stage (a `map_output` parent). Produced by [`Catalog::ingredient_palette`].
/// `stage` is the short name; `cookbook` is the cookbook that registered it, so
/// two cookbooks' stages of one name stay apart ([`Catalog::stage_id`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ingredient {
    pub stage: String,
    pub cookbook: String,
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
    /// The artifact kinds this cookbook OWNS: the kinds its stages are the
    /// producers of, and that no other registered cookbook may declare
    /// ([`Catalog::validate`] refuses two owners of one kind). Default empty,
    /// so a cookbook that declares nothing keeps working.
    ///
    /// A producer exports its artifact types (or a `pub const` of each kind),
    /// and a consumer names a kind as `<T as Artifact>::KIND` or that constant,
    /// never a retyped string literal: a retyped literal is how a misspelled
    /// kind gets in. A NEW kind is named `<cookbook>.<kind>` (the engine's own
    /// use `blut.` or `node.`); existing kinds are never renamed, because a
    /// kind is part of every cache key that involves it.
    fn artifacts(&self) -> &'static [ArtifactDescriptor] {
        &[]
    }
    /// The kinds this cookbook's stages accept from outside any registered
    /// producer: files a person names on disk, uploads, a manifest input.
    /// [`Catalog::check_kinds`] accepts a consumed kind listed here without
    /// a producer. Default empty.
    fn graph_inputs(&self) -> &'static [&'static str] {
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
    /// cookbook-side workflow adds the first one); `blut catalog errors`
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
    /// The metric that says how well a run of `recipe`, one of this
    /// cookbook's, did: what `blut results` and `blut hpo run` use when no
    /// `--metric` is given. Its direction comes from [`Cookbook::metric_defs`]
    /// when that lists it. The engine names no metric of its own, so `None`
    /// (the default) makes those commands require `--metric`.
    fn primary_metric(&self, _recipe: &str) -> Option<String> {
        None
    }
}

/// The cookbook catalog: holds boxed cookbooks and exposes `find` /
/// `by_category` / `all` over their union. This is the live catalog source
/// for the CLI (the cookbook binary builds one and passes it to
/// [`crate::cli::run`]), for `blut catalog export|check` and for the TUI
/// (which indexes the composed catalog, not any static slice).
///
/// Named `Registry` until 0.4; [`Registry`] stays as a deprecated alias until
/// 0.5. It is not the model registry ([`crate::model_registry`], `blut
/// model`) and not the dataset catalog ([`crate::catalog`], `blut dataset
/// catalog`).
pub struct Catalog {
    cookbooks: Vec<Box<dyn Cookbook>>,
    store_backends: Vec<Box<dyn crate::framework::store_backend::StoreBackend>>,
    /// Installed cookbooks, read from their pinned copies
    /// ([`crate::cookbooks::install::load_into`]).
    manifests: Vec<crate::cookbooks::install::ManifestCookbook>,
    /// Installed cookbooks that could not be loaded, with the reason.
    broken_manifests: Vec<(String, String)>,
}

impl Catalog {
    pub fn new() -> Self {
        Self {
            cookbooks: Vec::new(),
            store_backends: Vec::new(),
            manifests: Vec::new(),
            broken_manifests: Vec::new(),
        }
    }

    pub fn register(&mut self, c: Box<dyn Cookbook>) {
        self.cookbooks.push(c);
    }

    /// Add an installed cookbook. Its nodes resolve as stages
    /// ([`ResolvedStage::Manifest`]) and its recipes are listed beside the
    /// compiled ones. It adds nothing to [`Catalog::code_identity`]: each
    /// node's arguments carry its code id.
    pub fn register_manifest(&mut self, cookbook: crate::cookbooks::install::ManifestCookbook) {
        self.manifests.push(cookbook);
    }

    /// Record that installed cookbook `name` could not be loaded, so a plan
    /// that names it is told why instead of "unknown stage".
    pub fn register_broken_manifest(&mut self, name: &str, reason: impl Into<String>) {
        self.broken_manifests
            .push((name.to_string(), reason.into()));
    }

    /// The installed cookbooks, in registration order.
    pub fn manifests(&self) -> &[crate::cookbooks::install::ManifestCookbook] {
        &self.manifests
    }

    /// The installed cookbook `name`.
    pub fn manifest(&self, name: &str) -> Option<&crate::cookbooks::install::ManifestCookbook> {
        self.manifests.iter().find(|m| m.name() == name)
    }

    /// Installed cookbooks that could not be loaded: `(name, reason)`.
    pub fn broken_manifests(&self) -> &[(String, String)] {
        &self.broken_manifests
    }

    /// The names of the cookbooks compiled into this binary, in registration
    /// order.
    pub fn compiled_cookbook_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.cookbooks.iter().map(|c| c.name())
    }

    /// The short names of the stages compiled cookbook `name` registers.
    pub fn compiled_stage_names(&self, name: &str) -> Vec<&'static str> {
        self.cookbooks
            .iter()
            .filter(|c| c.name() == name)
            .flat_map(|c| c.stages_erased().iter().map(|(stage, _)| *stage))
            .collect()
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
    pub(crate) fn stages_only(&self) -> Catalog {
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
        let mut out = Catalog::new();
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

    /// The recipe `name` names: a short name or `<cookbook>.<recipe>`. `None`
    /// when no recipe matches or when several do; [`Catalog::resolve_recipe`]
    /// says which.
    pub fn find(&self, name: &str) -> Option<&'static RecipeDef> {
        self.resolve_recipe(name).ok().map(|r| r.def)
    }

    /// Every registered recipe with the cookbook that registered it, in
    /// registration order.
    pub fn recipes_by_cookbook(
        &self,
    ) -> impl Iterator<Item = (&'static str, &'static RecipeDef)> + '_ {
        self.cookbooks
            .iter()
            .flat_map(|c| c.recipes().iter().map(move |r| (c.name(), *r)))
    }

    /// Every registered erased stage with the cookbook that registered it, in
    /// registration order.
    fn stages_by_cookbook(
        &self,
    ) -> impl Iterator<
        Item = (
            &'static str,
            &'static str,
            crate::framework::stage::ErasedStageCtor,
        ),
    > + '_ {
        self.cookbooks.iter().flat_map(|c| {
            let cookbook = c.name();
            c.stages_erased()
                .iter()
                .map(move |(name, ctor)| (cookbook, *name, *ctor))
        })
    }

    /// Resolve a recipe name: a short name, or `<cookbook>.<recipe>`. Every
    /// recipe whose short name or qualified ID equals `name` is a candidate;
    /// exactly one resolves, more than one is [`NameError::Ambiguous`]. A short
    /// name that itself contains a dot therefore keeps working while unique.
    pub fn resolve_recipe(&self, name: &str) -> Result<ResolvedRecipe, NameError> {
        let candidates: Vec<(&'static str, &'static RecipeDef)> = self
            .recipes_by_cookbook()
            .filter(|(cookbook, r)| names(name, cookbook, r.name))
            .collect();
        match candidates.as_slice() {
            [] => Err(NameError::Unknown {
                name: name.to_string(),
            }),
            [(cookbook, def)] => Ok(ResolvedRecipe { cookbook, def }),
            many => Err(NameError::ambiguous(
                name,
                many.iter().map(|(c, r)| qualified(c, r.name)),
            )),
        }
    }

    /// Resolve a stage name: a short name, or `<cookbook>.<stage>`, by the
    /// rule of [`Catalog::resolve_recipe`].
    ///
    /// A stage whose short name another registered cookbook also uses is
    /// built behind a wrapper that adds `cookbook = <name>` to its cache
    /// extras ([`ResolvedStage::instantiate`]), so `a.verify` and `b.verify`
    /// never share a cache entry. A unique short name gets no wrapper and its
    /// cache key is the one it always had. Rust recipes that build a typed
    /// stage directly do not resolve by name and so never get the wrapper:
    /// such a recipe must not rely on a short name another cookbook shares.
    ///
    /// The nodes of installed cookbooks resolve too, as
    /// [`ResolvedStage::Manifest`], but only where no compiled stage matches:
    /// installing a cookbook never makes a compiled stage's name ambiguous.
    pub fn resolve_stage(&self, name: &str) -> Result<ResolvedStage<'_>, NameError> {
        let candidates: Vec<_> = self
            .stages_by_cookbook()
            .filter(|(cookbook, short, _)| names(name, cookbook, short))
            .collect();
        match candidates.as_slice() {
            [] => self.resolve_manifest_node(name),
            [(cookbook, short, ctor)] => {
                let shared = self
                    .stages_by_cookbook()
                    .filter(|(_, other, _)| other == short)
                    .nth(1)
                    .is_some();
                Ok(ResolvedStage::Compiled {
                    cookbook,
                    name: short,
                    ctor: *ctor,
                    shared,
                })
            }
            many => Err(NameError::ambiguous(
                name,
                many.iter().map(|(c, s, _)| qualified(c, s)),
            )),
        }
    }

    /// A node of an installed cookbook that `name` names, by the rule of
    /// [`Catalog::resolve_recipe`] among installed cookbooks only.
    fn resolve_manifest_node(&self, name: &str) -> Result<ResolvedStage<'_>, NameError> {
        let candidates: Vec<_> = self
            .manifests
            .iter()
            .flat_map(|m| m.manifest.nodes.iter().map(move |node| (m, node)))
            .filter(|(m, node)| names(name, m.name(), &node.id))
            .collect();
        match candidates.as_slice() {
            [(cookbook, node)] => Ok(ResolvedStage::Manifest { cookbook, node }),
            [] => match name
                .rsplit_once('.')
                .and_then(|(cookbook, _)| self.broken_manifests.iter().find(|(b, _)| b == cookbook))
            {
                Some((cookbook, reason)) => Err(NameError::Broken {
                    name: name.to_string(),
                    cookbook: cookbook.clone(),
                    reason: reason.clone(),
                }),
                None => Err(NameError::Unknown {
                    name: name.to_string(),
                }),
            },
            many => Err(NameError::ambiguous(
                name,
                many.iter().map(|(m, node)| qualified(m.name(), &node.id)),
            )),
        }
    }

    /// The ID a palette or an export shows for stage `stage` of `cookbook`:
    /// the short name when no other cookbook registers that name, else
    /// `<cookbook>.<stage>`. Existing exports therefore do not change. A node
    /// of an installed cookbook is always `<cookbook>.<node>`.
    pub fn stage_id(&self, cookbook: &str, stage: &str) -> String {
        if self.manifest(cookbook).is_some() {
            return qualified(cookbook, stage);
        }
        let shared = self
            .stages_by_cookbook()
            .filter(|(_, other, _)| *other == stage)
            .nth(1)
            .is_some();
        if shared {
            qualified(cookbook, stage)
        } else {
            stage.to_string()
        }
    }

    /// The ID `blut recipe list` shows for recipe `recipe` of `cookbook`: the
    /// short name unless another cookbook registers that name too.
    pub fn recipe_id(&self, cookbook: &str, recipe: &str) -> String {
        let shared = self
            .recipes_by_cookbook()
            .filter(|(_, r)| r.name == recipe)
            .nth(1)
            .is_some();
        if shared {
            qualified(cookbook, recipe)
        } else {
            recipe.to_string()
        }
    }

    /// Check the registered cookbooks name things unambiguously: no two
    /// cookbooks share a name, no cookbook registers a stage or a recipe
    /// twice, and every cookbook name is non-empty and free of `.` (the
    /// separator of a qualified ID). [`crate::cli::run`] calls this once
    /// before dispatch and exits with the usage-error code when it fails.
    pub fn validate(&self) -> Result<(), CatalogError> {
        for (i, c) in self.cookbooks.iter().enumerate() {
            let name = c.name();
            if name.is_empty() || name.contains('.') {
                return Err(CatalogError::BadCookbookName {
                    name: name.to_string(),
                    registration: i + 1,
                });
            }
            if let Some(j) = self.cookbooks[..i].iter().position(|o| o.name() == name) {
                return Err(CatalogError::DuplicateCookbook {
                    name: name.to_string(),
                    first: j + 1,
                    second: i + 1,
                });
            }
            let stages = c.stages_erased();
            for (k, (stage, _)) in stages.iter().enumerate() {
                if let Some(j) = stages[..k].iter().position(|(o, _)| o == stage) {
                    return Err(CatalogError::DuplicateStage {
                        cookbook: name.to_string(),
                        stage: stage.to_string(),
                        first: j + 1,
                        second: k + 1,
                    });
                }
            }
            let recipes = c.recipes();
            for (k, recipe) in recipes.iter().enumerate() {
                if let Some(j) = recipes[..k].iter().position(|o| o.name == recipe.name) {
                    return Err(CatalogError::DuplicateRecipe {
                        cookbook: name.to_string(),
                        recipe: recipe.name.to_string(),
                        first: j + 1,
                        second: k + 1,
                    });
                }
            }
            for artifact in c.artifacts() {
                if let Some(owner) = self.cookbooks[..i]
                    .iter()
                    .find(|o| o.artifacts().iter().any(|a| a.kind == artifact.kind))
                {
                    return Err(CatalogError::DuplicateKind {
                        kind: artifact.kind.to_string(),
                        first: owner.name().to_string(),
                        second: name.to_string(),
                    });
                }
            }
        }
        // Installed cookbooks count after the compiled ones. Loading skips
        // one whose name is taken, so this holds for any registry the CLI
        // builds; it guards one built by hand.
        let compiled = self.cookbooks.len();
        for (k, m) in self.manifests.iter().enumerate() {
            let taken = self
                .cookbooks
                .iter()
                .position(|c| c.name() == m.name())
                .or_else(|| {
                    self.manifests[..k]
                        .iter()
                        .position(|o| o.name() == m.name())
                        .map(|j| compiled + j)
                });
            if let Some(first) = taken {
                return Err(CatalogError::DuplicateCookbook {
                    name: m.name().to_string(),
                    first: first + 1,
                    second: compiled + k + 1,
                });
            }
        }
        Ok(())
    }

    /// The kind table of every registered stage: one [`KindRow`] per stage
    /// (its input kind consumed; its output kind, and its element kind for a
    /// list, produced), every cookbook's [`Cookbook::graph_inputs`] and
    /// [`Cookbook::artifacts`]. [`KindTable::check`] reads it; a caller may add
    /// rows first (the nodes of manifest cookbooks). Each stage is constructed
    /// once to read its kinds, as [`Catalog::ingredient_palette`] does.
    pub fn kind_table(&self) -> KindTable {
        let mut table = KindTable::default();
        for c in &self.cookbooks {
            let cookbook = c.name();
            table.cookbooks.push(cookbook.to_string());
            for (stage, ctor) in c.stages_erased() {
                let s = ctor();
                let mut produces = vec![s.output_kind().to_string()];
                produces.extend(s.output_element_kind().map(str::to_string));
                table.rows.push(KindRow::new(
                    cookbook,
                    *stage,
                    vec![s.input_kind().to_string()],
                    produces,
                ));
            }
            for kind in c.graph_inputs() {
                table
                    .graph_inputs
                    .push((cookbook.to_string(), kind.to_string()));
            }
            for artifact in c.artifacts() {
                table
                    .owned
                    .push((cookbook.to_string(), artifact.kind.to_string()));
            }
        }
        // Installed cookbooks: a node consumes its input kinds and produces
        // its output kinds, and each input is also a graph input, because a
        // plan may bind it to a path.
        for m in &self.manifests {
            table.cookbooks.push(m.name().to_string());
            for node in &m.manifest.nodes {
                let consumes: Vec<String> = node.inputs.values().map(|i| i.kind.clone()).collect();
                for kind in &consumes {
                    table
                        .graph_inputs
                        .push((m.name().to_string(), kind.clone()));
                }
                table.rows.push(KindRow::new(
                    m.name(),
                    &node.id,
                    consumes,
                    node.outputs.values().map(|o| o.kind.clone()).collect(),
                ));
            }
        }
        table
    }

    /// Check that every kind a registered stage consumes has a source
    /// ([`KindTable::check`] over [`Catalog::kind_table`]). `blut catalog
    /// check` reports these; a normal run does not fail on them.
    pub fn check_kinds(&self) -> Vec<KindFinding> {
        self.kind_table().check()
    }

    /// Wrap a [`PlanError::KindBreak`] in a [`PlanError::KindBreakSuggestion`]
    /// when the kind the consumer expects has no source in this registry and
    /// a registered kind is within two edits of it. Any other error is
    /// returned unchanged.
    ///
    /// [`PlanError::KindBreak`]: crate::framework::error::PlanError::KindBreak
    /// [`PlanError::KindBreakSuggestion`]: crate::framework::error::PlanError::KindBreakSuggestion
    pub fn suggest_for_kind_break(
        &self,
        error: crate::framework::error::PlanError,
    ) -> crate::framework::error::PlanError {
        use crate::framework::error::PlanError;
        let suggestion = match &error {
            PlanError::KindBreak { in_kind, .. } => self.kind_table().suggest(in_kind),
            _ => None,
        };
        match suggestion {
            Some(suggestion) => PlanError::KindBreakSuggestion {
                kind_break: Box::new(error),
                suggestion,
            },
            None => error,
        }
    }

    pub fn by_category(
        &self,
        cat: RecipeCategory,
    ) -> impl Iterator<Item = &'static RecipeDef> + '_ {
        self.all().filter(move |r| r.category == cat)
    }

    /// Every registered `ErrorDomain` catalog, unioned across every
    /// registered cookbook (ADR 0072 A4) — mirrors [`Catalog::all`]'s
    /// composition over `Cookbook::recipes`. Empty until a cookbook calls
    /// [`crate::register_error_domain!`]; `blut catalog errors` handles that
    /// gracefully rather than assuming a catalog exists.
    pub fn all_error_domains(&self) -> impl Iterator<Item = &'static ErrorDomainDef> + '_ {
        self.cookbooks
            .iter()
            .flat_map(|c| c.error_domains().iter().copied())
    }

    /// The ingredient palette: every registered stage (across all cookbooks),
    /// with its cookbook and resolved input/output kinds, sorted by name and
    /// then cookbook — the building blocks the console DAG builder composes
    /// into a `PlanSpec`. Two cookbooks' stages of one name are both listed;
    /// [`Catalog::stage_id`] gives the ID that names each. Each stage is
    /// constructed once to read its kinds (ctors are trivial `Arc::new`);
    /// nothing runs.
    pub fn ingredient_palette(&self) -> Vec<Ingredient> {
        let mut out: Vec<Ingredient> = self
            .stages_by_cookbook()
            .map(|(cookbook, name, ctor)| {
                let s = ctor();
                Ingredient {
                    stage: name.to_string(),
                    cookbook: cookbook.to_string(),
                    input_kind: s.input_kind().to_string(),
                    output_kind: s.output_kind().to_string(),
                    element_kind: s.output_element_kind().map(str::to_string),
                }
            })
            .collect();
        // The nodes of installed cookbooks: they take any upstream set and
        // give a node's output directory; their ports are in the manifest.
        for m in &self.manifests {
            for node in &m.manifest.nodes {
                out.push(Ingredient {
                    stage: node.id.clone(),
                    cookbook: m.name().to_string(),
                    input_kind: crate::framework::upstream::ANY_UPSTREAM_KIND.to_string(),
                    output_kind: crate::commands::node::output::NODE_OUTPUT_KIND.to_string(),
                    element_kind: None,
                });
            }
        }
        out.sort_by(|a, b| {
            a.stage
                .cmp(&b.stage)
                .then_with(|| a.cookbook.cmp(&b.cookbook))
        });
        out
    }

    /// Detect the registered cookbooks that ship their own TUI (in registration
    /// order). BLUT's console lists these in its selector so an operator can open
    /// a cookbook's TUI or stay in the console. Empty when no cookbook provides
    /// one — the console is then the whole surface.
    pub fn cookbook_tuis(&self) -> Vec<Box<dyn CookbookTui>> {
        self.cookbooks.iter().filter_map(|c| c.tui()).collect()
    }

    /// Pre-baked args JSON for a recipe (a short name or
    /// `<cookbook>.<recipe>`), from the cookbook that registers it. `None` if
    /// that cookbook supplies no defaults — the caller falls back to the
    /// schema template — and `None` when the name is ambiguous. A name no
    /// cookbook registers as a recipe is offered to every cookbook in turn
    /// (first answer wins), as before.
    pub fn default_args(&self, recipe: &str) -> Option<String> {
        match self.resolve_recipe(recipe) {
            Ok(r) => self
                .cookbooks
                .iter()
                .filter(|c| c.name() == r.cookbook)
                .find_map(|c| c.default_args(r.def.name)),
            Err(NameError::Ambiguous { .. }) => None,
            Err(_) => self.cookbooks.iter().find_map(|c| c.default_args(recipe)),
        }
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

    /// The primary metric a cookbook declares for `recipe`
    /// ([`Cookbook::primary_metric`]; first match wins).
    pub fn primary_metric(&self, recipe: &str) -> Option<String> {
        self.cookbooks.iter().find_map(|c| c.primary_metric(recipe))
    }

    /// Whether a higher value of `metric` is better, when a cookbook's
    /// [`Cookbook::metric_defs`] says. `None` when no cookbook describes it.
    pub fn metric_maximizes(&self, metric: &str) -> Option<bool> {
        self.metric_def(metric)
            .map(|def| matches!(def.direction, blut_types::experiment::Direction::Maximize))
    }

    /// Resolve an erased stage CONSTRUCTOR by name (a short name or
    /// `<cookbook>.<stage>`) across all registered cookbooks. `None` if no
    /// cookbook exposes the stage in [`Cookbook::stages_erased`], and `None`
    /// when the name is ambiguous: it never picks one.
    ///
    /// The ctor builds the bare stage. To run a stage whose short name another
    /// cookbook shares, build it with [`ResolvedStage::instantiate`] instead,
    /// which keeps the two stages' cache entries apart.
    pub fn find_erased_stage(
        &self,
        name: &str,
    ) -> Option<crate::framework::stage::ErasedStageCtor> {
        match self.resolve_stage(name).ok()? {
            ResolvedStage::Compiled { ctor, .. } => Some(ctor),
            _ => None,
        }
    }

    /// Resolve `name` with [`Catalog::resolve_stage`] and build a fresh
    /// instance of it ([`ResolvedStage::instantiate`]).
    pub fn instantiate_stage(
        &self,
        name: &str,
    ) -> Result<std::sync::Arc<dyn crate::framework::stage::StageDyn>, NameError> {
        self.resolve_stage(name)?.instantiate()
    }

    /// [`Catalog::instantiate_stage`] for a stage that is about to be sent to
    /// another machine. Remote dispatch names the stage by its short name
    /// (the wire carries no cookbook), so a stage whose short name another
    /// registered cookbook shares is refused here, naming the candidates,
    /// rather than sent for the receiver to guess.
    pub fn instantiate_remote_stage(
        &self,
        name: &str,
    ) -> Result<std::sync::Arc<dyn crate::framework::stage::StageDyn>, NameError> {
        let resolved = self.resolve_stage(name)?;
        match resolved {
            ResolvedStage::Compiled {
                name: short,
                shared: true,
                ..
            } => Err(self
                .resolve_stage(short)
                .err()
                .unwrap_or_else(|| NameError::Unknown {
                    name: short.to_string(),
                })),
            _ => resolved.instantiate(),
        }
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

/// `name` names an entry `short` of `cookbook`: it is the short name or the
/// qualified ID.
fn names(name: &str, cookbook: &str, short: &str) -> bool {
    name == short
        || name
            .strip_prefix(cookbook)
            .and_then(|rest| rest.strip_prefix('.'))
            == Some(short)
}

/// The qualified ID `<cookbook>.<short>`.
fn qualified(cookbook: &str, short: &str) -> String {
    format!("{cookbook}.{short}")
}

/// A recipe name resolved to one registered recipe ([`Catalog::resolve_recipe`]).
#[derive(Clone, Copy)]
#[non_exhaustive]
pub struct ResolvedRecipe {
    /// The cookbook that registers it.
    pub cookbook: &'static str,
    /// The recipe.
    pub def: &'static RecipeDef,
}

impl std::fmt::Debug for ResolvedRecipe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolvedRecipe")
            .field("cookbook", &self.cookbook)
            .field("recipe", &self.def.name)
            .finish()
    }
}

impl ResolvedRecipe {
    /// `<cookbook>.<recipe>`.
    pub fn qualified_id(&self) -> String {
        qualified(self.cookbook, self.def.name)
    }
}

/// A stage name resolved to one registered stage ([`Catalog::resolve_stage`]).
/// Match it with a wildcard arm: other kinds of stage may be added, and a call
/// site that cannot use one reports that the stage cannot be used there.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum ResolvedStage<'a> {
    /// A stage compiled into this binary ([`Cookbook::stages_erased`]).
    #[non_exhaustive]
    Compiled {
        /// The cookbook that registers it.
        cookbook: &'static str,
        /// Its short name (what [`StageDyn::name`](crate::framework::stage::StageDyn::name) returns).
        name: &'static str,
        /// Its constructor; builds the bare stage.
        ctor: crate::framework::stage::ErasedStageCtor,
        /// Another registered cookbook has a stage of the same short name.
        shared: bool,
    },
    /// A node of an installed cookbook. A plan that names one is lowered to
    /// the engine's stage `node` or `node_gpu` before it compiles
    /// ([`crate::cookbooks::lower`]); it is never instantiated by name.
    #[non_exhaustive]
    Manifest {
        /// The installed cookbook.
        cookbook: &'a crate::cookbooks::install::ManifestCookbook,
        /// Its node.
        node: &'a blut_types::cookbook::NodeDecl,
    },
}

impl<'a> ResolvedStage<'a> {
    /// The cookbook that registers the stage.
    pub fn cookbook(&self) -> &'a str {
        match self {
            ResolvedStage::Compiled { cookbook, .. } => cookbook,
            ResolvedStage::Manifest { cookbook, .. } => cookbook.name(),
        }
    }

    /// The stage's short name.
    pub fn name(&self) -> &'a str {
        match self {
            ResolvedStage::Compiled { name, .. } => name,
            ResolvedStage::Manifest { node, .. } => &node.id,
        }
    }

    /// `<cookbook>.<stage>`.
    pub fn qualified_id(&self) -> String {
        qualified(self.cookbook(), self.name())
    }

    /// Build a fresh instance. A stage whose short name another cookbook
    /// shares comes behind a wrapper that adds `cookbook = <name>` to its
    /// cache extras, so same-named stages of two cookbooks never read each
    /// other's cache entries; any other stage is returned bare, with the
    /// cache key it always had.
    pub fn instantiate(
        &self,
    ) -> Result<std::sync::Arc<dyn crate::framework::stage::StageDyn>, NameError> {
        match *self {
            ResolvedStage::Compiled {
                cookbook,
                ctor,
                shared,
                ..
            } => {
                let stage = ctor();
                Ok(if shared {
                    std::sync::Arc::new(CookbookScoped {
                        inner: stage,
                        cookbook,
                    })
                } else {
                    stage
                })
            }
            ResolvedStage::Manifest { .. } => Err(NameError::CookbookNode {
                name: self.qualified_id(),
            }),
        }
    }
}

/// Why a stage or recipe name did not resolve to exactly one entry.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum NameError {
    /// No registered entry has this short name or qualified ID.
    #[error("'{name}' is not registered")]
    Unknown { name: String },
    /// Several entries match; `candidates` are their qualified IDs, sorted.
    #[error(
        "'{name}' is ambiguous: it could be any of {}; name one of them",
        candidates.join(", ")
    )]
    Ambiguous {
        name: String,
        candidates: Vec<String>,
    },
    /// `name` names an installed cookbook that could not be loaded.
    #[error(
        "'{name}' names installed cookbook {cookbook}, which could not be loaded: {reason}. Run \
         `blut cookbook update {cookbook}` or `blut cookbook remove {cookbook}`"
    )]
    Broken {
        name: String,
        cookbook: String,
        reason: String,
    },
    /// `name` is a node of an installed cookbook, which runs only as part of
    /// a plan: it has no stage to build by name.
    #[error("'{name}' is a cookbook node; it runs in a plan, so launch this with `blut plan run`")]
    CookbookNode { name: String },
}

impl NameError {
    /// The message a call site prints: `unknown()` for an unknown name (each
    /// call site keeps its own wording), else this error prefixed by `what`
    /// (`stage` or `recipe`), which names the candidates.
    pub(crate) fn describe(&self, what: &str, unknown: impl FnOnce() -> String) -> String {
        match self {
            NameError::Unknown { .. } => unknown(),
            other => format!("{what} {other}"),
        }
    }

    fn ambiguous(name: &str, candidates: impl Iterator<Item = String>) -> Self {
        let mut candidates: Vec<String> = candidates.collect();
        candidates.sort();
        NameError::Ambiguous {
            name: name.to_string(),
            candidates,
        }
    }
}

/// Deprecated name of [`Catalog`], removed in 0.5.
#[deprecated(
    since = "0.4.0-alpha.1",
    note = "renamed to `Catalog`; `Registry` is removed in 0.5"
)]
pub type Registry = Catalog;

/// Deprecated name of [`CatalogError`], removed in 0.5.
#[deprecated(
    since = "0.4.0-alpha.1",
    note = "renamed to `CatalogError`; `RegistryError` is removed in 0.5"
)]
pub type RegistryError = CatalogError;

/// A catalog whose cookbooks do not name things unambiguously
/// ([`Catalog::validate`]). Registrations and entries count from 1.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CatalogError {
    /// Two registered cookbooks have the same name.
    #[error(
        "cookbook '{name}' is registered twice (registrations {first} and {second}); \
         every cookbook needs its own name"
    )]
    DuplicateCookbook {
        name: String,
        first: usize,
        second: usize,
    },
    /// One cookbook lists a stage name twice in `stages_erased`.
    #[error(
        "cookbook '{cookbook}' registers stage '{stage}' twice (stage entries {first} and {second})"
    )]
    DuplicateStage {
        cookbook: String,
        stage: String,
        first: usize,
        second: usize,
    },
    /// One cookbook lists a recipe name twice in `recipes`.
    #[error(
        "cookbook '{cookbook}' registers recipe '{recipe}' twice (recipe entries {first} and {second})"
    )]
    DuplicateRecipe {
        cookbook: String,
        recipe: String,
        first: usize,
        second: usize,
    },
    /// A cookbook name is empty or contains `.`, the separator of a qualified ID.
    #[error(
        "cookbook name '{name}' (registration {registration}) is empty or contains '.'; \
         '.' separates a cookbook from a stage or recipe name"
    )]
    BadCookbookName { name: String, registration: usize },
    /// Two cookbooks declare the same artifact kind in
    /// [`Cookbook::artifacts`]; a kind has one owner.
    #[error(
        "artifact kind '{kind}' is declared by cookbook '{first}' and by cookbook '{second}'; \
         a kind has one owning cookbook, and the other names it as a consumer"
    )]
    DuplicateKind {
        kind: String,
        first: String,
        second: String,
    },
}

/// One node of the kind check: the kinds a stage (or a manifest node)
/// consumes and produces. `cookbook` and `stage` name it in a finding.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[non_exhaustive]
pub struct KindRow {
    pub cookbook: String,
    pub stage: String,
    pub consumes: Vec<String>,
    pub produces: Vec<String>,
}

impl KindRow {
    pub fn new(
        cookbook: impl Into<String>,
        stage: impl Into<String>,
        consumes: Vec<String>,
        produces: Vec<String>,
    ) -> Self {
        Self {
            cookbook: cookbook.into(),
            stage: stage.into(),
            consumes,
            produces,
        }
    }
}

/// Everything the kind check reads ([`Catalog::kind_table`]). Pairs are
/// `(cookbook, kind)`. A caller may add rows and graph inputs before
/// [`KindTable::check`]; a manifest node's input is always also a graph
/// input, because a person can give it a path.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct KindTable {
    /// Registered cookbook names, for the naming note.
    pub cookbooks: Vec<String>,
    pub rows: Vec<KindRow>,
    /// [`Cookbook::graph_inputs`].
    pub graph_inputs: Vec<(String, String)>,
    /// [`Cookbook::artifacts`]: the kinds each cookbook owns.
    pub owned: Vec<(String, String)>,
}

impl KindTable {
    /// The kinds a consumer may name and be satisfied: every produced kind
    /// and every graph input.
    fn sourced(&self) -> std::collections::BTreeSet<&str> {
        self.rows
            .iter()
            .flat_map(|r| r.produces.iter())
            .chain(self.graph_inputs.iter().map(|(_, k)| k))
            .map(String::as_str)
            .collect()
    }

    /// The closest registered kind (produced, a graph input, or owned) to
    /// `kind`, at most two edits away, when `kind` itself has no source.
    /// Structural kinds (`()`, `any_upstream`, `tuple<k>`) are never offered.
    pub fn suggest(&self, kind: &str) -> Option<String> {
        let sourced = self.sourced();
        if sourced.contains(kind) || crate::framework::plan::kind_needs_no_producer(kind) {
            return None;
        }
        let known = sourced
            .into_iter()
            .chain(self.owned.iter().map(|(_, k)| k.as_str()))
            .filter(|k| !crate::framework::plan::kind_needs_no_producer(k));
        crate::recipes::recipe::closest_name(kind, known).map(str::to_string)
    }

    /// Every consumed kind without a source, then the naming notes. A
    /// consumed kind is satisfied when some row produces it (as its output,
    /// or its element kind for a list), a cookbook lists it in
    /// `graph_inputs`, or it needs no producer: the unit graph input `()`, an
    /// `any_upstream` stage, or a fan-in `tuple<k>` (the graph compilers'
    /// own rules). A note marks an owned kind whose `<prefix>.` names another
    /// registered cookbook. Findings come in row order, notes in declaration
    /// order.
    pub fn check(&self) -> Vec<KindFinding> {
        let sourced = self.sourced();
        let mut out = Vec::new();
        for row in &self.rows {
            for kind in &row.consumes {
                if sourced.contains(kind.as_str())
                    || crate::framework::plan::kind_needs_no_producer(kind)
                {
                    continue;
                }
                let finding = KindFinding::Unsourced {
                    cookbook: row.cookbook.clone(),
                    stage: row.stage.clone(),
                    kind: kind.clone(),
                    suggestion: self.suggest(kind),
                };
                if !out.contains(&finding) {
                    out.push(finding);
                }
            }
        }
        for (cookbook, kind) in &self.owned {
            let Some((prefix, _)) = kind.split_once('.') else {
                continue;
            };
            if prefix != cookbook && self.cookbooks.iter().any(|c| c == prefix) {
                let note = KindFinding::ForeignPrefix {
                    cookbook: cookbook.clone(),
                    kind: kind.clone(),
                    prefix_cookbook: prefix.to_string(),
                };
                if !out.contains(&note) {
                    out.push(note);
                }
            }
        }
        out
    }
}

/// A result of [`Catalog::check_kinds`]. [`KindFinding::is_note`] tells a
/// note (reported, never a failure) from a finding.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, thiserror::Error)]
#[serde(tag = "finding", rename_all = "snake_case")]
#[non_exhaustive]
pub enum KindFinding {
    /// A stage consumes a kind that no registered stage produces and no
    /// cookbook lists in `graph_inputs`. `suggestion` is a registered kind
    /// within two edits, when there is one.
    #[error(
        "cookbook '{cookbook}' stage '{stage}' consumes kind '{kind}', which no registered \
         stage produces and no cookbook lists in graph_inputs(){}",
        suggestion.as_deref().map(|s| format!("; did you mean '{s}'?")).unwrap_or_default()
    )]
    Unsourced {
        cookbook: String,
        stage: String,
        kind: String,
        suggestion: Option<String>,
    },
    /// Note: a cookbook declares a kind whose `<prefix>.` is another
    /// registered cookbook's name. A new kind is named `<cookbook>.<kind>`.
    #[error(
        "note: cookbook '{cookbook}' declares kind '{kind}', whose prefix names cookbook \
         '{prefix_cookbook}'; a new kind is named '<cookbook>.<kind>'"
    )]
    ForeignPrefix {
        cookbook: String,
        kind: String,
        prefix_cookbook: String,
    },
}

impl KindFinding {
    /// Whether this is a note: reported, but `blut catalog check` does not
    /// fail on it.
    pub fn is_note(&self) -> bool {
        matches!(self, KindFinding::ForeignPrefix { .. })
    }
}

/// A stage whose short name two cookbooks share, built by
/// [`ResolvedStage::instantiate`]. Delegates everything to the cookbook's
/// stage and adds `cookbook = <name>` to its cache extras, so the cache key of
/// `a.verify` differs from that of `b.verify` with equal args and input.
struct CookbookScoped {
    inner: std::sync::Arc<dyn crate::framework::stage::StageDyn>,
    cookbook: &'static str,
}

/// The cache-extras entry naming the cookbook of a shared stage name.
const COOKBOOK_EXTRA: &str = "cookbook";

#[async_trait::async_trait]
impl crate::framework::stage::StageDyn for CookbookScoped {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn schema(&self) -> u32 {
        self.inner.schema()
    }
    fn deterministic(&self) -> bool {
        self.inner.deterministic()
    }
    fn execution_boundary(&self) -> StageExecutionBoundary {
        self.inner.execution_boundary()
    }
    fn speculation_safe(&self) -> bool {
        self.inner.speculation_safe()
    }
    fn pipeline_output_safe(&self) -> bool {
        self.inner.pipeline_output_safe()
    }
    fn pipeline_input_safe(&self) -> bool {
        self.inner.pipeline_input_safe()
    }
    fn pipeline_manifest_erased(
        &self,
        input: &ErasedArtifact,
        args: &serde_json::Value,
    ) -> Result<Option<PipelineManifest>, StageError> {
        self.inner.pipeline_manifest_erased(input, args)
    }
    fn resources(&self) -> &'static [Resource] {
        self.inner.resources()
    }
    fn memory_gib(&self) -> u32 {
        self.inner.memory_gib()
    }
    fn memory_gib_for(&self, args: &serde_json::Value) -> u32 {
        self.inner.memory_gib_for(args)
    }
    fn training_io_sync_base_bytes(&self, args: &serde_json::Value, hints: TrainingIoHints) -> u64 {
        self.inner.training_io_sync_base_bytes(args, hints)
    }
    fn training_io_candidates(
        &self,
        args: &serde_json::Value,
        hints: TrainingIoHints,
    ) -> Vec<crate::framework::async_io::TrainingIoCandidate> {
        self.inner.training_io_candidates(args, hints)
    }
    fn cpu_cores(&self) -> u32 {
        self.inner.cpu_cores()
    }
    fn is_advisory(&self) -> bool {
        self.inner.is_advisory()
    }
    fn gpu_permits(&self, args: &serde_json::Value) -> u32 {
        self.inner.gpu_permits(args)
    }
    fn gpu_request(&self, args: &serde_json::Value) -> crate::broker::gpu::GpuRequest {
        self.inner.gpu_request(args)
    }
    fn resource_envelope(
        &self,
        args: &serde_json::Value,
    ) -> blut_types::envelope::ResourceEnvelope {
        self.inner.resource_envelope(args)
    }
    fn input_kind(&self) -> &'static str {
        self.inner.input_kind()
    }
    fn output_kind(&self) -> &'static str {
        self.inner.output_kind()
    }
    fn input_schema(&self) -> u32 {
        self.inner.input_schema()
    }
    fn output_schema(&self) -> u32 {
        self.inner.output_schema()
    }
    fn output_element_kind(&self) -> Option<&'static str> {
        self.inner.output_element_kind()
    }
    fn input_inline(&self) -> bool {
        self.inner.input_inline()
    }
    fn output_inline(&self) -> bool {
        self.inner.output_inline()
    }
    fn input_allows_external_paths(&self) -> bool {
        self.inner.input_allows_external_paths()
    }
    fn output_allows_external_paths(&self) -> bool {
        self.inner.output_allows_external_paths()
    }
    fn input_hashes_contents(&self) -> bool {
        self.inner.input_hashes_contents()
    }
    fn output_hashes_contents(&self) -> bool {
        self.inner.output_hashes_contents()
    }
    fn input_portable_identity(&self, art: &ErasedArtifact) -> Option<Vec<u8>> {
        self.inner.input_portable_identity(art)
    }
    fn output_portable_identity(&self, art: &ErasedArtifact) -> Option<Vec<u8>> {
        self.inner.output_portable_identity(art)
    }
    fn args_schema(&self) -> serde_json::Value {
        self.inner.args_schema()
    }
    fn check_args(&self, args: &serde_json::Value) -> Result<(), StageError> {
        self.inner.check_args(args)
    }
    fn retry(&self) -> crate::framework::retry::RetryPolicy {
        self.inner.retry()
    }
    fn timeout(&self) -> crate::framework::retry::StageTimeout {
        self.inner.timeout()
    }
    fn output_content_hash(&self, art: &ErasedArtifact) -> Option<ContentHash> {
        self.inner.output_content_hash(art)
    }
    fn input_content_hash(&self, art: &ErasedArtifact) -> Option<ContentHash> {
        self.inner.input_content_hash(art)
    }
    fn rebase_output_paths(&self, art: ErasedArtifact, from: &Path, to: &Path) -> ErasedArtifact {
        self.inner.rebase_output_paths(art, from, to)
    }
    async fn run_erased(
        &self,
        ctx: &StageContext,
        input: ErasedArtifact,
        args: serde_json::Value,
    ) -> Result<ErasedArtifact, StageError> {
        self.inner.run_erased(ctx, input, args).await
    }
    fn supports_in_process_handoff(&self) -> bool {
        self.inner.supports_in_process_handoff()
    }
    async fn run_in_process(
        &self,
        ctx: &StageContext,
        erased_input: ErasedArtifact,
        in_process_input: Option<InProcessArtifact>,
        args: serde_json::Value,
    ) -> Result<(ErasedArtifact, InProcessArtifact), StageError> {
        self.inner
            .run_in_process(ctx, erased_input, in_process_input, args)
            .await
    }
    fn promote_in_process_output(
        &self,
        in_process: InProcessArtifact,
        from: &Path,
        to: &Path,
    ) -> Option<(ErasedArtifact, InProcessArtifact, ContentHash)> {
        self.inner.promote_in_process_output(in_process, from, to)
    }
    async fn preflight_erased(&self, args: &serde_json::Value) -> Result<(), StageError> {
        self.inner.preflight_erased(args).await
    }
    fn resume_handle_erased(
        &self,
        ctx: &StageContext,
        args: &serde_json::Value,
    ) -> Option<crate::framework::resume::ResumeToken> {
        self.inner.resume_handle_erased(ctx, args)
    }
    fn checkpoint_slot_erased(&self, args: &serde_json::Value) -> bool {
        self.inner.checkpoint_slot_erased(args)
    }
    fn preemptible_erased(&self, args: &serde_json::Value) -> bool {
        self.inner.preemptible_erased(args)
    }
    fn drains_erased(&self, args: &serde_json::Value) -> bool {
        self.inner.drains_erased(args)
    }
    fn semantics_erased(&self, args: &serde_json::Value) -> blut_types::semantics::StageSemantics {
        self.inner.semantics_erased(args)
    }
    fn node_label_erased(&self, args: &serde_json::Value) -> Option<String> {
        self.inner.node_label_erased(args)
    }
    fn resolves_cache_extras(&self) -> bool {
        true
    }
    fn cache_extras_erased(
        &self,
        args: &serde_json::Value,
    ) -> crate::framework::invocation_identity::NodeCacheExtras {
        let extras = if self.inner.resolves_cache_extras() {
            self.inner.cache_extras_erased(args)
        } else {
            Default::default()
        };
        extras.with_toolchain(COOKBOOK_EXTRA, self.cookbook)
    }
    fn cacheable_erased(&self, args: &serde_json::Value) -> bool {
        self.inner.cacheable_erased(args)
    }
    fn restore_on_hit_erased(
        &self,
        args: &serde_json::Value,
        artifact: &ErasedArtifact,
        stage_dir: &Path,
    ) -> Result<(), StageError> {
        self.inner.restore_on_hit_erased(args, artifact, stage_dir)
    }
    /// Always [`StagePlacement::LocalOnly`]: remote dispatch names a stage by
    /// its short name, which here another cookbook shares, so a receiver
    /// could run the wrong cookbook's stage. Such a stage runs on this host.
    fn placement_erased(&self, _args: &serde_json::Value) -> StagePlacement {
        StagePlacement::LocalOnly
    }
    fn divergence_check(&self, step: &serde_json::Value) -> bool {
        self.inner.divergence_check(step)
    }
    fn code_fingerprint(&self) -> Option<Vec<u8>> {
        self.inner.code_fingerprint()
    }
    fn input_backing_under(&self, art: &ErasedArtifact, root: &Path) -> Option<Vec<PathBuf>> {
        self.inner.input_backing_under(art, root)
    }
    fn output_backing_under(&self, art: &ErasedArtifact, root: &Path) -> Option<Vec<PathBuf>> {
        self.inner.output_backing_under(art, root)
    }
    fn input_contains_absolute_paths(&self, art: &ErasedArtifact) -> Option<bool> {
        self.inner.input_contains_absolute_paths(art)
    }
    fn output_contains_absolute_paths(&self, art: &ErasedArtifact) -> Option<bool> {
        self.inner.output_contains_absolute_paths(art)
    }
    fn input_primary_path(&self, art: &ErasedArtifact) -> Option<PathBuf> {
        self.inner.input_primary_path(art)
    }
    fn output_primary_path(&self, art: &ErasedArtifact) -> Option<PathBuf> {
        self.inner.output_primary_path(art)
    }
    fn rebase_input_paths(
        &self,
        art: ErasedArtifact,
        from: &Path,
        to: &Path,
    ) -> Option<ErasedArtifact> {
        self.inner.rebase_input_paths(art, from, to)
    }
    fn rebase_output_paths_checked(
        &self,
        art: ErasedArtifact,
        from: &Path,
        to: &Path,
    ) -> Option<ErasedArtifact> {
        self.inner.rebase_output_paths_checked(art, from, to)
    }
    fn recompute_input_hash(&self, art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        self.inner.recompute_input_hash(art)
    }
    fn recompute_output_hash(&self, art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        self.inner.recompute_output_hash(art)
    }
}

impl Default for Catalog {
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

    fn registry() -> Catalog {
        let mut r = Catalog::new();
        r.register(Box::new(FixtureCookbook));
        r
    }

    #[test]
    fn empty_registry_has_no_recipes() {
        let r = Catalog::new();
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
        let r = Catalog::new();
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
        let mut r = Catalog::new();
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
