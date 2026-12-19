// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut::prelude` re-exports the preview surface API.md lists, and each name
//! is the same item as at its own path.

use blut::prelude::*;

/// Fails to compile unless `A` and `B` are the same type.
fn same<A: 'static, B: 'static>() -> bool {
    std::any::TypeId::of::<A>() == std::any::TypeId::of::<B>()
}

#[test]
fn prelude_types_are_the_items_at_their_own_paths() {
    assert!(same::<TrainError, blut::error::TrainError>());
    assert!(same::<Catalog, blut::framework::Catalog>());
    assert!(same::<CompiledPlan, blut::framework::CompiledPlan>());
    assert!(same::<ContentHash, blut::framework::artifact::ContentHash>());
    assert!(same::<
        ArtifactMetadata,
        blut::framework::artifact::ArtifactMetadata,
    >());
    assert!(same::<ExecCtx, blut::framework::executor::ExecCtx>());
    assert!(same::<NodeId, blut::framework::plan::NodeId>());
    assert!(same::<
        ParallelExecutor,
        blut::framework::executor::ParallelExecutor,
    >());
    assert!(same::<
        SequentialExecutor,
        blut::framework::executor::SequentialExecutor,
    >());
    assert!(same::<PlanResult, blut::framework::executor::PlanResult>());
    assert!(same::<Resource, blut::framework::resource::Resource>());
    assert!(same::<StageContext, blut::framework::stage::StageContext>());
    assert!(same::<
        StageExecutionBoundary,
        blut::framework::stage::StageExecutionBoundary,
    >());
    assert!(same::<Course, blut::recipes::Course>());
    assert!(same::<RecipeDef, blut::recipes::RecipeDef>());
    assert!(same::<PartitionSpec, blut::config::partition::PartitionSpec>());
    assert!(same::<PartitionKey, blut::config::partition::PartitionKey>());
    assert!(same::<
        PartitionValue,
        blut::config::partition::PartitionValue,
    >());
    assert!(same::<PlanError, blut::framework::error::PlanError>());
    assert!(same::<RecipeError, blut::framework::error::RecipeError>());
    assert!(same::<StageError, blut::framework::error::StageError>());
}

// The traits and the CLI entry are named through the glob import, so this
// file fails to compile if the prelude drops one.
#[allow(dead_code)]
fn bounds<S, R, C, A, B, X, L, P>()
where
    S: Stage,
    R: Recipe,
    C: Cookbook,
    A: Artifact,
    B: TrainingBackend,
    X: Compatible<B>,
    L: Launcher,
    P: ControlPolicy,
{
}

#[test]
fn the_cli_entry_and_the_macro_are_in_the_prelude() {
    let _entry = cli::run;
    // `register_recipe!` expands to a `pub static`, so name it by path.
    #[allow(unused_imports)]
    use blut::prelude::register_recipe;
}
