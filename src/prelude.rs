// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The preview surface in one import.
//!
//! ```
//! use blut::prelude::*;
//! ```
//!
//! brings into scope what a cookbook needs to define stages and recipes and to
//! run the CLI: the items API.md lists under "Preview surface (targeted for the
//! 1.0 contract)". That list, not this module, is the contract; the module only
//! saves the imports. Nothing here is new and nothing is hidden: every item is
//! still at its own path, and anything not re-exported here is reached through
//! its module as before.
//!
//! The CLI entry is reached as `cli::run(catalog)`, so a glob import does not
//! put a bare `run` into scope.

// Traits.
pub use crate::backends::TrainingBackend;
pub use crate::config::launcher::Launcher;
pub use crate::framework::control::ControlPolicy;
pub use crate::framework::{Artifact, Compatible, Cookbook, Stage};
pub use crate::recipes::recipe::Recipe;

// Types.
pub use crate::config::partition::{PartitionKey, PartitionSpec, PartitionValue};
pub use crate::error::TrainError;
pub use crate::framework::{
    ArtifactMetadata, Catalog, CompiledPlan, ContentHash, ExecCtx, NodeId, ParallelExecutor, Plan,
    PlanResult, Resource, SequentialExecutor, StageContext, StageExecutionBoundary,
};
pub use crate::recipes::recipe::{Course, RecipeDef};

// Error enums.
pub use crate::framework::{PlanError, RecipeError, StageError};

// Macro.
pub use crate::register_recipe;

// The CLI entry, as `cli::run`.
pub use crate::cli;
