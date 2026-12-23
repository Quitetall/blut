// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! BLUT framework core — typed Stages, Plans, Recipes.
//!
//! BLUT (Basically Less Unsound Training) is built around three layers:
//!
//!   - **Artifacts** — typed in-memory handles to on-disk bytes,
//!     content-addressed by a deterministic hash. The boundary
//!     between stages.
//!   - **Stages** — typed atoms with `Input → Output → Error`, each
//!     declaring the resources it holds while running. The unit of
//!     work the executor schedules.
//!   - **Plans** — typed DAGs of stages built via a `Plan<Out>`
//!     PhantomData witness so wrong wiring fails at `cargo build`.
//!     Recipes compile typed args into Plans.
//!
//! Commit 1 (this one): just `Artifact` + `ContentHash` + sidecar
//! metadata. Stages, Plans, executor, recipes land in subsequent
//! commits per the approved plan in
//! `~/.claude/plans/unified-launching-quill.md`.
//!
//! Why this is here: the existing crate ships a working SFT runner
//! against the legacy `TrainSpec` linear flow. The framework module
//! is pure-additive — nothing in the legacy flow uses it yet — so
//! commits 1-3 carry no behavioural-change risk. Commit 4 ports the
//! pipeline to the framework with `LAMU_TRAIN_USE_LEGACY=1` as the
//! kill-switch; commit 8 deletes the legacy path.

pub mod artifact;
pub mod artifact_store;
pub mod async_io;
pub mod cache;
pub mod code_identity;
pub mod compat;
pub mod control;
pub mod cookbook;
pub mod dag_opt;
pub mod error;
pub mod error_domain;
pub mod execution;
pub mod executor;
pub mod gpu_sampler;
pub mod graph;
pub mod invocation_identity;
pub mod lineage;
pub mod object_store;
pub mod plan;
pub mod plan_spec;
pub(crate) mod remote_exec;
pub mod resource;
pub mod resume;
pub mod retry;
pub mod stage;
pub mod stage_checkpoint;
pub mod stage_release;
pub mod status;
pub mod store_backend;
pub mod track;
pub mod upstream;

pub use artifact::{
    Artifact, ArtifactContentId, ArtifactMetadata, BranchDecision, ContentHash, FileDigest,
    InvocationKey, ListOf,
};
pub use artifact_store::{
    ARTIFACT_FORMAT_VERSION, ArtifactManifest, ArtifactRole, ArtifactStoreError, StoredArtifact,
    capture, restore,
};
pub use async_io::{
    IoMode, TrainingIoAdmissionError, TrainingIoCandidate, TrainingIoDowngradeReason,
    TrainingIoHints, TrainingIoProfile, profile_is_declared, select_training_io_profile,
};
pub use cache::{CacheHandle, CacheHit, PruneReport, lru_prune, lru_prune_protected};
pub use compat::Compatible;
#[allow(deprecated)]
pub use cookbook::Registry;
pub use cookbook::{
    ArtifactDescriptor, Catalog, Cookbook, CookbookTui, Ingredient, StageDescriptor,
};
pub use dag_opt::{DagOptimizer, ScheduleHint};
pub use error::{PlanError, RecipeError, StageError};
pub use error_domain::{
    ErrorDomain, ErrorDomainDef, FailureSummary, FaultOrigin, Severity, StageFailure,
    extract_failure_summary,
};
pub use execution::{
    Assignment, DEFAULT_REMOTE_TIMEOUT, DataClassification, EXECUTION_PROTOCOL_VERSION,
    ExecutionAdapter, ExecutionArtifact, ExecutionDeadline, ExecutionFailure, ExecutionFailureKind,
    ExecutionHandle, ExecutionLifecycle, ExecutionMode, ExecutionPhase, ExecutionPlacement,
    ExecutionRequest, ExecutionResources, ExecutionResult, ExecutionSnapshot, ExecutionTerminal,
    LifecycleError, LocalExecutionAdapter, drive_execution, drive_execution_placed,
};
pub use executor::{
    ExecCtx, FailurePolicy, ParallelExecutor, PlanResult, SequentialExecutor, execute_plan,
};
pub use graph::{GraphSnapshot, NodeStatus, PlanGraph, graph_snapshot};
pub use invocation_identity::NodeCacheExtras;
pub use object_store::{
    BlockingObjectStore, MAX_OBJECT_SIZE, ObjectKey, ObjectNamespace, ObjectStore,
    ObjectStoreAdapter, PutOutcome, StoreError,
};
pub use plan::{CompiledPlan, NodeId, Plan};
pub use plan_spec::{ConditionGateSpec, PLAN_SPEC_VERSION, PlanSpec, PlanSpecError, SpecNode};
pub use resource::Resource;
pub use retry::{Backoff, RetryEvent, RetryHook, RetryOn, RetryPolicy, StageTimeout};
pub use stage::{
    ErasedArtifact, ErasedDecodeError, LaunchCustody, PipelineManifest, Stage, StageContext,
    StageDyn, StageExecutionBoundary, StagePlacement,
};
pub use stage_release::{ReleaseSlot, StageHandoff, StageRelease};
pub use status::{HostedEvent, StageEvent, StatusHub, make_broadcast, spawn_status_writer};
