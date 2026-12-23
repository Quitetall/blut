// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Plan executor.
//!
//! Two executors share one private per-stage core, `run_node`:
//!
//!   1. Build the input artifact (initial map for graph-input
//!      nodes; the predecessor's output for a linear edge; a
//!      `tuple<N>` for a merge node).
//!   2. Compute the cache key from `(stage_name, schema,
//!      input_hash, args)`.
//!   3. Cache hit → emit `StageSkipped`, advance with the cached
//!      output.
//!   4. Cache miss → emit `StageBegin`, acquire resource permits,
//!      run the stage in a private `.tmp-<key>` dir, atomically
//!      promote it, write sidecar metadata, insert the cache entry,
//!      emit `StageEnd`.
//!
//! [`SequentialExecutor`] walks the topo order one node at a time
//! (the debugging-friendly default). [`ParallelExecutor`] drives the
//! DAG with real concurrency: a single coordinator owns all scheduler
//! state and spawns ready nodes onto a `JoinSet`, bounded by
//! `max_in_flight` and gated by the per-`Resource` semaphores. Both
//! drive the SAME `run_node`, so the FW-2 atomicity + cache-key
//! invariants hold identically and the two executors are observably
//! equivalent on a given plan.
//!
//! Cancellation: the executor honours a `CancellationToken` threaded
//! through every `StageContext`. Cancelling between stages aborts
//! cleanly with `PlanError::Cancelled`. Cancelling mid-stage is the
//! stage's responsibility (it must observe the token; `python_backend`
//! already does). The parallel executor fails FAST: the first stage
//! error cancels in-flight siblings, drains them (so their FW-2 tmp
//! cleanup runs), then reports the first error.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::Instant;

use bincode::Options;
use futures::{FutureExt, StreamExt};
use tokio::sync::{broadcast, mpsc};
use tokio_util::sync::CancellationToken;

use crate::framework::artifact::{
    ArtifactContentId, ArtifactMetadata, BranchDecision, ContentHash, InvocationKey,
};
use crate::framework::artifact_store::{
    ArtifactRole, ArtifactStoreError, capture, unpersisted_content_id,
};
use crate::framework::cache::{CacheHandle, CacheHit};
use crate::framework::control::{Control, ControlPolicy, StepMetrics};
use crate::framework::error::{PlanError, StageError};
use crate::framework::execution::{
    DEFAULT_REMOTE_TIMEOUT, DataClassification, EXECUTION_PROTOCOL_VERSION, ExecutionAdapter,
    ExecutionDeadline, ExecutionRequest, ExecutionResources, LocalExecutionAdapter,
};
#[cfg(feature = "p2p")]
use crate::framework::execution::{
    ExecutionFailure, ExecutionFailureKind, ExecutionPlacement, ExecutionResult,
    drive_execution_placed,
};
use crate::framework::plan::{CompiledPlan, NodeId};
use crate::framework::resource::Resource;
use crate::framework::stage::{ErasedArtifact, InProcessArtifact, StageContext, StageDyn};
use crate::framework::status::{
    DEFAULT_BROADCAST_CAPACITY, StageEvent, StatusHub, spawn_status_writer_checked,
};

// The executor is split by responsibility; each submodule glob-imports this
// module (`use super::*`) and this module glob-imports each of them, so they
// share one namespace exactly as the single file did.
mod admission;
mod cache_io;
mod checkpoint;
mod ctx;
mod failure;
mod hashing;
mod node;
mod parallel;
mod pipeline;
mod prepare;
mod release;
mod request;
mod run;
mod run_node;
mod scheduler;
mod sequential;
mod spawn;
mod speculation;

use admission::*;
use cache_io::*;
use checkpoint::*;
use ctx::*;
use failure::*;
use hashing::*;
use node::*;
use pipeline::*;
use prepare::*;
use request::*;
use run::*;
use run_node::*;
use scheduler::*;
use sequential::*;
use spawn::*;
use speculation::*;

pub use ctx::{
    DEFAULT_MAX_IN_FLIGHT, ExecCtx, FailurePolicy, PlanResult, StageWarning, UNLIMITED_MEM_GIB,
};
pub(crate) use ctx::{TrainingIoNodeAdmission, TrainingIoNodeAdmissionResolver};
// Only the HPO result tests name this path from outside the executor.
#[cfg(test)]
pub(crate) use failure::CONTROL_PRUNE_MESSAGE;
pub use parallel::ParallelExecutor;
pub(crate) use prepare::{prepare_plan_for_execution, prepare_plan_for_parallel_execution};
pub use run::execute_plan;
pub use sequential::SequentialExecutor;

// The test suites are child modules so they keep access to the executor's
// private items: the main suite in executor/tests.rs (+ executor/tests/), and
// the per-ticket suites in the executor_tests_*.rs siblings. Rationale for the
// file-level clippy allow is documented at the top of executor/tests.rs.
#[cfg(test)]
#[path = "executor_tests_fnd.rs"]
mod executor_tests_fnd;
#[cfg(test)]
#[path = "executor_tests_fnd_fix.rs"]
mod executor_tests_fnd_fix;
#[cfg(test)]
#[path = "executor_tests_gr137.rs"]
mod executor_tests_gr137;
#[cfg(test)]
#[path = "executor_tests_gr138.rs"]
mod executor_tests_gr138;
#[cfg(test)]
#[path = "executor_tests_gr142.rs"]
mod executor_tests_gr142;
#[cfg(test)]
#[path = "executor_tests_gr143.rs"]
mod executor_tests_gr143;
#[cfg(test)]
#[path = "executor_tests_gr144.rs"]
mod executor_tests_gr144;
#[cfg(test)]
#[path = "executor_tests_pol_ledger.rs"]
mod executor_tests_pol_ledger;
#[cfg(test)]
#[path = "executor_tests_sched.rs"]
mod executor_tests_sched;
#[cfg(test)]
mod tests;
