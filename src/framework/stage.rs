// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `Stage` trait + `StageDyn` erased shadow + `StageContext` +
//! `ErasedArtifact`.
//!
//! Architectural keystone of the v2 framework. Reading order:
//!
//!   1. `Stage` — typed user-facing trait. Concrete ingredients (in
//!      `stages/`) implement this. Three associated types
//!      (`Input`, `Output`, `Args`) and three constants (`NAME`,
//!      `SCHEMA`, `RESOURCES`).
//!   2. `StageDyn` — object-safe shadow trait used by `Plan` to
//!      store stages as `Box<dyn StageDyn>`. Erases the typed
//!      I/O at JSON boundaries: `run_erased` accepts an
//!      `ErasedArtifact` (kind tag + JSON), deserializes into the
//!      typed `Input`, runs, re-serializes the typed `Output`.
//!      Type errors at this boundary surface as `StageError::
//!      KindMismatch` or `InputDeserialize`.
//!   3. `impl<S: Stage> StageDyn for S` — blanket impl that wires
//!      the conversion. Users never write this. Adding a new
//!      stage = `impl Stage for ...` and the blanket impl makes
//!      it executable through the framework.
//!   4. `StageContext` — bundle of execution context (job_dir,
//!      stage_dir, status broadcast, cancellation, cache).
//!   5. `ErasedArtifact` — `(kind, schema, json)` triple flowing
//!      across erased edges. Has typed `From`/`TryInto` helpers
//!      for the conversion symmetric.
//!
//! Why erased dispatch? The `Plan` builder produces a
//! `Vec<Box<dyn StageDyn>>` regardless of the typed lattice the
//! user composed. Walking that vector to execute the plan needs
//! a single `run_erased` shape. The cost (one JSON round-trip per
//! edge) is dwarfed by stage runtime (typically minutes-to-hours).
//! See `unified-launching-quill.md` "FP vectors" — this is item 1.

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, broadcast, mpsc};
use tokio_util::sync::CancellationToken;

use crate::framework::artifact::{Artifact, ContentHash};
use crate::framework::cache::CacheHandle;
use crate::framework::error::StageError;
use crate::framework::resource::Resource;
use crate::framework::status::StageEvent;

mod context;
mod erased;

pub use context::{LaunchCustody, StageContext};
pub(crate) use context::{PipelineEmission, PipelineEmitter, pipeline_channel};
pub use erased::{ErasedStageCtor, StageDyn};

/// Erased artifact: a kind-tagged binary blob that passes between
/// stages at the `StageDyn` boundary. The `kind` field MUST equal
/// the consuming stage's `Input::KIND` or the stage rejects with
/// `KindMismatch` before `Stage::run` is called.
///
/// `payload` holds the bincode-serialized form of the producing
/// stage's typed `Output` artifact. Bincode (length-prefixed binary)
/// beats serde_json for the erased edge because both ends know the
/// concrete `S::Input`/`S::Output` type — `deserialize_any` (the
/// reason bincode was rejected for the *cache record* in opt-2) is
/// not needed at the typed boundary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ErasedArtifact {
    /// Kind tag from the producing artifact's `Artifact::KIND`.
    pub kind: String,
    /// Schema version from the producing artifact's `Artifact::SCHEMA`.
    pub schema: u32,
    /// Bincode-serialized form of the typed artifact struct.
    pub payload: Vec<u8>,
}

/// Executor-internal typed artifact used to hand a value directly between
/// fused stages. Cookbooks continue implementing [`Stage`] normally; the
/// blanket [`StageDyn`] implementation creates and consumes this box.
///
/// The type is public only because it appears on the public object-safe
/// `StageDyn` seam. Its payload is intentionally opaque and has no public
/// constructor, so it is not a second artifact API.
#[doc(hidden)]
pub struct InProcessArtifact {
    value: Box<dyn std::any::Any + Send + Sync>,
}

impl InProcessArtifact {
    fn new<A: Artifact>(value: A) -> Self {
        Self {
            value: Box::new(value),
        }
    }

    fn into_typed<A: Artifact>(self) -> Result<A, Self> {
        match self.value.downcast::<A>() {
            Ok(value) => Ok(*value),
            Err(value) => Err(Self { value }),
        }
    }
}

/// Wire-format version of the `tuple<N>` merge envelope. Bumped from 1
/// (the old bincode-concat form) to 2 (a length-prefixed
/// `Vec<ErasedArtifact>` carrying each child's kind+schema, validated
/// per-child on decode). The `(A, B)` / `(A, B, C)` `Artifact` impls use
/// this as their `SCHEMA`, and the executor stamps the same value on the
/// envelopes it builds — keep them equal.
pub const TUPLE_ENVELOPE_SCHEMA: u32 = 2;

/// Envelope schema for the `list` artifact (`ListOf<E>`): a bincode
/// `Vec<ErasedArtifact>`, one framed element each. The [`ListOf`] `Artifact`
/// impl and the executor's runtime-fan-out decoder stamp/expect this value —
/// keep them equal. (ADR 0078 typed `map_output`.)
///
/// [`ListOf`]: crate::framework::artifact::ListOf
pub const LIST_ENVELOPE_SCHEMA: u32 = 1;

/// Ordered content-address manifest for a producer's pipeline-safe list.
///
/// The manifest is execution metadata only: it lets the executor validate
/// early element emissions before committing any child result. It does not
/// alter artifact schemas, cache keys, or the authoritative `ListOf` returned
/// by [`Stage::run`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct PipelineManifest {
    /// One hash per final list element, in authoritative output order.
    pub element_hashes: Vec<ContentHash>,
}

impl PipelineManifest {
    /// Build a manifest from the exact final list order. The returned hashes
    /// are only an early-execution witness; [`Stage::run`] must still return the
    /// authoritative [`ListOf`](crate::framework::artifact::ListOf).
    pub fn new(element_hashes: Vec<ContentHash>) -> Self {
        Self { element_hashes }
    }
}

impl ErasedArtifact {
    /// Wrap a concrete typed artifact for transit across the
    /// `StageDyn` boundary. Delegates to [`Artifact::encode_erased`]
    /// (default = bincode-of-self; tuples override to a per-child
    /// envelope).
    pub fn from_typed<A: Artifact>(value: &A) -> Result<Self, ErasedEncodeError> {
        value.encode_erased()
    }

    /// Reverse: typed artifact out, with strong checks. Delegates to
    /// [`Artifact::decode_erased`], which reports `Kind`/`Schema`
    /// mismatches (and, for tuples, validates each child recursively).
    pub fn into_typed<A: Artifact>(self) -> Result<A, ErasedDecodeError> {
        A::decode_erased(self)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ErasedEncodeError {
    #[error("bincode serialize: {0}")]
    Serialize(#[source] Box<bincode::ErrorKind>),
}

#[derive(Debug, thiserror::Error)]
pub enum ErasedDecodeError {
    #[error("kind mismatch: expected '{expected}', got '{got}'")]
    Kind { expected: &'static str, got: String },
    #[error("schema mismatch: expected v{expected}, got v{got}")]
    Schema { expected: u32, got: u32 },
    #[error("tuple arity mismatch: expected {expected} children, got {got}")]
    Arity { expected: usize, got: usize },
    #[error("bincode deserialize: {0}")]
    Deserialize(#[source] Box<bincode::ErrorKind>),
}

/// Where a stage's work actually crosses an execution boundary.
///
/// The default is deliberately [`Opaque`](Self::Opaque): implementing the typed
/// [`Stage`] trait proves artifact types, not that `run` stays in this process.
/// Optimizer passes that change task/admission lifetime may act only on an
/// explicit [`InProcess`](Self::InProcess) declaration. [`Subprocess`](Self::Subprocess)
/// records a known child-process boundary for audit and future policies; it is
/// never inferred from a stage name or command-line arguments.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum StageExecutionBoundary {
    /// The engine has no proof about where this stage performs its work.
    #[default]
    Opaque,
    /// The stage performs its work inside the engine process.
    InProcess,
    /// The stage owns an external child process.
    Subprocess,
}

/// Whether one stage invocation may run on another machine: a mesh peer under
/// `--launcher p2p`, or a cloud worker. Declared by the stage itself through
/// [`Stage::placement`]; the engine never infers it from a stage name.
///
/// The default is [`LocalOnly`](Self::LocalOnly). Implementing [`Stage`] says
/// nothing about where the work may go: a stage can read host-local files, a
/// local registry or database, or data its owner never meant to leave the
/// machine. A stage opts in with [`Remote`](Self::Remote) only when it reads
/// nothing but its typed input and args, and writes nothing but its output under
/// `StageContext::stage_dir`, so the same invocation computes the same result on
/// any machine running the same code.
///
/// `Remote` carries the class of the data the invocation handles. The dispatch
/// trust matrix decides which peers may receive it: `Public` may go to any peer,
/// `Internal` only to a registered or trusted one, and `Restricted` to none, so
/// a `Remote` declaration with `Restricted` data still runs on this machine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "placement", rename_all = "snake_case")]
#[non_exhaustive]
pub enum StagePlacement {
    /// Runs only on the machine that runs the plan.
    #[default]
    LocalOnly,
    /// May run on another machine whose trust admits `data_class`.
    Remote {
        data_class: crate::framework::execution::DataClassification,
    },
}

impl StagePlacement {
    /// A stage that may run elsewhere, handling data of `data_class`.
    pub const fn remote(data_class: crate::framework::execution::DataClassification) -> Self {
        Self::Remote { data_class }
    }

    /// The data class to dispatch with, or `None` when the invocation must stay
    /// on this machine (declared local, or restricted data).
    pub fn remote_class(self) -> Option<crate::framework::execution::DataClassification> {
        match self {
            Self::Remote { data_class }
                if data_class != crate::framework::execution::DataClassification::Restricted =>
            {
                Some(data_class)
            }
            _ => None,
        }
    }
}

/// Typed user-facing trait. Implementors are concrete stages.
///
/// Constants:
///   - `NAME` — stable identifier. Used in cache keys, status
///     events, the CLI (`lamu-train stage <name>`).
///   - `SCHEMA` — bumpable version. Bump when the stage's I/O
///     contract changes; cache entries from a different schema
///     are invalidated.
///   - `RESOURCES` — what the stage holds while running. The
///     executor acquires per-Resource semaphores in this list
///     before calling `run`.
///
/// Associated types:
///   - `Input` / `Output` — the typed artifacts. `()` is allowed
///     for graph-input stages (no upstream artifact).
///   - `Args` — stage-specific configuration. Recipes assemble
///     these. Must be serde + JsonSchema for the catalog.
#[async_trait]
pub trait Stage: Send + Sync + 'static {
    const NAME: &'static str;
    const SCHEMA: u32;
    const RESOURCES: &'static [Resource];

    /// Conservative peak RAM this stage holds while running, in GiB. `0`
    /// (default) = no memory reservation. The parallel executor gates the SUM
    /// of in-flight stages' `MEMORY_GIB` against a box-fit budget (`MemTotal −
    /// floor`), so declared reservations cannot stack past that configured
    /// budget (the per-`Resource` type tags above serialize by KIND, not by
    /// capacity). This is not an OOM guarantee; declarations and host snapshots
    /// can be wrong. Heavy stages set a conservative bound; light stages use `0`.
    const MEMORY_GIB: u32 = 0;

    /// Whether re-running this stage with the same input + args
    /// produces a byte-equal output artifact.
    ///
    /// Default `true` matches pure-function stages (filter, split,
    /// convert). Training stages must override to `false` — model
    /// weights have stochastic seeds (CUDA nondeterminism, data
    /// loader shuffle, dropout) so two runs of the same stage
    /// produce different ckpt bytes even with identical args.
    ///
    /// Executor uses this when computing downstream cache keys:
    /// for `DETERMINISTIC = true`, downstream sees this stage's
    /// output content_hash (real fingerprint). For
    /// `DETERMINISTIC = false`, downstream sees a synthesized
    /// fingerprint = hash(stage_name ‖ schema ‖ args_canon ‖
    /// input_hash) — stable across re-runs so a downstream stage
    /// doesn't re-execute just because its upstream was retrained.
    const DETERMINISTIC: bool = true;

    /// The stage's execution semantics (general runner; docs/GENERAL_RUNNER.md):
    /// determinism, effect and partiality, which decide whether the optimizer
    /// may drop, fuse, speculate or rerun it. `None` (the default) means
    /// [`StageSemantics::legacy`](blut_types::semantics::StageSemantics::legacy)`(DETERMINISTIC)`:
    /// pure and atomic, as every stage was before.
    ///
    /// A stage that sets `SEMANTICS` must also set
    /// [`DETERMINISTIC`](Self::DETERMINISTIC) so that `DETERMINISTIC ==
    /// determinism.is_reproducible()`: downstream cache identity still keys on
    /// `DETERMINISTIC`. Debug builds assert the two agree. A
    /// [`Seeded`](blut_types::semantics::Determinism::Seeded) stage is
    /// reproducible (its seed is in its key), so it sets `DETERMINISTIC =
    /// true` and reads its seed from
    /// [`StageContext::seed`](crate::framework::StageContext::seed).
    const SEMANTICS: Option<blut_types::semantics::StageSemantics> = None;

    /// Whether the stage reports invocation identity outside its args
    /// ([`cache_extras`](Self::cache_extras)): input file digests, environment
    /// digests, toolchain versions. The executor then resolves the extras
    /// before its cache lookup and folds them into the cache key. Default
    /// false: the key is the args alone, as before.
    const RESOLVES_CACHE_EXTRAS: bool = false;

    /// Execution-boundary declaration consumed by optimizer policy.
    ///
    /// Default `Opaque` preserves the normal per-stage executor boundary. A
    /// stage may opt into fusion only by declaring `InProcess`; stages that own
    /// an external child should declare `Subprocess`. This metadata never enters
    /// artifact or cache identity.
    const EXECUTION_BOUNDARY: StageExecutionBoundary = StageExecutionBoundary::Opaque;

    /// Whether the stage implementation is safe to execute before a branch
    /// decision is known (ADR 0102). Default false is fail-closed.
    ///
    /// This is deliberately distinct from [`DETERMINISTIC`](Self::DETERMINISTIC):
    /// byte-equal output does not prove absence of network writes, subprocess
    /// effects, global mutation, or writes outside `StageContext::stage_dir`.
    /// An implementation opting in must keep every externally visible write and
    /// every returned backing file beneath `stage_dir`, must not inspect the
    /// canonical job root, sibling stage directories, or canonical cache, and
    /// must produce the same result when `job_dir` and `cache` are private
    /// scratch equivalents. Long-running work must cooperate with cancellation
    /// so a rejected branch can be drained and deleted. It must not change the
    /// ownership/permissions of scratch paths or create entries the engine
    /// cannot remove during rejection cleanup.
    /// A PlanSpec node must also opt in with `pure: true`; neither declaration
    /// authorizes speculation by itself.
    const SPECULATION_SAFE: bool = false;

    /// Whether this producer may expose ordered output elements before
    /// [`run`](Self::run) returns its authoritative list (ADR 0102).
    ///
    /// Default false is fail-closed. Opting in promises that every early item
    /// is immutable, content-addressed, emitted in the manifest's index space,
    /// and still appears byte-identically in the final `ListOf`. Each element
    /// type must separately opt into
    /// [`Artifact::PIPELINE_STANDARD_ENCODING`] and every value must certify
    /// all embedded backing handles through
    /// [`Artifact::pipeline_storage_is_stable`]; attempt-local handles are
    /// declined because parent promotion renames that directory while a
    /// consumer could still be reading it. The executor validates the complete
    /// sequence before committing any overlapped child; a mismatch discards
    /// private work and falls back to ordinary fan-out.
    const PIPELINE_OUTPUT_SAFE: bool = false;

    /// Whether this consumer may run privately on a certified producer item
    /// before that producer returns its authoritative list.
    ///
    /// This is deliberately separate from [`SPECULATION_SAFE`](Self::SPECULATION_SAFE):
    /// existing stages may have opted into condition-gated speculation under
    /// its two-key plan-author contract without consenting to `map_output`
    /// overlap. Default false keeps those cookbooks ordinary until they review
    /// and explicitly certify this lifecycle. The same private-discard
    /// obligations apply: all writes and returned backings stay beneath the
    /// supplied private `stage_dir`; the stage performs no network, global,
    /// canonical-cache, job-root, or sibling effects; it behaves identically
    /// with private scratch `job_dir`/`cache` handles; long-running work honors
    /// cancellation; and every created path remains removable by the engine.
    /// Unlike condition speculation, this certificate does not use a
    /// PlanSpec `pure` bit because map templates cannot currently request it.
    const PIPELINE_INPUT_SAFE: bool = false;

    /// CPU cores this stage keeps busy while running. Default 1 (a
    /// single-threaded or GPU-bound stage). Used by the p2p dispatch
    /// path to size the `ResourceRequest` sent to peers — a rayon/
    /// dataloader-heavy stage should declare its real parallelism so
    /// peer selection doesn't schedule it onto a 1-core box.
    ///
    /// Deliberately a const, not args-aware (unlike `memory_gib_for`/
    /// `gpu_permits`): training stages — the ones whose core count
    /// scales with args (DDP nproc) — are excluded from dispatch by
    /// policy, so no dispatchable stage needs it today. If that ever
    /// changes, add a `cpu_cores_for(args)` alongside the existing
    /// args-aware pair rather than widening this const.
    const CPU_CORES: u32 = 1;

    /// Whether this stage is ADVISORY (ADR 0156). An advisory stage's failure is
    /// recorded as a non-fatal warning and PRUNES its descendants, but does NOT
    /// fail the plan / exit non-zero — the canonical case is a `--dry-run` /
    /// verdict gate that runs after training: its verdict is information, not a
    /// build gate, so it must never mislabel a good training run as a failure.
    /// A real *promotion* gate stays `false` (fatal). Opt-in: default `false`.
    const ADVISORY: bool = false;

    /// Retry policy for this stage (D1). Default: no retry. Override for
    /// stages whose failures are often transient (network downloads,
    /// OOM-prone trainers). A plan can override per-node via
    /// `Plan::with_retry`.
    const RETRY: crate::framework::retry::RetryPolicy = crate::framework::retry::RetryPolicy::NONE;

    /// Soft/hard timeout for one attempt of this stage (D2). Default:
    /// none. Override (or `Plan::with_timeout`) to bound a stage that
    /// can hang.
    const TIMEOUT: crate::framework::retry::StageTimeout =
        crate::framework::retry::StageTimeout::NONE;

    type Input: Artifact;
    type Output: Artifact;
    type Args: serde::Serialize
        + serde::de::DeserializeOwned
        + schemars::JsonSchema
        + Send
        + Sync
        + 'static;

    /// How many `Resource::Gpu` permits to hold (default 1). A single-job DDP
    /// stage overrides this to its `nproc_per_node` so it holds every GPU it
    /// uses, blocking single-GPU cells from co-scheduling onto those devices.
    /// Typed `Args` access; the erased `StageDyn::gpu_permits` deserializes and
    /// delegates here.
    fn gpu_permits(&self, _args: &Self::Args) -> u32 {
        1
    }

    /// This stage's GPU ask (ADR 0087). Default derives from
    /// [`gpu_permits`](Self::gpu_permits) — a whole-device exclusive request for
    /// each permit, `min_vram_mib = 0` — so an un-annotated stage schedules
    /// exactly as before. Override to declare a VRAM floor.
    fn gpu_request(&self, args: &Self::Args) -> crate::broker::gpu::GpuRequest {
        crate::broker::gpu::GpuRequest {
            count: self.gpu_permits(args),
            min_vram_mib: 0,
            exclusive: true,
        }
    }

    /// The ONE declarative resource surface (ADR 0133). Every new resource
    /// capability (calibration dimensions, tunables, io-profile terms) lands as
    /// a FIELD on [`blut_types::envelope::ResourceEnvelope`] — never as another
    /// trait method. The default composes from the legacy per-method
    /// declarations, so every existing stage compiles and bills identically. A
    /// cookbook overrides this to declare a byte-granular footprint and the
    /// calibration dimensions the measured-peak store keys on.
    fn resource_envelope(&self, args: &Self::Args) -> blut_types::envelope::ResourceEnvelope {
        blut_types::envelope::ResourceEnvelope::from_parts(
            self.memory_gib_for(args),
            self.gpu_request(args),
        )
    }

    /// Args-aware RAM reservation (default = the const `MEMORY_GIB`). A DDP
    /// stage scales it ×nproc (each rank is a full process).
    fn memory_gib_for(&self, _args: &Self::Args) -> u32 {
        Self::MEMORY_GIB
    }

    /// Exact synchronous/base byte envelope used when this stage declares
    /// training-I/O profiles. Unlike [`memory_gib_for`](Self::memory_gib_for),
    /// this seam can use immutable launch hints such as an admitted batch size;
    /// it remains execution-only and does not enter cache identity.
    ///
    /// The default preserves the historical whole-GiB reservation exactly.
    fn training_io_sync_base_bytes(
        &self,
        args: &Self::Args,
        _hints: crate::framework::async_io::TrainingIoHints,
    ) -> u64 {
        u64::from(self.memory_gib_for(args)) * crate::broker::footprint::GIB
    }

    /// Ordered, complete async-I/O candidates for this stage, fastest first,
    /// with an explicit fully-inline tail. The default is deliberately empty:
    /// existing cookbook stages retain their exact legacy execution behavior.
    ///
    /// Hints are immutable launch-time facts, not stage args, so using them to
    /// shape execution cannot change cache or artifact identity.
    fn training_io_candidates(
        &self,
        _args: &Self::Args,
        _hints: crate::framework::async_io::TrainingIoHints,
    ) -> Vec<crate::framework::async_io::TrainingIoCandidate> {
        Vec::new()
    }

    /// Declare the exact ordered element hashes this run may emit early.
    /// `None` keeps the ordinary post-completion `ListOf` fan-out even when the
    /// stage type is pipeline-certified. The manifest is execution metadata
    /// only and must not participate in artifact or cache identity.
    fn pipeline_manifest(
        &self,
        _input: &Self::Input,
        _args: &Self::Args,
    ) -> Option<PipelineManifest> {
        None
    }

    /// Run the stage. Pure function over `(input, args)` plus
    /// whatever side effects the stage's nature requires (reading
    /// `ctx.job_dir`, writing to `ctx.stage_dir`, etc.).
    async fn run(
        &self,
        ctx: &StageContext,
        input: Self::Input,
        args: &Self::Args,
    ) -> Result<Self::Output, StageError>;

    /// Submit-time validation (BLUT-API Phase D / P6): a missing script or an
    /// argument that cannot work fails here with a precise message instead of
    /// deep in a subprocess. Default `Ok(())` = no preflight; pure stages keep
    /// it. A cookbook stage overrides to check script-exists, the recipe↔script
    /// arg contract, free disk, etc.
    ///
    /// Checked by `blut exp arm check` and before a trial is submitted
    /// (`exp::preflight`). Other launches do not call it, so a stage must repeat
    /// any check it depends on inside `run`.
    async fn preflight(&self, _args: &Self::Args) -> Result<(), StageError> {
        Ok(())
    }

    /// The semantics of this invocation. Default: [`SEMANTICS`](Self::SEMANTICS),
    /// else [`StageSemantics::legacy`](blut_types::semantics::StageSemantics::legacy)
    /// of [`DETERMINISTIC`](Self::DETERMINISTIC).
    fn semantics(&self, _args: &Self::Args) -> blut_types::semantics::StageSemantics {
        Self::SEMANTICS
            .unwrap_or_else(|| blut_types::semantics::StageSemantics::legacy(Self::DETERMINISTIC))
    }

    /// A short human label for this node in graphs and queue views (a command
    /// node shows its command). Default `None`: the stage name is shown.
    fn node_label(&self, _args: &Self::Args) -> Option<String> {
        None
    }

    /// Invocation identity outside the args, folded into the cache key when
    /// [`RESOLVES_CACHE_EXTRAS`](Self::RESOLVES_CACHE_EXTRAS) is set. Runs on a
    /// blocking thread before the cache lookup. Environment values must be
    /// digests, never raw values. Default: none.
    fn cache_extras(
        &self,
        _args: &Self::Args,
    ) -> crate::framework::invocation_identity::NodeCacheExtras {
        crate::framework::invocation_identity::NodeCacheExtras::default()
    }

    /// Whether this invocation's output may be cached at all. `false` makes
    /// the executor skip both the lookup and the insert. Default `true`.
    fn cacheable(&self, _args: &Self::Args) -> bool {
        true
    }

    /// Called on a cache hit, before the node is reported skipped: put the
    /// cached artifact's effects back where the stage expects them (a
    /// command's output files, say). Runs on a blocking thread. An error is
    /// logged and the node runs as a miss. Default: nothing to restore.
    fn restore_on_hit(
        &self,
        _args: &Self::Args,
        _artifact: &ErasedArtifact,
        _stage_dir: &std::path::Path,
    ) -> Result<(), StageError> {
        Ok(())
    }

    /// The stage's durable-resume contract (P7): WHERE this `(stage, args)`'s
    /// recovery checkpoint lives + WHAT it must contain. Default `None` = not
    /// resumable (pure stages, and any stage that hasn't opted in). A training
    /// stage returns `Some(ResumeToken{resume_dir, required_keys})` keyed on
    /// `ctx.cache_key` (via [`crate::framework::resume::resume_dir`]); the
    /// executor consults it on a retry to auto-inject `--resume`.
    fn resume_handle(
        &self,
        _ctx: &StageContext,
        _args: &Self::Args,
    ) -> Option<crate::framework::resume::ResumeToken> {
        None
    }

    /// Opt in to a mid-stage checkpoint slot (CONTRACT.md §8). Return `true`
    /// for a long-running stage whose trainer can write step checkpoints and
    /// resume from them. The executor then gives every local attempt a
    /// durable slot keyed by this invocation's cache key, decides whether the
    /// attempt resumes, and sets `StageContext::checkpoint`. Default `false`:
    /// no slot, and the stage restarts from its beginning as before.
    fn checkpoint_slot(&self, _args: &Self::Args) -> bool {
        false
    }

    /// Declare that this invocation may give its GPU back by checkpointing
    /// and exiting when a participation profile takes the GPU away
    /// (docs/PARTICIPATION.md P7): BLUT signals it, requeues it and resumes
    /// it from its checkpoint slot when the GPU is offered again. A GPU node
    /// that does not declare it is never started where a profile switch can
    /// take the GPU. Default `false`. A stage that returns `true` must stop
    /// when asked: it puts a [`StageRelease`](crate::framework::StageRelease)
    /// handle in [`StageContext::release`] (`graceful` calls its `terminate`,
    /// then its `kill` after the grace; `now` its `kill`), or else stops on
    /// its cancel token. It returns
    /// [`StageError::Preempted`]
    /// when its trainer stopped at a checkpoint on request (exit 75);
    /// [`crate::framework::stage_release`] has the whole rule. The command
    /// stages do all of this.
    fn preemptible(&self, _args: &Self::Args) -> bool {
        false
    }

    /// Declare that this invocation, besides being [`Self::preemptible`],
    /// can stop at its next checkpoint when asked (CONTRACT.md §13): it
    /// watches `BLUT_DRAIN_FILE`, reports its checkpoints in
    /// `BLUT_CHECKPOINT_STATUS` and exits 75 after the checkpoint
    /// (docs/PARTICIPATION.md P12). The executor then sets
    /// [`StageContext::handoff`] when the stage has a checkpoint slot, and
    /// the stage forwards its two files to the trainer. Default `false`: such
    /// a node is asked to stop with SIGTERM instead.
    fn drains(&self, _args: &Self::Args) -> bool {
        false
    }

    /// Per-step divergence sentinel (P7). Given one `StageStep` update payload,
    /// return `true` if the run has diverged (loss > k·EMA, grad-norm spike, …)
    /// so the executor can stop it early with a typed `Diverged` error instead
    /// of burning the whole budget. Default `false` — the framework's built-in
    /// `KillOnNaN` policy still catches non-finite metrics regardless; override
    /// for a domain-aware threshold.
    fn divergence_check(&self, _step: &serde_json::Value) -> bool {
        false
    }

    /// A fingerprint of this stage's EXTERNAL code (e.g. the SHA-256 of the
    /// Python training script it shells), folded into the cache key (S4 / P9).
    /// Default `None`: the stage's behavior lives entirely in the compiled
    /// binary, covered by the build git hash the Executor already mixes in. A
    /// SCRIPT-backed stage MUST override — else editing a kernel with identical
    /// args silently reuses the stale checkpoint (the data-loss gap G9). The
    /// hash catches even an UNCOMMITTED edit (which the git hash misses).
    fn code_fingerprint(&self) -> Option<Vec<u8>> {
        None
    }

    /// Whether this invocation may run on another machine, and the class of
    /// the data it handles ([`StagePlacement`]). Default
    /// [`StagePlacement::LocalOnly`]: under `--launcher p2p` the stage runs on
    /// the submitting machine as part of the same plan. Override with
    /// [`StagePlacement::remote`] only for a stage whose result depends on
    /// nothing but its typed input, its args and the code, and whose output
    /// lives under `StageContext::stage_dir`. A worker runs it only when its
    /// own build makes the same declaration for the same args.
    fn placement(&self, _args: &Self::Args) -> StagePlacement {
        StagePlacement::LocalOnly
    }
}

#[cfg(test)]
mod tests;
