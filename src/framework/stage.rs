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

/// One early list element retained in the executor's bounded semantic lane.
/// The slot permit deliberately travels with the queued/running item, so the
/// declared capacity covers both states rather than only transport backlog.
pub(crate) struct PipelineEmission {
    pub(crate) index: usize,
    pub(crate) artifact: ErasedArtifact,
    pub(crate) content_hash: ContentHash,
    pub(crate) _slot: OwnedSemaphorePermit,
}

/// A payload sink whose heap capacity is reserved from the admitted item
/// envelope before serialization and can never grow past it. This is the
/// engine-enforced half of `Artifact::PIPELINE_STANDARD_ENCODING`; ordinary
/// erased encoders are intentionally not involved.
struct BoundedPipelinePayload {
    bytes: Vec<u8>,
    max_len: usize,
    exceeded: bool,
}

impl BoundedPipelinePayload {
    fn try_new(max_len: usize) -> Option<Self> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(max_len).ok()?;
        Some(Self {
            bytes,
            max_len,
            exceeded: false,
        })
    }
}

impl std::io::Write for BoundedPipelinePayload {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let Some(next_len) = self.bytes.len().checked_add(buf.len()) else {
            self.exceeded = true;
            return Err(std::io::Error::other("pipeline payload length overflow"));
        };
        if next_len > self.max_len {
            self.exceeded = true;
            return Err(std::io::Error::other(
                "pipeline payload exceeds admitted item envelope",
            ));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Producer handle installed into one [`StageContext`] by the executor.
#[derive(Clone)]
pub(crate) struct PipelineEmitter {
    slots: Arc<Semaphore>,
    tx: mpsc::UnboundedSender<PipelineEmission>,
    element_kind: &'static str,
    producer_name: &'static str,
    max_item_bytes: u64,
}

pub(crate) type PipelineReceiver = mpsc::UnboundedReceiver<PipelineEmission>;

/// Create a semantic pipeline lane whose retained item count is bounded by
/// `capacity`. The transport itself is unbounded only because every send owns
/// a semaphore permit acquired before encoding; the permit remains inside the
/// emission until the consumer finishes or drops it.
pub(crate) fn pipeline_channel(
    capacity: u32,
    max_item_bytes: u64,
    element_kind: &'static str,
    producer_name: &'static str,
) -> (PipelineEmitter, PipelineReceiver) {
    let capacity = usize::try_from(capacity).expect("u32 pipeline capacity must fit usize");
    assert!(capacity > 0, "bounded pipeline capacity must be positive");
    let (tx, rx) = mpsc::unbounded_channel();
    (
        PipelineEmitter {
            slots: Arc::new(Semaphore::new(capacity)),
            tx,
            element_kind,
            producer_name,
            max_item_bytes,
        },
        rx,
    )
}

/// Per-stage execution context. Holds everything `Stage::run`
/// needs that isn't its own typed input + args.
///
/// One `StageContext` per stage invocation; the executor builds
/// it. Stages cannot create their own — that would let them
/// invent a stage_dir or status sender, which would break audit
/// integrity.
#[non_exhaustive]
pub struct StageContext {
    /// Root job directory. Stages may read from sibling stages'
    /// dirs but should write only to their own `stage_dir`.
    pub job_dir: PathBuf,
    /// `<job_dir>/stages/<idx>-<name>/`. Stage writes its primary
    /// artifact + sidecar metadata here.
    pub stage_dir: PathBuf,
    /// 0-indexed position of this stage in the executor's topo
    /// walk. Stages emit `StageStep` events under this node_idx
    /// so dashboards can route progress correctly when the same
    /// stage appears at multiple positions in a plan.
    pub node_idx: u32,
    /// Broadcast sender for status events. Stages emit `StageStep`
    /// for fine-grained progress; framework code emits
    /// Begin/End/Failed/Skipped/Blocked.
    pub status_tx: broadcast::Sender<StageEvent>,
    /// Cooperative cancellation. Stages with long-running
    /// subprocesses (Python trainer) listen via `is_cancelled`
    /// and SIGTERM their child.
    pub cancel: CancellationToken,
    /// Cache handle for read/write.
    pub cache: Arc<CacheHandle>,
    /// Owning tenant for this invocation (ADR 0096). Cookbook stages and
    /// sidecars use this single axis for tenant-scoped persistence and egress
    /// policy. Defaults to the flat `default` namespace in test/legacy paths.
    pub tenant: crate::tenant::Tenant,
    /// Name of the recipe this plan was compiled from. Transitional cookbook
    /// compatibility code may use it to build a recipe-scoped calibration key;
    /// the generic engine admission path uses typed stage declarations instead.
    /// Empty for `for_test` contexts.
    pub recipe_name: String,
    /// Where to place this stage's work (#3). `Local` (default) = this box;
    /// a launcher-aware backend submits to Slurm/Ray when set. Threaded from
    /// the CLI `--launcher` flag via `ExecCtx`.
    pub launch_target: crate::config::launcher::LaunchTarget,
    /// Phase-G scheduler: the GPU DEVICE index this job is pinned to (or
    /// `None` for the box default). A launcher-aware backend exports
    /// `CUDA_VISIBLE_DEVICES=<idx>` for its trainer subprocess so concurrent
    /// partition cells each run on their OWN GPU. Threaded from `ExecCtx`.
    /// For a multi-device grant (ADR 0087) this holds the FIRST granted device;
    /// [`gpu_devices`](Self::gpu_devices) carries the full set.
    pub device_index: Option<usize>,
    /// ADR 0087: the exact GPU device indices this stage run was granted by the
    /// `GpuScheduler` (empty for a CPU-only stage). A launcher-aware backend
    /// exports `CUDA_VISIBLE_DEVICES` from this csv; the per-device exclusive
    /// grant is the engine's hard no-collision guarantee independent of it.
    pub gpu_devices: Vec<usize>,
    /// Transitional LamQuant compatibility signal for a warmed per-sample
    /// cache. Generic engine launch admission does not derive or set it from
    /// recipe JSON. It stays out of the stage cache key because warming does
    /// not change the trained output.
    pub fb_warm: bool,
    /// Transitional LamQuant compatibility override for decode workers.
    /// Generic engine launch admission leaves this `None`.
    pub admitted_workers: Option<u32>,
    /// Transitional LamQuant compatibility override for batch size. Generic
    /// engine launch admission leaves this `None`.
    pub admitted_batch_size: Option<u32>,
    /// ADR 0103: the one concrete async-I/O profile admitted for THIS node.
    /// `None` preserves the legacy behavior for stages that declare no
    /// candidates. This is execution policy only and never participates in
    /// args, schemas, cache keys, logical hashes, or artifact identity.
    pub training_io_profile: Option<crate::framework::async_io::TrainingIoProfile>,
    /// Executor-owned producer handle for ADR 0102 bounded pipeline overlap.
    /// Absent on the ordinary/default-off path and intentionally inaccessible
    /// outside this crate; cookbook stages interact only through
    /// [`pipeline_enabled`](Self::pipeline_enabled) and
    /// [`emit_pipeline_item`](Self::emit_pipeline_item).
    pub(crate) pipeline_emitter: Option<PipelineEmitter>,
    /// This stage invocation's CACHE KEY (the engine's canonical "same input +
    /// same args + same schema" fingerprint). Threaded so a durable-resume train
    /// stage can derive a STABLE per-config resume directory (via
    /// [`crate::framework::resume::resume_dir`]) that a cross-invocation re-run
    /// with identical args resolves to the same path — finding the prior run's
    /// recovery checkpoint. A different training arg ⇒ a different key ⇒ a fresh
    /// dir ⇒ a fresh run (conservative: never resume onto a foreign checkpoint).
    pub cache_key: crate::framework::artifact::InvocationKey,
    /// 1-based retry attempt number (S3 / P7). `1` on the first try; the executor
    /// increments it per attempt. A resumable stage reads this together with
    /// [`resume_from`](Self::resume_from): attempt ≥ 2 with `resume_from = Some`
    /// means "warm-start from the prior attempt's checkpoint" (the Executor owns
    /// the retry/resume axis — one writer per env axis, P7).
    pub attempt: u32,
    /// Set by the Executor on a RETRY when the stage's
    /// [`Stage::resume_handle`] reported a checkpoint AND the crash-gated
    /// [`crate::framework::resume::decide_resume`] said `Resume`. The stage
    /// appends `--resume <dir>` to its trainer argv. `None` = start fresh (first
    /// attempt, a non-resumable stage, or a fresh decision).
    pub resume_from: Option<PathBuf>,
    /// The mid-stage checkpoint slot for this attempt (CONTRACT.md §8), set by
    /// the executor when the stage opts in with [`Stage::checkpoint_slot`].
    /// The stage forwards it to its trainer with
    /// [`CheckpointSlot::apply_to`](crate::framework::stage_checkpoint::CheckpointSlot::apply_to).
    /// `None` for stages that do not opt in, remote attempts, and fused or
    /// pipelined execution.
    pub checkpoint: Option<crate::framework::stage_checkpoint::CheckpointSlot>,
    /// The node's declared host needs (general runner, #138), from the plan
    /// node's `needs` or `--default-needs`. `None` when nothing declared them.
    /// Execution policy only: never part of the cache key.
    pub needs: Option<blut_types::admission::ResourceNeeds>,
    /// The queue class the job was launched in (`--class`).
    pub class: blut_types::admission::QueueClass,
    /// Where the lines of this stage's trainer go, and the variables the engine
    /// sets for its processes. Inert unless the launch sets it.
    pub track: crate::framework::track::MetricSink,
}

impl StageContext {
    /// The Slurm job name a stage should give the job it starts
    /// (`srun --job-name`, `sbatch --job-name`): `blut-<job id>-<node index>`.
    ///
    /// The executor records this name with the BLUT job whenever it runs a
    /// stage under `--launcher slurm`, so `blut cancel` can stop, and
    /// `plan resume` can see, a Slurm job that outlived the BLUT process that
    /// started it. A stage that names its job otherwise is invisible to both.
    pub fn slurm_job_name(&self) -> String {
        crate::jobs::slurm_job_name(&self.job_dir, self.node_idx)
    }

    /// Test-friendly constructor. `node_idx` defaults to 0 since
    /// most unit tests run a single stage at a time.
    pub fn for_test(job_dir: PathBuf, stage_dir: PathBuf) -> Self {
        Self {
            job_dir,
            stage_dir,
            node_idx: 0,
            status_tx: crate::framework::status::make_broadcast(),
            cancel: CancellationToken::new(),
            cache: Arc::new(CacheHandle::job_local(PathBuf::from("/tmp/_cache_test"))),
            tenant: crate::tenant::Tenant::default(),
            recipe_name: String::new(),
            launch_target: crate::config::launcher::LaunchTarget::Local,
            device_index: None,
            gpu_devices: Vec::new(),
            fb_warm: false,
            admitted_workers: None,
            admitted_batch_size: None,
            training_io_profile: None,
            pipeline_emitter: None,
            cache_key: crate::framework::artifact::InvocationKey::from_digest(
                crate::framework::artifact::ContentHash([0u8; 32]),
            ),
            attempt: 1,
            resume_from: None,
            checkpoint: None,
            needs: None,
            class: blut_types::admission::QueueClass::Interactive,
            track: crate::framework::track::MetricSink::for_test(),
        }
    }

    /// Build a context for a P2P PEER running ONE dispatched stage in isolation
    /// (no surrounding executor). The peer owns `job_dir`/`stage_dir` for this
    /// task and a job-local cache; everything else takes the inert defaults a
    /// single isolated stage needs. `cache_key` is a REQUIRED parameter (not a
    /// zeroed default) so concurrent peer tasks can't collide on a shared key if
    /// a stage does a content-addressed cache lookup — pass the task's input
    /// hash, which is unique per dispatch.
    #[cfg(feature = "p2p")]
    pub fn for_peer(
        job_dir: PathBuf,
        stage_dir: PathBuf,
        cache: Arc<CacheHandle>,
        cache_key: crate::framework::artifact::InvocationKey,
    ) -> Self {
        Self {
            job_dir,
            stage_dir,
            node_idx: 0,
            status_tx: crate::framework::status::make_broadcast(),
            cancel: CancellationToken::new(),
            cache,
            tenant: crate::tenant::Tenant::default(),
            recipe_name: String::new(),
            launch_target: crate::config::launcher::LaunchTarget::Local,
            device_index: None,
            gpu_devices: Vec::new(),
            fb_warm: false,
            admitted_workers: None,
            admitted_batch_size: None,
            training_io_profile: None,
            pipeline_emitter: None,
            cache_key,
            attempt: 1,
            resume_from: None,
            checkpoint: None,
            needs: None,
            class: blut_types::admission::QueueClass::Interactive,
            track: crate::framework::track::MetricSink::default(),
        }
    }

    /// Whether this invocation has an open executor-owned early-item lane.
    pub fn pipeline_enabled(&self) -> bool {
        self.pipeline_emitter
            .as_ref()
            .is_some_and(|emitter| !emitter.tx.is_closed())
    }

    /// Emit one manifest-indexed list element into the bounded semantic lane.
    ///
    /// `Ok(false)` is a conservative decline: the ordinary authoritative list
    /// remains the only output when no lane is installed, the receiver closed,
    /// the element kind is wrong, or the exact erased envelope exceeds the
    /// admitted item bound. Serialization failures remain real stage errors;
    /// cancellation while waiting for a slot returns [`StageError::Cancelled`].
    pub async fn emit_pipeline_item<A: Artifact>(
        &self,
        index: usize,
        item: &A,
    ) -> Result<bool, StageError> {
        let Some(emitter) = self.pipeline_emitter.as_ref() else {
            return Ok(false);
        };
        if emitter.tx.is_closed()
            || A::KIND != emitter.element_kind
            || !A::PIPELINE_STANDARD_ENCODING
        {
            return Ok(false);
        }
        // The producer's attempt directory is atomically renamed when the
        // parent commits. Require the artifact itself to certify every
        // embedded backing, then retain a primary-path defense in depth for an
        // incomplete implementation.
        if !item.pipeline_storage_is_stable(&self.stage_dir) {
            return Ok(false);
        }
        let primary_path = item.primary_path();
        if !primary_path.as_os_str().is_empty() && primary_path.starts_with(&self.stage_dir) {
            return Ok(false);
        }

        // Compute the standard envelope's fixed framing, then reserve a writer
        // capped to the remaining admitted bytes. Unlike a size-then-serialize
        // pass, the writer remains bounded even for stateful/custom serde
        // implementations that report or emit different lengths across calls.
        // Custom `encode_erased` hooks are never invoked here.
        // A struct and tuple serialize as the same ordered field sequence under
        // bincode. Borrow the static kind and an empty slice so an adversarially
        // long KIND cannot allocate before the admitted framing check rejects it.
        let framing_bytes =
            bincode::serialized_size(&(A::KIND, A::SCHEMA, &[] as &[u8])).map_err(|source| {
                StageError::OutputSerialize {
                    stage: emitter.producer_name,
                    source,
                }
            })?;
        let Some(payload_limit) = emitter.max_item_bytes.checked_sub(framing_bytes) else {
            return Ok(false);
        };
        let Ok(payload_limit) = usize::try_from(payload_limit) else {
            return Ok(false);
        };

        let permit = tokio::select! {
            _ = self.cancel.cancelled() => return Err(StageError::Cancelled),
            permit = Arc::clone(&emitter.slots).acquire_owned() => match permit {
                Ok(permit) => permit,
                Err(_) => return Ok(false),
            },
        };
        if self.cancel.is_cancelled() {
            return Err(StageError::Cancelled);
        }
        if emitter.tx.is_closed() {
            return Ok(false);
        }

        let Some(mut payload) = BoundedPipelinePayload::try_new(payload_limit) else {
            return Ok(false);
        };
        if let Err(source) = bincode::serialize_into(&mut payload, item) {
            if payload.exceeded {
                return Ok(false);
            }
            return Err(StageError::OutputSerialize {
                stage: emitter.producer_name,
                source,
            });
        }
        let artifact = ErasedArtifact {
            kind: A::KIND.to_string(),
            schema: A::SCHEMA,
            payload: payload.bytes,
        };
        let serialized_bytes =
            bincode::serialized_size(&artifact).map_err(|source| StageError::OutputSerialize {
                stage: emitter.producer_name,
                source,
            })?;
        if serialized_bytes > emitter.max_item_bytes {
            return Ok(false);
        }

        let emission = PipelineEmission {
            index,
            artifact,
            content_hash: item.content_hash(),
            _slot: permit,
        };
        Ok(emitter.tx.send(emission).is_ok())
    }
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
    /// (determinism == Deterministic)`: downstream cache identity still keys on
    /// `DETERMINISTIC`. Debug builds assert the two agree.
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
    /// when asked; the command stages do (SIGTERM, then a kill after the
    /// grace).
    fn preemptible(&self, _args: &Self::Args) -> bool {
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

/// A backend-agnostic constructor for a type-erased stage (Phase G /
/// C3). A cookbook exposes a static `&[(name, ErasedStageCtor)]` via
/// [`Cookbook::stages_erased`](crate::framework::cookbook::Cookbook::stages_erased);
/// a declarative `.toml` recipe resolves a stage NAME to one of these and
/// builds an erased plan ([`CompiledPlan::from_erased_chain`](crate::framework::plan::CompiledPlan::from_erased_chain)),
/// RUNTIME-kind-checking the chain. The cookbook that owns the ctor also
/// owns the stage type + its `Compatible<Backend>` witness, so the
/// erasure is sound even though the fn pointer carries no backend.
///
/// CONTRACT: a ctor MUST be safe to call concurrently and MUST return an
/// INDEPENDENT instance each call (no captured/shared mutable state) — BLUT
/// stages are zero-sized markers (`Arc::new(MyStage)`), which trivially
/// satisfies this; a stage that ever needs shared state should carry it via
/// `StageContext`, not the constructor.
pub type ErasedStageCtor = fn() -> std::sync::Arc<dyn StageDyn>;

/// Object-safe shadow. Implemented automatically for every
/// `Stage` via the blanket impl below. Users never write this.
#[async_trait]
pub trait StageDyn: Send + Sync + 'static {
    fn name(&self) -> &'static str;
    fn schema(&self) -> u32;
    fn deterministic(&self) -> bool;
    /// Erased mirror of [`Stage::EXECUTION_BOUNDARY`]. Manual `StageDyn`
    /// implementations remain opaque unless they explicitly classify it.
    fn execution_boundary(&self) -> StageExecutionBoundary {
        StageExecutionBoundary::Opaque
    }
    /// Erased mirror of [`Stage::SPECULATION_SAFE`]. Manual `StageDyn`
    /// implementations remain ineligible unless they explicitly opt in.
    fn speculation_safe(&self) -> bool {
        false
    }
    /// Erased mirror of [`Stage::PIPELINE_OUTPUT_SAFE`]. Manual `StageDyn`
    /// implementations remain ineligible unless they explicitly opt in.
    fn pipeline_output_safe(&self) -> bool {
        false
    }
    /// Erased mirror of [`Stage::PIPELINE_INPUT_SAFE`].
    fn pipeline_input_safe(&self) -> bool {
        false
    }
    /// Erased mirror of [`Stage::pipeline_manifest`]. The blanket
    /// implementation decodes both typed inputs before asking the producer;
    /// manual implementations conservatively decline by default.
    fn pipeline_manifest_erased(
        &self,
        _input: &ErasedArtifact,
        _args: &serde_json::Value,
    ) -> Result<Option<PipelineManifest>, StageError> {
        Ok(None)
    }
    fn resources(&self) -> &'static [Resource];
    fn memory_gib(&self) -> u32;
    /// Args-aware RAM reservation. Defaults to the const `memory_gib()`; a
    /// DDP stage overrides it to scale ×nproc (each rank is a full process).
    /// The executor reserves THIS against the box-fit budget.
    fn memory_gib_for(&self, _args: &serde_json::Value) -> u32 {
        self.memory_gib()
    }
    /// Erased mirror of [`Stage::training_io_sync_base_bytes`]. Manual
    /// implementations retain the historical whole-GiB base by default.
    fn training_io_sync_base_bytes(
        &self,
        args: &serde_json::Value,
        _hints: crate::framework::async_io::TrainingIoHints,
    ) -> u64 {
        u64::from(self.memory_gib_for(args)) * crate::broker::footprint::GIB
    }
    /// Erased mirror of [`Stage::training_io_candidates`]. Manual `StageDyn`
    /// implementations remain legacy/no-profile by default.
    fn training_io_candidates(
        &self,
        _args: &serde_json::Value,
        _hints: crate::framework::async_io::TrainingIoHints,
    ) -> Vec<crate::framework::async_io::TrainingIoCandidate> {
        Vec::new()
    }
    /// CPU cores held while running (`Stage::CPU_CORES`). Defaulted 1 so
    /// manual `StageDyn` impls keep the old semantics; the blanket impl
    /// forwards the const.
    fn cpu_cores(&self) -> u32 {
        1
    }
    /// Whether this stage is advisory (ADR 0156 · `Stage::ADVISORY`). Defaulted
    /// `false` so manual `StageDyn` impls keep the fatal semantics; the blanket
    /// impl below forwards `S::ADVISORY`.
    fn is_advisory(&self) -> bool {
        false
    }
    /// How many `Resource::Gpu` permits this stage holds while running. Default
    /// 1 (a single-GPU stage). A DDP stage returns `nproc_per_node` so it holds
    /// every GPU it uses — the executor's GPU pool is sized to the device count,
    /// so a DDP job blocks any single-GPU cell from co-scheduling onto a device
    /// it owns. Args-aware (nproc comes from the recipe args).
    fn gpu_permits(&self, _args: &serde_json::Value) -> u32 {
        1
    }
    /// Erased mirror of [`Stage::gpu_request`] (ADR 0087). Default derives a
    /// whole-device exclusive ask from [`gpu_permits`](Self::gpu_permits).
    fn gpu_request(&self, args: &serde_json::Value) -> crate::broker::gpu::GpuRequest {
        crate::broker::gpu::GpuRequest {
            count: self.gpu_permits(args),
            min_vram_mib: 0,
            exclusive: true,
        }
    }
    /// Erased mirror of [`Stage::resource_envelope`] (ADR 0133). Default
    /// composes from the erased legacy declarations.
    fn resource_envelope(
        &self,
        args: &serde_json::Value,
    ) -> blut_types::envelope::ResourceEnvelope {
        blut_types::envelope::ResourceEnvelope::from_parts(
            self.memory_gib_for(args),
            self.gpu_request(args),
        )
    }
    fn input_kind(&self) -> &'static str;
    fn output_kind(&self) -> &'static str;
    /// Schema of the typed input artifact. Kept separate from the stage schema:
    /// artifact persistence validates the handle contract, not the stage code
    /// version used by invocation caching.
    fn input_schema(&self) -> u32 {
        self.schema()
    }
    /// Schema of the typed output artifact. See [`StageDyn::input_schema`].
    fn output_schema(&self) -> u32 {
        self.schema()
    }
    /// If this stage's output is a `list` (`ListOf<E>`), the element `KIND`;
    /// `None` otherwise. Used by a typed runtime `map_output` fan-out to
    /// kind-check the template's root against the element type (ADR 0078).
    /// Defaulted `None` so manual `StageDyn` impls need not opt in.
    fn output_element_kind(&self) -> Option<&'static str> {
        None
    }
    /// Whether the selected input/output type is fully carried in its erased
    /// payload rather than producer-owned files.
    fn input_inline(&self) -> bool {
        false
    }
    fn output_inline(&self) -> bool {
        false
    }
    /// Whether the selected input/output artifact type explicitly permits
    /// externally owned absolute locators.
    fn input_allows_external_paths(&self) -> bool {
        false
    }
    fn output_allows_external_paths(&self) -> bool {
        false
    }
    /// Whether the artifact's logical hash is portable and can be independently
    /// re-derived from restored bytes. `false` preserves large-artifact stat
    /// fingerprints while the store validates those bytes through `ArtifactContentId`.
    fn input_hashes_contents(&self) -> bool {
        true
    }
    fn output_hashes_contents(&self) -> bool {
        true
    }
    /// Canonical typed payload used only when an artifact has no persisted
    /// backing files. Absolute path hints are normalized so in-memory identity
    /// is host-independent.
    fn input_portable_identity(&self, _art: &ErasedArtifact) -> Option<Vec<u8>> {
        None
    }
    fn output_portable_identity(&self, _art: &ErasedArtifact) -> Option<Vec<u8>> {
        None
    }
    fn args_schema(&self) -> serde_json::Value;
    /// Validate `args` when a plan is BUILT from erased stages (a `.toml`,
    /// `.json` or `.star` recipe, `plan check`), so a bad argument to the
    /// fifth stage is reported before the first four run rather than after.
    /// Applies the recipe-args preflight (unknown keys, missing required
    /// fields, scalar types) and the exact decode the executor performs.
    fn check_args(&self, _args: &serde_json::Value) -> Result<(), StageError> {
        Ok(())
    }
    fn retry(&self) -> crate::framework::retry::RetryPolicy;
    fn timeout(&self) -> crate::framework::retry::StageTimeout;

    /// Stable content address of an erased output produced by THIS
    /// stage. Deserializes the erased payload back to the typed
    /// `Output` and calls the artifact's designed `content_hash()`
    /// (FW-1). That hash addresses the on-disk *content* — never the
    /// machine-specific absolute `path` / metadata embedded in the
    /// bincode handle — so byte-identical content at two different
    /// job dirs or machines yields the same downstream cache key
    /// (`--shared-cache` hits across relocation / machines).
    ///
    /// Returns `None` only if the erased payload doesn't decode as
    /// this stage's `Output` (a contract violation the executor
    /// falls back from gracefully, see executor seam).
    fn output_content_hash(&self, art: &ErasedArtifact) -> Option<ContentHash>;

    /// Stable content address recorded by this stage's typed input artifact.
    /// The artifact store uses this value as the manifest identity, then
    /// independently recomputes it from consumer-local bytes during restore.
    fn input_content_hash(&self, _art: &ErasedArtifact) -> Option<ContentHash> {
        None
    }

    /// Re-root any absolute paths the typed `Output` embedded under
    /// `from` so they instead live under `to`, returning the rebased
    /// erased artifact (FW-2). Used by the executor after it
    /// atomically promotes a stage's `.tmp-<key>` working directory
    /// to the final `stage_dir`: the stage baked tmp-rooted paths
    /// into its handle, and this re-points them at the final
    /// location so downstream stages read the promoted files.
    ///
    /// Generic + central: works for every artifact without
    /// per-artifact code by rebasing path-shaped strings on the
    /// JSON projection of the typed output. On any decode/encode
    /// failure it returns the input unchanged (the promote still
    /// happened; only the embedded path hint would be stale).
    fn rebase_output_paths(
        &self,
        art: ErasedArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> ErasedArtifact;

    async fn run_erased(
        &self,
        ctx: &StageContext,
        input: ErasedArtifact,
        args: serde_json::Value,
    ) -> Result<ErasedArtifact, StageError>;

    /// Whether this stage can consume/produce the executor's direct typed
    /// handoff. Default false preserves hand-written `StageDyn` implementors;
    /// the blanket `impl<S: Stage>` enables it for every normal cookbook stage.
    #[doc(hidden)]
    fn supports_in_process_handoff(&self) -> bool {
        false
    }

    /// Fused-stage counterpart to [`StageDyn::run_erased`]. `erased_input`
    /// remains available for retry/fallback; `in_process_input` avoids decoding
    /// the preceding stage's bincode envelope on the successful fast path.
    #[doc(hidden)]
    async fn run_in_process(
        &self,
        _ctx: &StageContext,
        _erased_input: ErasedArtifact,
        _in_process_input: Option<InProcessArtifact>,
        _args: serde_json::Value,
    ) -> Result<(ErasedArtifact, InProcessArtifact), StageError> {
        Err(StageError::BadInput(format!(
            "stage '{}' does not support in-process fusion",
            self.name()
        )))
    }

    /// Finish FW-2 promotion without decoding the just-produced bincode
    /// envelope. Returns the rebased erased handle, the typed value for the
    /// next fused stage, and its content hash. `None` falls back safely to the
    /// established erased promotion path.
    #[doc(hidden)]
    fn promote_in_process_output(
        &self,
        _in_process: InProcessArtifact,
        _from: &std::path::Path,
        _to: &std::path::Path,
    ) -> Option<(ErasedArtifact, InProcessArtifact, ContentHash)> {
        None
    }

    /// Erased [`Stage::preflight`]: deserialize `args` → typed, run the stage's
    /// submit-time validation. An args-deserialize failure IS a preflight
    /// failure (the recipe handed the stage args it can't parse).
    async fn preflight_erased(&self, args: &serde_json::Value) -> Result<(), StageError>;

    /// Erased [`Stage::resume_handle`]. A bad-args deserialize ⇒ `None` (can't
    /// determine a resume point) — never blocks; the run starts fresh.
    fn resume_handle_erased(
        &self,
        ctx: &StageContext,
        args: &serde_json::Value,
    ) -> Option<crate::framework::resume::ResumeToken>;

    /// Erased [`Stage::checkpoint_slot`]. A bad-args deserialize is `false`.
    /// Defaults to `false` so hand-written `StageDyn` implementors keep
    /// compiling and get no slot.
    fn checkpoint_slot_erased(&self, _args: &serde_json::Value) -> bool {
        false
    }

    /// Erased [`Stage::preemptible`]. A bad-args deserialize is `false`.
    /// Defaults to `false` so hand-written `StageDyn` implementors keep
    /// compiling and are never preempted.
    fn preemptible_erased(&self, _args: &serde_json::Value) -> bool {
        false
    }

    /// Erased [`Stage::semantics`]. Undecodable args give the legacy
    /// semantics of [`deterministic`](Self::deterministic).
    fn semantics_erased(&self, _args: &serde_json::Value) -> blut_types::semantics::StageSemantics {
        blut_types::semantics::StageSemantics::legacy(self.deterministic())
    }

    /// Erased [`Stage::node_label`]. Undecodable args give `None`.
    fn node_label_erased(&self, _args: &serde_json::Value) -> Option<String> {
        None
    }

    /// Erased [`Stage::RESOLVES_CACHE_EXTRAS`].
    fn resolves_cache_extras(&self) -> bool {
        false
    }

    /// Erased [`Stage::cache_extras`]. Undecodable args give no extras.
    fn cache_extras_erased(
        &self,
        _args: &serde_json::Value,
    ) -> crate::framework::invocation_identity::NodeCacheExtras {
        crate::framework::invocation_identity::NodeCacheExtras::default()
    }

    /// Erased [`Stage::cacheable`]. Undecodable args give `true`.
    fn cacheable_erased(&self, _args: &serde_json::Value) -> bool {
        true
    }

    /// Erased [`Stage::restore_on_hit`]. Undecodable args give `Ok(())`.
    fn restore_on_hit_erased(
        &self,
        _args: &serde_json::Value,
        _artifact: &ErasedArtifact,
        _stage_dir: &std::path::Path,
    ) -> Result<(), StageError> {
        Ok(())
    }

    /// Erased [`Stage::placement`]. Args that do not deserialize are
    /// [`StagePlacement::LocalOnly`]. Defaults to `LocalOnly` so hand-written
    /// `StageDyn` implementors keep compiling and never leave the machine.
    fn placement_erased(&self, _args: &serde_json::Value) -> StagePlacement {
        StagePlacement::LocalOnly
    }

    /// Erased [`Stage::divergence_check`] (the step payload is already erased).
    fn divergence_check(&self, step: &serde_json::Value) -> bool;

    /// Erased [`Stage::code_fingerprint`] — the script/code hash folded into the
    /// cache key (S4).
    fn code_fingerprint(&self) -> Option<Vec<u8>>;

    // ── P2P data-plane (artifact bundle transfer) ─────────────────────────
    // These mirror `output_content_hash` / `rebase_output_paths` but for the
    // INPUT side, so a peer can ship/rebase/verify the artifact it was handed.
    // Keyed on `S::Input`/`S::Output` via monomorphization — the dispatched
    // stage (resolved by name through the Catalog) fixes the concrete type on
    // both ends, so no per-artifact KIND registry is needed.

    /// Absolute paths embedded in this stage's INPUT artifact that are `root`
    /// or a descendant of it (decode `S::Input` → JSON → collect path-shaped
    /// strings that exist on disk under `root`). `None` = the erased artifact
    /// didn't decode as `S::Input`. Used by `bundle()` to find the backing
    /// files to ship. The producer writes only under its own stage_dir, so
    /// `root` = the producing stage_dir bounds the shipped subtree.
    ///
    /// Defaults to `None` so the trait stays extensible; the blanket
    /// `impl<S: Stage>` supplies the real type-aware logic for every in-tree
    /// stage. (These P2P methods are intentionally defaulted — unlike the
    /// older required methods — so the trait surface can grow without
    /// touching hypothetical hand-written implementors.)
    fn input_backing_under(
        &self,
        _art: &ErasedArtifact,
        _root: &std::path::Path,
    ) -> Option<Vec<std::path::PathBuf>> {
        None
    }

    /// As `input_backing_under` but for the stage's OUTPUT artifact (the peer
    /// ships its result back the same way).
    fn output_backing_under(
        &self,
        _art: &ErasedArtifact,
        _root: &std::path::Path,
    ) -> Option<Vec<std::path::PathBuf>> {
        None
    }

    /// Whether the typed input handle still contains any absolute path strings.
    /// The artifact store uses this to distinguish genuinely inline values from
    /// path-bearing artifacts whose backing bytes escaped the declared root.
    fn input_contains_absolute_paths(&self, _art: &ErasedArtifact) -> Option<bool> {
        None
    }

    /// Output-role counterpart of [`StageDyn::input_contains_absolute_paths`].
    fn output_contains_absolute_paths(&self, _art: &ErasedArtifact) -> Option<bool> {
        None
    }

    /// Primary locator declared by the typed input artifact. Artifact storage
    /// uses this only to distinguish pathless inline-style sentinels from an
    /// unresolved relative backing.
    fn input_primary_path(&self, _art: &ErasedArtifact) -> Option<std::path::PathBuf> {
        None
    }

    /// Output-role counterpart of [`StageDyn::input_primary_path`].
    fn output_primary_path(&self, _art: &ErasedArtifact) -> Option<std::path::PathBuf> {
        None
    }

    /// Mirror of `rebase_output_paths` but decodes as `S::Input`, and returns
    /// `None` on ANY decode/encode failure. The P2P import path treats a
    /// failed rebase as a HARD error (never run a stage whose input paths
    /// weren't provably re-pointed at peer-local files) — unlike the
    /// local-promote `rebase_output_paths`, which swallows failure because the
    /// promote already happened.
    fn rebase_input_paths(
        &self,
        _art: ErasedArtifact,
        _from: &std::path::Path,
        _to: &std::path::Path,
    ) -> Option<ErasedArtifact> {
        None
    }

    /// Hard-error counterpart of [`StageDyn::rebase_output_paths`] for artifact
    /// restore. Local promotion keeps the historical tolerant method; importing
    /// untrusted or cached bytes must prove every output path was rewritten.
    fn rebase_output_paths_checked(
        &self,
        _art: ErasedArtifact,
        _from: &std::path::Path,
        _to: &std::path::Path,
    ) -> Option<ErasedArtifact> {
        None
    }

    /// Re-walk the on-disk bytes of this stage's INPUT artifact and return its
    /// content address (`Artifact::recompute_content_hash`), NOT the cached
    /// field. `None` = didn't decode as `S::Input`. The P2P import path asserts
    /// this equals the coordinator-signed `input_hash` after transfer.
    fn recompute_input_hash(&self, _art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        None
    }

    /// As `recompute_input_hash` but for the OUTPUT artifact (coordinator-side
    /// verification of a peer's returned result against `expected_output_hash`).
    fn recompute_output_hash(&self, _art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        None
    }
}

fn decode_stage_input<S: Stage>(input: ErasedArtifact) -> Result<S::Input, StageError> {
    input.into_typed::<S::Input>().map_err(|error| match error {
        ErasedDecodeError::Kind { expected, got } => StageError::KindMismatch {
            stage: S::NAME,
            expected,
            got,
        },
        ErasedDecodeError::Schema { expected, got } => StageError::BadInput(format!(
            "input schema for stage '{}' expected v{expected}, got v{got}",
            S::NAME
        )),
        ErasedDecodeError::Arity { expected, got } => StageError::BadInput(format!(
            "merge input for stage '{}' expected {expected} tuple children, got {got}",
            S::NAME
        )),
        ErasedDecodeError::Deserialize(source) => StageError::InputDeserialize {
            stage: S::NAME,
            source,
        },
    })
}

fn decode_stage_args<S: Stage>(args: serde_json::Value) -> Result<S::Args, StageError> {
    // An erased node with no `args` carries JSON `null`, which an all-defaults
    // struct does not accept (it wants `{}`), while a unit `Args` wants `null`
    // and not `{}`. Try the other empty form before failing, as recipe args
    // already do, so omitting `args` works for either kind of stage.
    let alternate = match &args {
        serde_json::Value::Null => Some(serde_json::json!({})),
        serde_json::Value::Object(map) if map.is_empty() => Some(serde_json::Value::Null),
        _ => None,
    };
    serde_json::from_value(args)
        .or_else(|error| match alternate {
            Some(other) => serde_json::from_value(other).map_err(|_| error),
            None => Err(error),
        })
        .map_err(|source| StageError::ArgsDeserialize {
            stage: S::NAME,
            source,
        })
}

fn encode_stage_output<S: Stage>(output: &S::Output) -> Result<ErasedArtifact, StageError> {
    ErasedArtifact::from_typed(output).map_err(|error| match error {
        ErasedEncodeError::Serialize(source) => StageError::OutputSerialize {
            stage: S::NAME,
            source,
        },
    })
}

#[async_trait]
impl<S: Stage> StageDyn for S {
    fn name(&self) -> &'static str {
        S::NAME
    }
    fn schema(&self) -> u32 {
        S::SCHEMA
    }
    fn deterministic(&self) -> bool {
        S::DETERMINISTIC
    }
    fn execution_boundary(&self) -> StageExecutionBoundary {
        S::EXECUTION_BOUNDARY
    }
    fn speculation_safe(&self) -> bool {
        S::SPECULATION_SAFE
    }
    fn pipeline_output_safe(&self) -> bool {
        S::PIPELINE_OUTPUT_SAFE
    }
    fn pipeline_input_safe(&self) -> bool {
        S::PIPELINE_INPUT_SAFE
    }
    fn pipeline_manifest_erased(
        &self,
        input: &ErasedArtifact,
        args: &serde_json::Value,
    ) -> Result<Option<PipelineManifest>, StageError> {
        let typed_input = decode_stage_input::<S>(input.clone())?;
        let typed_args = decode_stage_args::<S>(args.clone())?;
        Ok(Stage::pipeline_manifest(self, &typed_input, &typed_args))
    }
    fn is_advisory(&self) -> bool {
        S::ADVISORY
    }
    fn resources(&self) -> &'static [Resource] {
        S::RESOURCES
    }
    fn memory_gib(&self) -> u32 {
        S::MEMORY_GIB
    }
    fn cpu_cores(&self) -> u32 {
        S::CPU_CORES
    }
    fn memory_gib_for(&self, args: &serde_json::Value) -> u32 {
        // Deserialize to typed Args and delegate; a bad-args value (shouldn't
        // happen post-preflight) falls back to the const reservation.
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::memory_gib_for(self, &typed),
            Err(_) => S::MEMORY_GIB,
        }
    }
    fn training_io_sync_base_bytes(
        &self,
        args: &serde_json::Value,
        hints: crate::framework::async_io::TrainingIoHints,
    ) -> u64 {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::training_io_sync_base_bytes(self, &typed, hints),
            Err(error) => {
                tracing::warn!(
                    "training_io_sync_base_bytes: args for stage '{}' did not deserialize ({error}); \
                     retaining the historical whole-GiB base",
                    S::NAME
                );
                u64::from(S::MEMORY_GIB) * crate::broker::footprint::GIB
            }
        }
    }
    fn training_io_candidates(
        &self,
        args: &serde_json::Value,
        hints: crate::framework::async_io::TrainingIoHints,
    ) -> Vec<crate::framework::async_io::TrainingIoCandidate> {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::training_io_candidates(self, &typed, hints),
            Err(error) => {
                tracing::warn!(
                    "training_io_candidates: args for stage '{}' did not deserialize ({error}); \
                     retaining legacy inline behavior",
                    S::NAME
                );
                Vec::new()
            }
        }
    }
    fn gpu_permits(&self, args: &serde_json::Value) -> u32 {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::gpu_permits(self, &typed),
            Err(e) => {
                // Shouldn't happen post-preflight; if it does, fall back to a
                // single GPU (safe — never over-allocates) but WARN so a DDP
                // stage that silently degraded to 1 GPU is visible.
                tracing::warn!(
                    "gpu_permits: args for stage '{}' didn't deserialize ({e}); \
                     defaulting to 1 GPU (DDP would be silently degraded)",
                    S::NAME
                );
                1
            }
        }
    }
    fn gpu_request(&self, args: &serde_json::Value) -> crate::broker::gpu::GpuRequest {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::gpu_request(self, &typed),
            Err(_) => crate::broker::gpu::GpuRequest::default(),
        }
    }
    fn resource_envelope(
        &self,
        args: &serde_json::Value,
    ) -> blut_types::envelope::ResourceEnvelope {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::resource_envelope(self, &typed),
            // Mirror the components' own parse-error fallbacks (1 GiB + default
            // whole-device ask) — conservative-small, and the typed path is the
            // one the executor actually reaches for well-formed nodes.
            Err(_) => blut_types::envelope::ResourceEnvelope::from_parts(
                1,
                crate::broker::gpu::GpuRequest::default(),
            ),
        }
    }
    fn retry(&self) -> crate::framework::retry::RetryPolicy {
        S::RETRY
    }
    fn timeout(&self) -> crate::framework::retry::StageTimeout {
        S::TIMEOUT
    }
    fn input_kind(&self) -> &'static str {
        <S::Input as Artifact>::KIND
    }
    fn output_kind(&self) -> &'static str {
        <S::Output as Artifact>::KIND
    }
    fn input_schema(&self) -> u32 {
        <S::Input as Artifact>::SCHEMA
    }
    fn output_schema(&self) -> u32 {
        <S::Output as Artifact>::SCHEMA
    }
    fn output_element_kind(&self) -> Option<&'static str> {
        <S::Output as Artifact>::ELEMENT_KIND
    }
    fn input_inline(&self) -> bool {
        <S::Input as Artifact>::INLINE
    }
    fn output_inline(&self) -> bool {
        <S::Output as Artifact>::INLINE
    }
    fn input_allows_external_paths(&self) -> bool {
        <S::Input as Artifact>::ALLOW_EXTERNAL_PATHS
    }
    fn output_allows_external_paths(&self) -> bool {
        <S::Output as Artifact>::ALLOW_EXTERNAL_PATHS
    }
    fn input_hashes_contents(&self) -> bool {
        <S::Input as Artifact>::HASH_CONTENTS
    }
    fn output_hashes_contents(&self) -> bool {
        <S::Output as Artifact>::HASH_CONTENTS
    }
    fn input_portable_identity(&self, art: &ErasedArtifact) -> Option<Vec<u8>> {
        portable_identity_typed::<S::Input>(art)
    }
    fn output_portable_identity(&self, art: &ErasedArtifact) -> Option<Vec<u8>> {
        portable_identity_typed::<S::Output>(art)
    }
    fn check_args(&self, args: &serde_json::Value) -> Result<(), StageError> {
        crate::recipes::recipe::validate_args_against_schema(S::NAME, &self.args_schema(), args)
            .map_err(|error| {
                let message = match error {
                    crate::framework::RecipeError::InvalidArgs { message, .. } => message,
                    other => other.to_string(),
                };
                StageError::ArgsDeserialize {
                    stage: S::NAME,
                    source: <serde_json::Error as serde::de::Error>::custom(message),
                }
            })?;
        decode_stage_args::<S>(args.clone()).map(|_| ())
    }
    fn args_schema(&self) -> serde_json::Value {
        // schemars 0.8: schema_for! is a proc macro requiring a
        // type literal, so we go through `gen.subschema_for`
        // instead.
        let mut schema_gen = schemars::r#gen::SchemaGenerator::default();
        let schema = schema_gen.subschema_for::<S::Args>();
        let mut value =
            serde_json::to_value(schema).expect("schemars-derived JsonSchema must serialize");
        // `subschema_for` returns `{"$ref": "#/definitions/Args"}` and parks
        // the actual definition INSIDE the generator. Dropping the generator
        // here — as this did — shipped a reference to a definitions map that
        // was never emitted, so every consumer resolved it to nothing and saw
        // a stage with no arguments. Carry the definitions across with it.
        let definitions = schema_gen.take_definitions();
        if !definitions.is_empty()
            && let Some(object) = value.as_object_mut()
        {
            object.insert(
                "definitions".to_string(),
                serde_json::to_value(definitions).expect("schemars definitions must serialize"),
            );
        }
        value
    }

    fn output_content_hash(&self, art: &ErasedArtifact) -> Option<ContentHash> {
        // Decode the erased payload back to the concrete output type
        // and ask IT for its content address. This is the FW-1 fix:
        // `Artifact::content_hash()` hashes the on-disk content (file
        // bytes / merkle of a dir), NOT the bincode handle that
        // carries an absolute `path` + machine-specific metadata.
        //
        // `into_typed` enforces kind + schema match; a tuple/merge
        // artifact (kind `"tuple<N>"`) deliberately won't match a
        // single-output stage's `Output::KIND` and yields `None` —
        // the executor synthesizes the tuple hash itself.
        art.clone()
            .into_typed::<S::Output>()
            .ok()
            .map(|typed| typed.content_hash())
    }

    fn input_content_hash(&self, art: &ErasedArtifact) -> Option<ContentHash> {
        art.clone()
            .into_typed::<S::Input>()
            .ok()
            .map(|typed| typed.content_hash())
    }

    fn rebase_output_paths(
        &self,
        art: ErasedArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> ErasedArtifact {
        // Decode to the typed output, project to JSON, rewrite any
        // string whose value begins with the `from` directory prefix
        // so it instead lives under `to`, then re-encode. Generic:
        // works for `path`, `train_path`, `eval_path`, … without any
        // per-artifact code. On any failure we return the artifact
        // unchanged — the directory promote already happened; only
        // the embedded path hint would point at the (now-renamed)
        // tmp dir, which is a soft degradation, never data loss.
        let typed: S::Output = match art.clone().into_typed::<S::Output>() {
            Ok(t) => t,
            Err(_) => return art,
        };
        let mut value = match serde_json::to_value(&typed) {
            Ok(v) => v,
            Err(_) => return art,
        };
        let from_str = from.to_string_lossy();
        let to_str = to.to_string_lossy();
        rebase_path_strings(&mut value, from_str.as_ref(), to_str.as_ref());
        let rebased: S::Output = match serde_json::from_value(value) {
            Ok(t) => t,
            Err(_) => return art,
        };
        ErasedArtifact::from_typed(&rebased).unwrap_or(art)
    }

    async fn run_erased(
        &self,
        ctx: &StageContext,
        input: ErasedArtifact,
        args: serde_json::Value,
    ) -> Result<ErasedArtifact, StageError> {
        // 1. Decode input → typed S::Input. KindMismatch /
        //    InputDeserialize translate the ErasedDecodeError
        //    into the StageError variants the executor expects.
        let typed_input = decode_stage_input::<S>(input)?;

        // 2. Decode args. Args validation is the stage's own
        //    concern beyond serde — we just deserialize. Distinct
        //    error variant from input deserialization so log
        //    readers can disambiguate "bad recipe args" from "bad
        //    upstream artifact".
        let typed_args = decode_stage_args::<S>(args)?;

        // 3. Call the typed run. This is where the stage actually
        //    does work.
        let output: S::Output = self.run(ctx, typed_input, &typed_args).await?;

        // 4. Re-encode output for the next erased edge.
        encode_stage_output::<S>(&output)
    }

    fn supports_in_process_handoff(&self) -> bool {
        true
    }

    async fn run_in_process(
        &self,
        ctx: &StageContext,
        erased_input: ErasedArtifact,
        in_process_input: Option<InProcessArtifact>,
        args: serde_json::Value,
    ) -> Result<(ErasedArtifact, InProcessArtifact), StageError> {
        let typed_input = match in_process_input {
            Some(value) => match value.into_typed::<S::Input>() {
                Ok(typed) => typed,
                // A mismatched box is an executor-internal fast-path miss, not
                // a user-visible semantic change. Decode the canonical erased
                // input and let its established typed error win if malformed.
                Err(_) => decode_stage_input::<S>(erased_input)?,
            },
            None => decode_stage_input::<S>(erased_input)?,
        };
        let typed_args = decode_stage_args::<S>(args)?;
        let output: S::Output = self.run(ctx, typed_input, &typed_args).await?;
        let erased = encode_stage_output::<S>(&output)?;
        Ok((erased, InProcessArtifact::new(output)))
    }

    fn promote_in_process_output(
        &self,
        in_process: InProcessArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> Option<(ErasedArtifact, InProcessArtifact, ContentHash)> {
        let typed: S::Output = in_process.into_typed().ok()?;
        let mut value = serde_json::to_value(&typed).ok()?;
        rebase_path_strings(
            &mut value,
            from.to_string_lossy().as_ref(),
            to.to_string_lossy().as_ref(),
        );
        // Match the established erased FW-2 path exactly: every output takes
        // the same JSON projection/reconstruction even when no path changes.
        // The fused win is specifically that the NEXT stage consumes this
        // typed value directly instead of bincode-decoding the envelope.
        let typed = serde_json::from_value::<S::Output>(value).ok()?;
        let content_hash = typed.content_hash();
        let erased = ErasedArtifact::from_typed(&typed).ok()?;
        Some((erased, InProcessArtifact::new(typed), content_hash))
    }

    async fn preflight_erased(&self, args: &serde_json::Value) -> Result<(), StageError> {
        let typed: S::Args = decode_stage_args::<S>(args.clone())?;
        self.preflight(&typed).await
    }

    fn resume_handle_erased(
        &self,
        ctx: &StageContext,
        args: &serde_json::Value,
    ) -> Option<crate::framework::resume::ResumeToken> {
        let typed: S::Args = serde_json::from_value(args.clone()).ok()?;
        self.resume_handle(ctx, &typed)
    }

    fn checkpoint_slot_erased(&self, args: &serde_json::Value) -> bool {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| self.checkpoint_slot(&typed))
            .unwrap_or(false)
    }

    fn preemptible_erased(&self, args: &serde_json::Value) -> bool {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| self.preemptible(&typed))
            .unwrap_or(false)
    }

    fn semantics_erased(&self, args: &serde_json::Value) -> blut_types::semantics::StageSemantics {
        let s = serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| Stage::semantics(self, &typed))
            .unwrap_or_else(|_| blut_types::semantics::StageSemantics::legacy(S::DETERMINISTIC));
        debug_assert_eq!(
            s.determinism == blut_types::semantics::Determinism::Deterministic,
            S::DETERMINISTIC,
            "stage {}: SEMANTICS.determinism disagrees with DETERMINISTIC",
            S::NAME
        );
        s
    }

    fn node_label_erased(&self, args: &serde_json::Value) -> Option<String> {
        let typed = serde_json::from_value::<S::Args>(args.clone()).ok()?;
        Stage::node_label(self, &typed)
    }

    fn resolves_cache_extras(&self) -> bool {
        S::RESOLVES_CACHE_EXTRAS
    }

    fn cache_extras_erased(
        &self,
        args: &serde_json::Value,
    ) -> crate::framework::invocation_identity::NodeCacheExtras {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| Stage::cache_extras(self, &typed))
            .unwrap_or_default()
    }

    fn cacheable_erased(&self, args: &serde_json::Value) -> bool {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| Stage::cacheable(self, &typed))
            .unwrap_or(true)
    }

    fn restore_on_hit_erased(
        &self,
        args: &serde_json::Value,
        artifact: &ErasedArtifact,
        stage_dir: &std::path::Path,
    ) -> Result<(), StageError> {
        match serde_json::from_value::<S::Args>(args.clone()) {
            Ok(typed) => Stage::restore_on_hit(self, &typed, artifact, stage_dir),
            Err(_) => Ok(()),
        }
    }

    fn placement_erased(&self, args: &serde_json::Value) -> StagePlacement {
        serde_json::from_value::<S::Args>(args.clone())
            .map(|typed| Stage::placement(self, &typed))
            .unwrap_or(StagePlacement::LocalOnly)
    }

    fn divergence_check(&self, step: &serde_json::Value) -> bool {
        <S as Stage>::divergence_check(self, step)
    }

    fn code_fingerprint(&self) -> Option<Vec<u8>> {
        <S as Stage>::code_fingerprint(self)
    }

    fn input_backing_under(
        &self,
        art: &ErasedArtifact,
        root: &std::path::Path,
    ) -> Option<Vec<std::path::PathBuf>> {
        backing_under_typed::<S::Input>(art, root)
    }

    fn output_backing_under(
        &self,
        art: &ErasedArtifact,
        root: &std::path::Path,
    ) -> Option<Vec<std::path::PathBuf>> {
        backing_under_typed::<S::Output>(art, root)
    }

    fn input_contains_absolute_paths(&self, art: &ErasedArtifact) -> Option<bool> {
        contains_absolute_paths_typed::<S::Input>(art)
    }

    fn output_contains_absolute_paths(&self, art: &ErasedArtifact) -> Option<bool> {
        contains_absolute_paths_typed::<S::Output>(art)
    }

    fn input_primary_path(&self, art: &ErasedArtifact) -> Option<std::path::PathBuf> {
        primary_path_typed::<S::Input>(art)
    }

    fn output_primary_path(&self, art: &ErasedArtifact) -> Option<std::path::PathBuf> {
        primary_path_typed::<S::Output>(art)
    }

    fn rebase_input_paths(
        &self,
        art: ErasedArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> Option<ErasedArtifact> {
        rebase_typed::<S::Input>(art, from, to)
    }

    fn rebase_output_paths_checked(
        &self,
        art: ErasedArtifact,
        from: &std::path::Path,
        to: &std::path::Path,
    ) -> Option<ErasedArtifact> {
        rebase_typed::<S::Output>(art, from, to)
    }

    fn recompute_input_hash(&self, art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        recompute_typed::<S::Input>(art)
    }

    fn recompute_output_hash(&self, art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
        recompute_typed::<S::Output>(art)
    }
}

/// Collect every absolute path-shaped string in `art` (decoded as `A`) that is
/// `root` or a descendant of it AND exists on disk. The producer writes only
/// under its own stage_dir, so `root` bounds the shippable subtree; paths
/// outside it (shared corpora on `/mnt/...`) are left for the peer to resolve.
/// `None` ⇒ the erased payload didn't decode as `A`.
fn backing_under_typed<A: Artifact>(
    art: &ErasedArtifact,
    root: &std::path::Path,
) -> Option<Vec<std::path::PathBuf>> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    let v = serde_json::to_value(&typed).ok()?;
    let mut out = Vec::new();
    collect_paths_under(&v, root, &mut out);
    Some(out)
}

fn contains_absolute_paths_typed<A: Artifact>(art: &ErasedArtifact) -> Option<bool> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    let value = serde_json::to_value(&typed).ok()?;
    Some(contains_absolute_path_strings(&value))
}

fn primary_path_typed<A: Artifact>(art: &ErasedArtifact) -> Option<std::path::PathBuf> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    Some(typed.primary_path().to_path_buf())
}

fn contains_absolute_path_strings(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::String(value) => crate::framework::artifact::looks_absolute_path(value),
        serde_json::Value::Array(values) => values.iter().any(contains_absolute_path_strings),
        serde_json::Value::Object(values) => values.values().any(contains_absolute_path_strings),
        _ => false,
    }
}

fn portable_identity_typed<A: Artifact>(art: &ErasedArtifact) -> Option<Vec<u8>> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    let value = typed.portable_identity().ok()?;
    serde_json::to_vec(&value).ok()
}

/// Decode `art` as `A`, re-walk its on-disk bytes, return the content address.
fn recompute_typed<A: Artifact>(art: &ErasedArtifact) -> Option<std::io::Result<ContentHash>> {
    let typed: A = art.clone().into_typed::<A>().ok()?;
    Some(typed.recompute_content_hash())
}

/// Decode `art` as `A`, JSON-project, rebase every path-shaped string under
/// `from` to live under `to`, re-encode. `None` on any decode/encode failure —
/// the caller (P2P import) treats that as a hard error.
fn rebase_typed<A: Artifact>(
    art: ErasedArtifact,
    from: &std::path::Path,
    to: &std::path::Path,
) -> Option<ErasedArtifact> {
    let typed: A = art.into_typed::<A>().ok()?;
    let mut v = serde_json::to_value(&typed).ok()?;
    rebase_path_strings(&mut v, &from.to_string_lossy(), &to.to_string_lossy());
    let rebased: A = serde_json::from_value(v).ok()?;
    ErasedArtifact::from_typed(&rebased).ok()
}

/// Recurse a JSON value collecting every existing path under `root`. Relative
/// paths resolve against `root`; absolute paths must already be descendants.
fn collect_paths_under(
    value: &serde_json::Value,
    root: &std::path::Path,
    out: &mut Vec<std::path::PathBuf>,
) {
    use serde_json::Value;
    match value {
        Value::String(s) => {
            // `starts_with` is component-wise and already true when `p == root`
            // (and, unlike a raw string prefix, won't match `/a/bc` against
            // `/a/b`). NOTE (TOCTOU): `exists()` here is advisory — the bundle
            // layer (C1b) re-hashes every file at ship time, so a file that
            // vanishes between discovery and packing fails there, not silently.
            let declared = std::path::Path::new(s);
            let candidate = if declared.is_absolute() {
                declared.to_path_buf()
            } else {
                root.join(declared)
            };
            if candidate.starts_with(root) && candidate.exists() {
                out.push(candidate);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_paths_under(item, root, out);
            }
        }
        Value::Object(map) => {
            for (_k, v) in map.iter() {
                collect_paths_under(v, root, out);
            }
        }
        _ => {}
    }
}

/// Recursively rewrite any JSON string that begins with the `from`
/// directory prefix so it instead begins with `to`. Matches either
/// the exact prefix (the dir itself) or `from` followed by the
/// platform path separator (a child path) — so `/a/b` does NOT
/// accidentally rewrite `/a/bc`. Used by `rebase_output_paths` to
/// re-point an artifact's embedded absolute paths after the executor
/// promotes the stage's tmp working dir to its final `stage_dir`.
fn rebase_path_strings(value: &mut serde_json::Value, from: &str, to: &str) {
    use serde_json::Value;
    match value {
        Value::String(s) => {
            if s == from {
                *s = to.to_string();
            } else {
                let sep = std::path::MAIN_SEPARATOR;
                let with_sep = format!("{from}{sep}");
                if let Some(rest) = s.strip_prefix(&with_sep) {
                    *s = format!("{to}{sep}{rest}");
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                rebase_path_strings(item, from, to);
            }
        }
        Value::Object(map) => {
            for value in map.values_mut() {
                rebase_path_strings(value, from, to);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::artifact::{ContentHash, ListOf};
    use serde::{Deserialize, Serialize};
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // ── A toy artifact + a toy stage to exercise erased dispatch ──

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Words {
        text: String,
    }

    impl Artifact for Words {
        const KIND: &'static str = "test.words";
        const SCHEMA: u32 = 1;
        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(self.text.as_bytes())
        }
        fn primary_path(&self) -> &Path {
            Path::new(".")
        }
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Count {
        n: usize,
    }

    impl Artifact for Count {
        const KIND: &'static str = "test.count";
        const SCHEMA: u32 = 1;
        const PIPELINE_STANDARD_ENCODING: bool = true;
        fn pipeline_storage_is_stable(&self, _producer_stage_dir: &Path) -> bool {
            true
        }
        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(&self.n.to_le_bytes())
        }
        fn primary_path(&self) -> &Path {
            Path::new(".")
        }
    }

    #[derive(Clone, Debug, Deserialize)]
    struct FailsSerialize;

    impl Serialize for FailsSerialize {
        fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
        where
            S: serde::Serializer,
        {
            Err(serde::ser::Error::custom(
                "intentional pipeline test failure",
            ))
        }
    }

    impl Artifact for FailsSerialize {
        const KIND: &'static str = "test.fails_serialize";
        const SCHEMA: u32 = 1;
        const PIPELINE_STANDARD_ENCODING: bool = true;

        fn pipeline_storage_is_stable(&self, _producer_stage_dir: &Path) -> bool {
            true
        }

        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(b"never reached")
        }

        fn primary_path(&self) -> &Path {
            Path::new(".")
        }
    }

    static OVERSIZED_ENCODE_CALLS: AtomicUsize = AtomicUsize::new(0);
    static CUSTOM_ENCODE_CALLS: AtomicUsize = AtomicUsize::new(0);

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct OversizedEncodeProbe {
        bytes: Vec<u8>,
    }

    impl Artifact for OversizedEncodeProbe {
        const KIND: &'static str = "test.oversized_encode_probe";
        const SCHEMA: u32 = 1;
        const PIPELINE_STANDARD_ENCODING: bool = true;

        fn pipeline_storage_is_stable(&self, _producer_stage_dir: &Path) -> bool {
            true
        }

        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(&self.bytes)
        }

        fn primary_path(&self) -> &Path {
            Path::new(".")
        }

        fn encode_erased(&self) -> Result<ErasedArtifact, ErasedEncodeError> {
            OVERSIZED_ENCODE_CALLS.fetch_add(1, Ordering::SeqCst);
            Ok(ErasedArtifact {
                kind: Self::KIND.into(),
                schema: Self::SCHEMA,
                payload: self.bytes.clone(),
            })
        }
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct CustomEncodeBomb {
        marker: u8,
    }

    impl Artifact for CustomEncodeBomb {
        const KIND: &'static str = "test.custom_encode_bomb";
        const SCHEMA: u32 = 1;
        const PIPELINE_STANDARD_ENCODING: bool = true;

        fn pipeline_storage_is_stable(&self, _producer_stage_dir: &Path) -> bool {
            true
        }

        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(&[self.marker])
        }

        fn primary_path(&self) -> &Path {
            Path::new(".")
        }

        fn encode_erased(&self) -> Result<ErasedArtifact, ErasedEncodeError> {
            CUSTOM_ENCODE_CALLS.fetch_add(1, Ordering::SeqCst);
            Ok(ErasedArtifact {
                kind: Self::KIND.into(),
                schema: Self::SCHEMA,
                payload: vec![self.marker; 1024 * 1024],
            })
        }
    }

    /// Counts words. The minimal complete stage.
    struct WordCount;

    #[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
    struct WordCountArgs {
        delimiter: String,
    }

    #[async_trait]
    impl Stage for WordCount {
        const NAME: &'static str = "word_count";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = Words;
        type Output = Count;
        type Args = WordCountArgs;

        async fn run(
            &self,
            _ctx: &StageContext,
            input: Self::Input,
            args: &Self::Args,
        ) -> Result<Self::Output, StageError> {
            let n = input.text.split(args.delimiter.as_str()).count();
            Ok(Count { n })
        }
    }

    /// Pipeline-certified list producer used to prove the typed/erased
    /// manifest seam without changing the minimal default stage above.
    struct PipelineWordLengths;

    #[async_trait]
    impl Stage for PipelineWordLengths {
        const NAME: &'static str = "pipeline_word_lengths";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        const PIPELINE_OUTPUT_SAFE: bool = true;
        type Input = Words;
        type Output = ListOf<Count>;
        type Args = WordCountArgs;

        fn pipeline_manifest(
            &self,
            input: &Self::Input,
            args: &Self::Args,
        ) -> Option<PipelineManifest> {
            Some(PipelineManifest::new(
                input
                    .text
                    .split(args.delimiter.as_str())
                    .map(|word| Count { n: word.len() }.content_hash())
                    .collect(),
            ))
        }

        async fn run(
            &self,
            _ctx: &StageContext,
            input: Self::Input,
            args: &Self::Args,
        ) -> Result<Self::Output, StageError> {
            Ok(ListOf(
                input
                    .text
                    .split(args.delimiter.as_str())
                    .map(|word| Count { n: word.len() })
                    .collect(),
            ))
        }
    }

    /// A stage context whose job directory is a temporary directory removed
    /// when the test drops it. It used to leak the directory
    /// (`mem::forget`), one per test per run.
    struct TestCtx {
        ctx: StageContext,
        _dir: tempfile::TempDir,
    }

    impl std::ops::Deref for TestCtx {
        type Target = StageContext;
        fn deref(&self) -> &StageContext {
            &self.ctx
        }
    }

    impl std::ops::DerefMut for TestCtx {
        fn deref_mut(&mut self) -> &mut StageContext {
            &mut self.ctx
        }
    }

    fn ctx() -> TestCtx {
        let dir = tempfile::tempdir().unwrap();
        let job = dir.path().to_path_buf();
        let stage = job.join("stages/0-word_count");
        TestCtx {
            ctx: StageContext::for_test(job, stage),
            _dir: dir,
        }
    }

    // ── ErasedArtifact round trip ─────────────────────────────────

    #[test]
    fn erased_round_trip_preserves_kind_and_schema() {
        let w = Words {
            text: "a b c".into(),
        };
        let e = ErasedArtifact::from_typed(&w).unwrap();
        assert_eq!(e.kind, "test.words");
        assert_eq!(e.schema, 1);
        let back: Words = e.into_typed().unwrap();
        assert_eq!(back.text, "a b c");
    }

    #[test]
    fn erased_into_typed_kind_mismatch_errors() {
        let w = Words { text: "x".into() };
        let e = ErasedArtifact::from_typed(&w).unwrap();
        // Try to decode as Count.
        let r: Result<Count, _> = e.into_typed();
        match r {
            Err(ErasedDecodeError::Kind { expected, got }) => {
                assert_eq!(expected, "test.count");
                assert_eq!(got, "test.words");
            }
            other => panic!("wrong variant: {:?}", other.err()),
        }
    }

    #[test]
    fn erased_into_typed_schema_mismatch_errors() {
        // Hand-craft an ErasedArtifact with mismatched schema. The
        // payload bytes are still valid bincode of Words; the schema
        // check fires before deserialize.
        let payload = bincode::serialize(&Words { text: "x".into() }).unwrap();
        let e = ErasedArtifact {
            kind: "test.words".into(),
            schema: 99,
            payload,
        };
        let r: Result<Words, _> = e.into_typed();
        assert!(matches!(
            r,
            Err(ErasedDecodeError::Schema {
                expected: 1,
                got: 99
            })
        ));
    }

    // ── Stage typed contract ─────────────────────────────────────

    #[tokio::test]
    async fn typed_stage_run_returns_output() {
        let ctx = ctx();
        let s = WordCount;
        let out = s
            .run(
                &ctx,
                Words {
                    text: "a b c".into(),
                },
                &WordCountArgs {
                    delimiter: " ".into(),
                },
            )
            .await
            .unwrap();
        assert_eq!(out.n, 3);
    }

    // ── Erased dispatch through StageDyn ─────────────────────────

    #[tokio::test]
    async fn erased_dispatch_round_trip_via_stagedyn() {
        let ctx = ctx();
        let s: Box<dyn StageDyn> = Box::new(WordCount);

        let input = ErasedArtifact::from_typed(&Words {
            text: "alpha,beta,gamma".into(),
        })
        .unwrap();
        let args = serde_json::json!({"delimiter": ","});

        let output = s.run_erased(&ctx, input, args).await.unwrap();
        assert_eq!(output.kind, "test.count");
        assert_eq!(output.schema, 1);
        let count: Count = output.into_typed().unwrap();
        assert_eq!(count.n, 3);
    }

    #[tokio::test]
    async fn erased_dispatch_kind_mismatch_returns_kind_error() {
        let ctx = ctx();
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        let wrong = ErasedArtifact::from_typed(&Count { n: 5 }).unwrap();
        let r = s
            .run_erased(&ctx, wrong, serde_json::json!({"delimiter": " "}))
            .await;
        match r {
            Err(StageError::KindMismatch {
                stage,
                expected,
                got,
            }) => {
                assert_eq!(stage, "word_count");
                assert_eq!(expected, "test.words");
                assert_eq!(got, "test.count");
            }
            other => panic!("wrong variant: {:?}", other.err()),
        }
    }

    #[tokio::test]
    async fn erased_dispatch_bad_args_returns_args_deserialize() {
        let ctx = ctx();
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        let input = ErasedArtifact::from_typed(&Words { text: "x".into() }).unwrap();
        // Args expects a `delimiter` String — pass an int. Must
        // surface as ArgsDeserialize, NOT InputDeserialize, so log
        // readers can tell "bad recipe args" from "bad upstream
        // artifact".
        let bad_args = serde_json::json!({"delimiter": 42});
        let r = s.run_erased(&ctx, input, bad_args).await;
        match r {
            Err(StageError::ArgsDeserialize { stage, .. }) => {
                assert_eq!(stage, "word_count");
            }
            other => panic!("wrong variant: {:?}", other.err()),
        }
    }

    #[tokio::test]
    async fn erased_dispatch_bad_input_returns_input_deserialize() {
        let ctx = ctx();
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        // Hand-craft an input whose kind matches but whose payload
        // doesn't deserialize as Words (garbage bytes).
        let bad_input = ErasedArtifact {
            kind: "test.words".into(),
            schema: 1,
            payload: vec![0xFF, 0xFF, 0xFF, 0xFF],
        };
        let good_args = serde_json::json!({"delimiter": " "});
        let r = s.run_erased(&ctx, bad_input, good_args).await;
        match r {
            Err(StageError::InputDeserialize { stage, .. }) => {
                assert_eq!(stage, "word_count");
            }
            other => panic!("wrong variant: {:?}", other.err()),
        }
    }

    // ── P7/P6 defaulted hooks: a non-overriding stage gets the defaults ──

    #[tokio::test]
    async fn default_stage_hooks_are_inert() {
        let ctx = ctx();
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        // preflight defaults to Ok(()).
        assert!(
            s.preflight_erased(&serde_json::json!({"delimiter": " "}))
                .await
                .is_ok(),
            "default preflight is Ok"
        );
        // resume_handle defaults to None (not resumable).
        assert!(
            s.resume_handle_erased(&ctx, &serde_json::json!({"delimiter": " "}))
                .is_none(),
            "default resume_handle is None"
        );
        // divergence_check defaults to false (KillOnNaN still independently scans).
        assert!(
            !s.divergence_check(&serde_json::json!({"loss": 0.4})),
            "default divergence_check is false"
        );
    }

    #[tokio::test]
    async fn preflight_erased_surfaces_bad_args() {
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        // delimiter must be a String; an int fails the args-deserialize → a
        // preflight failure (the recipe gave the stage args it can't parse).
        let r = s
            .preflight_erased(&serde_json::json!({"delimiter": 42}))
            .await;
        assert!(
            matches!(r, Err(StageError::ArgsDeserialize { stage, .. }) if stage == "word_count")
        );
    }

    /// A stage whose args all have defaults: the shape most cookbook stages
    /// use, and the one where a typo'd key used to vanish without a trace.
    struct DefaultedWordCount;

    #[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
    #[serde(default)]
    struct DefaultedArgs {
        delimiter: String,
    }

    #[async_trait]
    impl Stage for DefaultedWordCount {
        const NAME: &'static str = "defaulted_word_count";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = Words;
        type Output = Count;
        type Args = DefaultedArgs;

        async fn run(
            &self,
            _ctx: &StageContext,
            input: Self::Input,
            _args: &Self::Args,
        ) -> Result<Self::Output, StageError> {
            Ok(Count {
                n: input.text.len(),
            })
        }
    }

    #[test]
    fn check_args_refuses_unknown_keys_and_bad_types_before_anything_runs() {
        let s: Box<dyn StageDyn> = Box::new(DefaultedWordCount);
        let err = s
            .check_args(&serde_json::json!({"delimitor": " "}))
            .expect_err("a typo'd key must not be dropped");
        assert!(err.to_string().contains("'delimitor'"), "{err}");
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        assert!(matches!(
            s.check_args(&serde_json::json!({"delimiter": 42})),
            Err(StageError::ArgsDeserialize { stage, .. }) if stage == "word_count"
        ));
        assert!(s.check_args(&serde_json::json!({"delimiter": " "})).is_ok());
    }

    /// A `.toml`/`.json` node that omits `args` carries `null`; an
    /// all-defaults args struct used to fail on it at run time.
    #[tokio::test]
    async fn omitted_args_decode_for_an_all_defaults_stage() {
        let s: Box<dyn StageDyn> = Box::new(DefaultedWordCount);
        assert!(s.check_args(&serde_json::Value::Null).is_ok());
        assert!(s.preflight_erased(&serde_json::Value::Null).await.is_ok());
        // A stage with a required field still refuses `null`.
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        assert!(s.check_args(&serde_json::Value::Null).is_err());
    }

    #[tokio::test]
    async fn resume_handle_erased_bad_args_is_none_not_error() {
        let ctx = ctx();
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        // Unparseable args ⇒ None (can't determine a resume point) — never
        // blocks; the run just starts fresh.
        assert!(
            s.resume_handle_erased(&ctx, &serde_json::json!({"delimiter": 42}))
                .is_none()
        );
    }

    // ── Constants accessible through StageDyn ────────────────────

    #[test]
    fn stagedyn_exposes_constants() {
        let s: Box<dyn StageDyn> = Box::new(WordCount);
        assert_eq!(s.name(), "word_count");
        assert_eq!(s.schema(), 1);
        assert_eq!(s.resources(), &[Resource::Cpu]);
        assert_eq!(s.execution_boundary(), StageExecutionBoundary::Opaque);
        assert!(!s.pipeline_output_safe());
        assert!(!s.pipeline_input_safe());
        assert_eq!(s.input_kind(), "test.words");
        assert_eq!(s.output_kind(), "test.count");
        // `args_schema` must be RESOLVABLE, not merely non-null. Asserting
        // only `!= Null` is what let a dangling `$ref` — a reference into a
        // definitions map that was never emitted — pass for as long as it did,
        // while every consumer resolved it to a stage with no arguments.
        let schema = s.args_schema();
        assert!(
            schema != serde_json::Value::Null,
            "args_schema unexpectedly null"
        );
        if let Some(reference) = schema.get("$ref").and_then(|r| r.as_str()) {
            let key = reference
                .strip_prefix("#/definitions/")
                .unwrap_or_else(|| panic!("unexpected $ref form {reference}"));
            let target = schema
                .get("definitions")
                .and_then(|d| d.get(key))
                .unwrap_or_else(|| {
                    panic!(
                        "args_schema $ref '{reference}' has no definition; consumers see no args"
                    )
                });
            assert!(
                target.get("properties").is_some(),
                "resolved args schema carries no properties"
            );
        }
    }

    #[test]
    fn stagedyn_decodes_the_typed_pipeline_manifest() {
        let stage: Box<dyn StageDyn> = Box::new(PipelineWordLengths);
        let input = ErasedArtifact::from_typed(&Words {
            text: "a,three".into(),
        })
        .unwrap();
        let args = serde_json::json!({"delimiter": ","});

        assert!(stage.pipeline_output_safe());
        let manifest = stage
            .pipeline_manifest_erased(&input, &args)
            .unwrap()
            .expect("certified producer declares a manifest");
        assert_eq!(
            manifest.element_hashes,
            vec![Count { n: 1 }.content_hash(), Count { n: 5 }.content_hash()]
        );
    }

    #[test]
    fn default_pipeline_manifest_is_inert() {
        let stage: Box<dyn StageDyn> = Box::new(WordCount);
        let input = ErasedArtifact::from_typed(&Words { text: "a b".into() }).unwrap();
        let args = serde_json::json!({"delimiter": " "});

        assert!(!stage.pipeline_output_safe());
        assert_eq!(stage.pipeline_manifest_erased(&input, &args).unwrap(), None);
    }

    #[tokio::test]
    async fn pipeline_slot_is_held_across_queued_and_running_states() {
        let first = Count { n: 7 };
        let envelope = ErasedArtifact::from_typed(&first).unwrap();
        let max_item_bytes = u64::try_from(bincode::serialize(&envelope).unwrap().len()).unwrap();
        let (emitter, mut receiver) =
            pipeline_channel(1, max_item_bytes, Count::KIND, "pipeline_word_lengths");
        let mut ctx = ctx();
        ctx.pipeline_emitter = Some(emitter);

        assert!(ctx.pipeline_enabled());
        assert!(ctx.emit_pipeline_item(4, &first).await.unwrap());
        let running = receiver.recv().await.expect("first emission");
        assert_eq!(running.index, 4);
        assert_eq!(running.artifact.kind, Count::KIND);
        assert_eq!(running.content_hash, first.content_hash());

        let blocked = tokio::time::timeout(
            std::time::Duration::from_millis(20),
            ctx.emit_pipeline_item(5, &Count { n: 8 }),
        )
        .await;
        assert!(
            blocked.is_err(),
            "running item must continue holding its slot"
        );

        drop(running);
        assert!(ctx.emit_pipeline_item(5, &Count { n: 8 }).await.unwrap());
        assert_eq!(receiver.recv().await.expect("second emission").index, 5);
    }

    #[tokio::test]
    async fn pipeline_slot_wait_honors_stage_cancellation() {
        let item = Count { n: 7 };
        let envelope = ErasedArtifact::from_typed(&item).unwrap();
        let max_item_bytes = u64::try_from(bincode::serialize(&envelope).unwrap().len()).unwrap();
        let (emitter, mut receiver) =
            pipeline_channel(1, max_item_bytes, Count::KIND, "pipeline_word_lengths");
        let mut ctx = ctx();
        ctx.pipeline_emitter = Some(emitter);
        assert!(ctx.emit_pipeline_item(0, &item).await.unwrap());
        let running = receiver.recv().await.expect("slot-holding emission");

        let cancel = ctx.cancel.clone();
        let cancel_task = tokio::spawn(async move {
            tokio::task::yield_now().await;
            cancel.cancel();
        });
        assert!(matches!(
            ctx.emit_pipeline_item(1, &item).await,
            Err(StageError::Cancelled)
        ));
        cancel_task.await.unwrap();
        drop(running);
    }

    #[tokio::test]
    async fn pipeline_declines_absent_closed_wrong_kind_and_oversize_lanes() {
        let mut ctx = ctx();
        let item = Count { n: 11 };
        assert!(!ctx.pipeline_enabled());
        assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());

        let envelope = ErasedArtifact::from_typed(&item).unwrap();
        let exact = u64::try_from(bincode::serialize(&envelope).unwrap().len()).unwrap();
        let (emitter, mut receiver) =
            pipeline_channel(1, exact, Count::KIND, "pipeline_word_lengths");
        ctx.pipeline_emitter = Some(emitter);
        assert!(
            !ctx.emit_pipeline_item(
                0,
                &Words {
                    text: "wrong".into()
                }
            )
            .await
            .unwrap()
        );
        assert!(ctx.emit_pipeline_item(0, &item).await.unwrap());
        drop(receiver.recv().await.expect("exact-size emission"));

        let (emitter, receiver) =
            pipeline_channel(1, exact - 1, Count::KIND, "pipeline_word_lengths");
        ctx.pipeline_emitter = Some(emitter);
        assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());

        drop(receiver);
        assert!(!ctx.pipeline_enabled());
        assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());
    }

    #[tokio::test]
    async fn pipeline_propagates_artifact_serialization_errors() {
        let (emitter, _receiver) =
            pipeline_channel(1, 4096, FailsSerialize::KIND, "pipeline_word_lengths");
        let mut ctx = ctx();
        ctx.pipeline_emitter = Some(emitter);

        assert!(matches!(
            ctx.emit_pipeline_item(0, &FailsSerialize).await,
            Err(StageError::OutputSerialize {
                stage: "pipeline_word_lengths",
                ..
            })
        ));
    }

    #[tokio::test]
    async fn pipeline_bounded_encoder_refuses_oversize_before_allocation() {
        OVERSIZED_ENCODE_CALLS.store(0, Ordering::SeqCst);
        let (emitter, _receiver) =
            pipeline_channel(1, 16, OversizedEncodeProbe::KIND, "pipeline_word_lengths");
        let mut ctx = ctx();
        ctx.pipeline_emitter = Some(emitter);
        let item = OversizedEncodeProbe {
            bytes: vec![7; 4096],
        };

        assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());
        assert_eq!(
            OVERSIZED_ENCODE_CALLS.load(Ordering::SeqCst),
            0,
            "the engine must reject a normal oversized payload before encode_erased allocates"
        );
    }

    #[tokio::test]
    async fn pipeline_bounded_encoder_bypasses_unbounded_custom_hook() {
        CUSTOM_ENCODE_CALLS.store(0, Ordering::SeqCst);
        let item = CustomEncodeBomb { marker: 7 };
        let standard = ErasedArtifact {
            kind: CustomEncodeBomb::KIND.into(),
            schema: CustomEncodeBomb::SCHEMA,
            payload: bincode::serialize(&item).unwrap(),
        };
        let exact = bincode::serialized_size(&standard).unwrap();
        let (emitter, mut receiver) =
            pipeline_channel(1, exact, CustomEncodeBomb::KIND, "pipeline_word_lengths");
        let mut ctx = ctx();
        ctx.pipeline_emitter = Some(emitter);

        assert!(ctx.emit_pipeline_item(0, &item).await.unwrap());
        let emitted = receiver.recv().await.expect("bounded standard envelope");
        assert_eq!(emitted.artifact.payload, standard.payload);
        assert_eq!(
            CUSTOM_ENCODE_CALLS.load(Ordering::SeqCst),
            0,
            "pipeline emission must never invoke an unbounded custom encoder"
        );
    }

    #[tokio::test]
    async fn pipeline_declines_producer_attempt_local_file_handles() {
        let mut ctx = ctx();
        let item = PathyOut {
            content: 9,
            path: ctx.stage_dir.join("chunk.bin"),
        };
        let (emitter, mut receiver) =
            pipeline_channel(1, u64::MAX, PathyOut::KIND, "pipeline_word_lengths");
        ctx.pipeline_emitter = Some(emitter);

        assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());
        assert!(receiver.try_recv().is_err());
    }

    #[tokio::test]
    async fn pipeline_declines_uncertified_composite_with_hidden_local_backing() {
        let mut ctx = ctx();
        let item = CompositePathOut {
            primary: std::path::PathBuf::from("/stable/shared/chunk.bin"),
            secondary: ctx.stage_dir.join("hidden-index.bin"),
        };
        let (emitter, mut receiver) =
            pipeline_channel(1, u64::MAX, CompositePathOut::KIND, "pipeline_word_lengths");
        ctx.pipeline_emitter = Some(emitter);

        assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());
        assert!(receiver.try_recv().is_err());
    }

    // ── StageContext constructible for tests ─────────────────────

    #[tokio::test]
    async fn context_carries_cancel_token_observable_to_stage() {
        let ctx = ctx();
        ctx.cancel.cancel();
        assert!(ctx.cancel.is_cancelled());
    }

    #[tokio::test]
    async fn context_status_tx_can_be_subscribed() {
        let ctx = ctx();
        let mut rx = ctx.status_tx.subscribe();
        ctx.status_tx
            .send(StageEvent::StageBegin {
                node_idx: 0,
                stage_name: "x".into(),
                input_hash: ContentHash::of_bytes(b""),
                input_content_ids: Vec::new(),
            })
            .unwrap();
        let _evt = rx.recv().await.unwrap();
    }

    // ── FW-1: StageDyn::output_content_hash ──────────────────────

    /// Artifact carrying a content byte + a path. content_hash
    /// ignores the path (content-addressed); the handle bincode does
    /// NOT — so the two hashes diverge, exactly as a real artifact.
    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct PathyOut {
        content: u8,
        path: std::path::PathBuf,
    }

    /// Composite whose `primary_path` hides another serialized backing. It
    /// deliberately keeps the default fail-closed pipeline storage contract.
    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct CompositePathOut {
        primary: std::path::PathBuf,
        secondary: std::path::PathBuf,
    }

    impl Artifact for CompositePathOut {
        const KIND: &'static str = "test.composite-pathy";
        const SCHEMA: u32 = 1;
        const PIPELINE_STANDARD_ENCODING: bool = true;

        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(self.secondary.as_os_str().as_encoded_bytes())
        }

        fn primary_path(&self) -> &Path {
            &self.primary
        }
    }
    impl Artifact for PathyOut {
        const KIND: &'static str = "test.pathy";
        const SCHEMA: u32 = 1;
        const PIPELINE_STANDARD_ENCODING: bool = true;

        fn pipeline_storage_is_stable(&self, producer_stage_dir: &Path) -> bool {
            !self.path.starts_with(producer_stage_dir)
        }
        fn content_hash(&self) -> ContentHash {
            ContentHash::of_bytes(&[self.content])
        }
        fn primary_path(&self) -> &Path {
            &self.path
        }
    }

    struct MakePathy;
    #[async_trait]
    impl Stage for MakePathy {
        const NAME: &'static str = "make_pathy";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        type Input = ();
        type Output = PathyOut;
        type Args = ();
        async fn run(
            &self,
            _ctx: &StageContext,
            _input: (),
            _args: &(),
        ) -> Result<PathyOut, StageError> {
            Ok(PathyOut {
                content: 9,
                path: std::path::PathBuf::from("/x"),
            })
        }
    }

    #[test]
    fn output_content_hash_uses_artifact_content_hash_not_handle() {
        let s: Box<dyn StageDyn> = Box::new(MakePathy);
        let art = PathyOut {
            content: 9,
            path: std::path::PathBuf::from("/some/abs/path"),
        };
        let erased = ErasedArtifact::from_typed(&art).unwrap();
        // The StageDyn hook must return the artifact's OWN content
        // address (path-independent), not a hash of the bincode
        // handle (which embeds the path).
        let via_dyn = s.output_content_hash(&erased).expect("decodes as PathyOut");
        assert_eq!(via_dyn, art.content_hash(), "must be the content_hash()");

        // A different path with the SAME content → same hook output.
        let art2 = PathyOut {
            content: 9,
            path: std::path::PathBuf::from("/totally/other"),
        };
        let erased2 = ErasedArtifact::from_typed(&art2).unwrap();
        assert_eq!(
            s.output_content_hash(&erased2).unwrap(),
            via_dyn,
            "content_hash must be path-independent"
        );
    }

    #[test]
    fn output_content_hash_none_on_kind_mismatch() {
        // A tuple/merge or foreign-kind payload doesn't decode as the
        // stage's Output → None (executor then synthesizes the hash).
        let s: Box<dyn StageDyn> = Box::new(MakePathy);
        let foreign = ErasedArtifact {
            kind: "tuple<2>".into(),
            schema: 1,
            payload: vec![0, 1, 2],
        };
        assert!(s.output_content_hash(&foreign).is_none());
    }

    // ── FW-2: rebase_output_paths ────────────────────────────────

    #[test]
    fn rebase_output_paths_repoints_embedded_path() {
        let s: Box<dyn StageDyn> = Box::new(MakePathy);
        let from = std::path::Path::new("/job/stages/.tmp-0-make_pathy-deadbeef");
        let to = std::path::Path::new("/job/stages/0-make_pathy");
        let art = PathyOut {
            content: 3,
            path: from.join("checkpoint/model.pt"),
        };
        let erased = ErasedArtifact::from_typed(&art).unwrap();
        let rebased = s.rebase_output_paths(erased, from, to);
        let back: PathyOut = rebased.into_typed().unwrap();
        assert_eq!(
            back.path,
            to.join("checkpoint/model.pt"),
            "FW-2: a tmp-rooted embedded path must be re-pointed at the promoted final dir"
        );
        // Content byte untouched by the rebase.
        assert_eq!(back.content, 3);
    }

    #[test]
    fn rebase_output_paths_leaves_unrelated_paths_alone() {
        let s: Box<dyn StageDyn> = Box::new(MakePathy);
        let from = std::path::Path::new("/job/stages/.tmp-0-x");
        let to = std::path::Path::new("/job/stages/0-x");
        // A path NOT under `from` (a sibling whose prefix only shares
        // the parent) must NOT be rewritten — guards against the
        // `/a/b` ⊄ `/a/bc` footgun.
        let art = PathyOut {
            content: 1,
            path: std::path::PathBuf::from("/job/stages/.tmp-0-xyz/f"),
        };
        let erased = ErasedArtifact::from_typed(&art).unwrap();
        let rebased = s.rebase_output_paths(erased, from, to);
        let back: PathyOut = rebased.into_typed().unwrap();
        assert_eq!(
            back.path,
            std::path::PathBuf::from("/job/stages/.tmp-0-xyz/f")
        );
    }

    #[test]
    fn rebase_path_strings_exact_and_child_prefix() {
        use serde_json::json;
        // Every path is built with the host separator, because that is the
        // separator `rebase_path_strings` matches on; on Unix these are the
        // same "/a/b"-style literals as before.
        let sep = std::path::MAIN_SEPARATOR;
        let mut v = json!({
            "exact": format!("{sep}a{sep}b"),
            "child": format!("{sep}a{sep}b{sep}c{sep}d.txt"),
            "sibling": format!("{sep}a{sep}bc"),       // must NOT match
            "unrelated": format!("{sep}x{sep}y"),
            "nested": {"p": format!("{sep}a{sep}b{sep}inner")},
            "list": [format!("{sep}a{sep}b{sep}k"), "keep"],
        });
        let from = format!("{sep}a{sep}b");
        let to = format!("{sep}new{sep}root");
        rebase_path_strings(&mut v, &from, &to);
        assert_eq!(v["exact"], json!(to));
        assert_eq!(v["child"], json!(format!("{to}{sep}c{sep}d.txt")));
        assert_eq!(
            v["sibling"],
            json!(format!("{sep}a{sep}bc")),
            "sibling prefix must not match"
        );
        assert_eq!(v["unrelated"], json!(format!("{sep}x{sep}y")));
        assert_eq!(v["nested"]["p"], json!(format!("{to}{sep}inner")));
        assert_eq!(v["list"][0], json!(format!("{to}{sep}k")));
        assert_eq!(v["list"][1], json!("keep"));
    }

    // ── P2P data-plane: backing discovery + rebase + recompute (C1a) ──────

    /// A file-backed toy artifact: carries an absolute `path` whose bytes live
    /// on disk (so recompute / backing-discovery have something real to walk).
    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct FileArt {
        path: std::path::PathBuf,
        content_hash: ContentHash,
    }
    impl Artifact for FileArt {
        const KIND: &'static str = "test.filed";
        const SCHEMA: u32 = 1;
        fn content_hash(&self) -> ContentHash {
            self.content_hash // self-attested (like DatasetJsonl)
        }
        fn primary_path(&self) -> &Path {
            &self.path
        }
    }

    /// A stage whose INPUT is the file-backed artifact, so the blanket
    /// `StageDyn` P2P methods monomorphize on `S::Input = FileArt`.
    struct FileStage;
    #[async_trait]
    impl Stage for FileStage {
        const NAME: &'static str = "file_stage";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[Resource::Cpu];
        type Input = FileArt;
        type Output = FileArt;
        type Args = EmptyTestArgs;
        async fn run(
            &self,
            _ctx: &StageContext,
            input: Self::Input,
            _args: &Self::Args,
        ) -> Result<Self::Output, StageError> {
            Ok(input)
        }
    }
    #[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
    struct EmptyTestArgs;

    fn write_file(dir: &Path, name: &str, body: &[u8]) -> std::path::PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn recompute_content_hash_default_file() {
        let td = tempfile::tempdir().unwrap();
        let p = write_file(td.path(), "data.bin", b"hello bytes");
        let art = FileArt {
            path: p.clone(),
            content_hash: ContentHash([0u8; 32]), // deliberately WRONG self-attest
        };
        // recompute re-walks disk and ignores the (wrong) cached field.
        let got = art.recompute_content_hash().unwrap();
        assert_eq!(got, ContentHash::hash_file(&p).unwrap());
        assert_ne!(
            got,
            art.content_hash(),
            "recompute must not trust the field"
        );
    }

    #[test]
    fn stagedyn_input_backing_under_finds_the_file() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path();
        let p = write_file(root, "in.bin", b"abc");
        let art = ErasedArtifact::from_typed(&FileArt {
            path: p.clone(),
            content_hash: ContentHash::hash_file(&p).unwrap(),
        })
        .unwrap();
        let stage = FileStage;
        let backing = StageDyn::input_backing_under(&stage, &art, root).unwrap();
        assert_eq!(backing, vec![p]);
        // A root that contains nothing of the artifact → empty.
        let other = tempfile::tempdir().unwrap();
        let empty = StageDyn::input_backing_under(&stage, &art, other.path()).unwrap();
        assert!(empty.is_empty(), "path not under `root` is not collected");
    }

    #[test]
    fn stagedyn_rebase_input_paths_repoints_under_new_root() {
        let from = tempfile::tempdir().unwrap();
        let to = tempfile::tempdir().unwrap();
        let p = from.path().join("in.bin");
        let art = ErasedArtifact::from_typed(&FileArt {
            path: p.clone(),
            content_hash: ContentHash([7u8; 32]),
        })
        .unwrap();
        let stage = FileStage;
        let rebased = StageDyn::rebase_input_paths(&stage, art, from.path(), to.path()).unwrap();
        let typed: FileArt = rebased.into_typed().unwrap();
        assert_eq!(
            typed.path,
            to.path().join("in.bin"),
            "path re-rooted under `to`"
        );
    }

    #[test]
    fn stagedyn_recompute_input_hash_walks_disk() {
        let td = tempfile::tempdir().unwrap();
        let p = write_file(td.path(), "in.bin", b"payload");
        let art = ErasedArtifact::from_typed(&FileArt {
            path: p.clone(),
            content_hash: ContentHash([0u8; 32]), // wrong on purpose
        })
        .unwrap();
        let stage = FileStage;
        let got = StageDyn::recompute_input_hash(&stage, &art)
            .unwrap()
            .unwrap();
        assert_eq!(got, ContentHash::hash_file(&p).unwrap());
    }
}
