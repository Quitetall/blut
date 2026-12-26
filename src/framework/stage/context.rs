// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `StageContext` and the bounded pipeline-emission channel a stage
//! writes through.

use super::*;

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
pub(super) struct BoundedPipelinePayload {
    pub(super) bytes: Vec<u8>,
    pub(super) max_len: usize,
    pub(super) exceeded: bool,
}

impl BoundedPipelinePayload {
    pub(super) fn try_new(max_len: usize) -> Option<Self> {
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
    pub(super) slots: Arc<Semaphore>,
    pub(super) tx: mpsc::UnboundedSender<PipelineEmission>,
    pub(super) element_kind: &'static str,
    pub(super) producer_name: &'static str,
    pub(super) max_item_bytes: u64,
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

/// The custody of one run (docs/EXPORT_BOUNDARY.md §4, §10), which every
/// way off the machine obeys with the tenant
/// ([`blut_types::trust::custody_allows_off_box`]): the job's recorded
/// custody as it is now ([`crate::custody::gate::RunCustody`], which a
/// launch records and the gates may tighten while it runs). A run whose
/// launcher recorded none (a library caller of `execute_plan`, a peer
/// running another host's node) is Restricted for every dispatch (O8).
/// Cloning shares it.
#[derive(Clone)]
pub struct LaunchCustody(Custody);

#[derive(Clone)]
enum Custody {
    Given(blut_types::trust::DataClass),
    Recorded(Arc<crate::custody::gate::RunCustody>),
}

impl LaunchCustody {
    /// A class given to a stage that runs outside any launch: a test's, or
    /// a p2p peer's for one stage an Open origin sent it
    /// (`StageContext::for_peer`).
    pub(crate) fn given(class: blut_types::trust::DataClass) -> Self {
        Self(Custody::Given(class))
    }

    /// The custody a launch recorded, as it is whenever asked.
    pub fn recorded(run: Arc<crate::custody::gate::RunCustody>) -> Self {
        Self(Custody::Recorded(run))
    }

    /// The custody of a run no launcher recorded one for: Restricted.
    pub(crate) fn unrecorded() -> Self {
        Self(Custody::Given(blut_types::trust::DataClass::Restricted))
    }

    /// The class now: a recorded custody's effective class (Internal when
    /// Open), or the class given.
    pub fn class(&self) -> blut_types::trust::DataClass {
        match &self.0 {
            Custody::Given(class) => *class,
            Custody::Recorded(run) => run.class(),
        }
    }

    /// The recorded custody, when the launch recorded one.
    pub fn run(&self) -> Option<&Arc<crate::custody::gate::RunCustody>> {
        match &self.0 {
            Custody::Given(_) => None,
            Custody::Recorded(run) => Some(run),
        }
    }

    /// Whether a run in `tenant` under this custody may send anything off
    /// the machine now. A restricted tenant answers without reading the
    /// record.
    pub fn allows_off_box(&self, tenant: &crate::tenant::Tenant) -> bool {
        !tenant.is_restricted() && blut_types::trust::custody_allows_off_box(tenant, self.class())
    }

    /// [`allows_off_box`](Self::allows_off_box), asked right before
    /// something leaves: a recorded custody is settled first
    /// ([`check_before_leaving`](crate::custody::gate::RunCustody::check_before_leaving):
    /// the restriction epoch is read, and the job judged again when it
    /// moved), so a registry change since the job was last judged withholds
    /// it (docs/EXPORT_BOUNDARY.md §4.2).
    pub fn allows_leaving_now(&self, tenant: &crate::tenant::Tenant) -> bool {
        if tenant.is_restricted() {
            return false;
        }
        if let Custody::Recorded(run) = &self.0
            && !run.check_before_leaving()
        {
            return false;
        }
        self.allows_off_box(tenant)
    }
}

impl std::fmt::Debug for LaunchCustody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            Custody::Given(class) => f.debug_tuple("LaunchCustody").field(class).finish(),
            Custody::Recorded(run) => f.debug_tuple("LaunchCustody").field(&run.job_id()).finish(),
        }
    }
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
    /// The custody of the job ([`LaunchCustody`]). A stage that sends
    /// bytes off the box itself asks [`may_leave_box`](Self::may_leave_box)
    /// first. A run whose launcher recorded none is Restricted. Internal in
    /// test contexts and on a peer, which runs only an Open origin's node.
    pub custody: LaunchCustody,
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
    /// The drain file and the checkpoint status file of CONTRACT.md §13, set
    /// by the executor for a stage that declares
    /// [`Stage::preemptible`](crate::framework::Stage::preemptible) and
    /// [`Stage::drains`](crate::framework::Stage::drains) and has a
    /// [`Self::checkpoint`] slot. The stage forwards them to its trainer with
    /// [`StageHandoff::apply_to`](crate::framework::StageHandoff::apply_to).
    pub handoff: Option<crate::framework::stage_release::StageHandoff>,
    /// Where a preemptible stage puts the handle that signals its trainer
    /// ([`StageRelease`](crate::framework::StageRelease)): the executor sends
    /// SIGTERM through it for a `graceful` GPU release and SIGKILL for `now`.
    pub release: crate::framework::stage_release::ReleaseSlot,
    /// The node's declared host needs (general runner, #138), from the plan
    /// node's `needs` or `--default-needs`. `None` when nothing declared them.
    /// Execution policy only: never part of the cache key.
    pub needs: Option<blut_types::admission::ResourceNeeds>,
    /// The queue class the job was launched in (`--class`).
    pub class: blut_types::admission::QueueClass,
    /// Where the lines of this stage's trainer go, and the variables the engine
    /// sets for its processes. Inert unless the launch sets it.
    pub track: crate::framework::track::MetricSink,
    /// The seed this invocation runs with, for a stage that declares
    /// [`Determinism::Seeded`](blut_types::semantics::Determinism::Seeded):
    /// the plan's [`with_seed`](crate::framework::CompiledPlan::with_seed)
    /// value, which is also part of the stage's cache key. `None` when the
    /// run bound no seed (the key then has none either), in which case a
    /// seeded stage uses a fixed seed of its own so its output stays a function
    /// of its key. Always `None` for other stages.
    pub seed: Option<u64>,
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

    /// Whether this stage may send its job's bytes off the machine now: the
    /// one custody rule ([`blut_types::trust::custody_allows_off_box`]) over
    /// the tenant and the launch custody, settled at the restriction epoch
    /// as it reads now ([`LaunchCustody::allows_leaving_now`]), as the
    /// executor's dispatch asks it. Ask it right before each send.
    pub fn may_leave_box(&self) -> bool {
        self.custody.allows_leaving_now(&self.tenant)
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
            custody: LaunchCustody::given(blut_types::trust::DataClass::Internal),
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
            handoff: None,
            release: Default::default(),
            needs: None,
            class: blut_types::admission::QueueClass::Interactive,
            track: crate::framework::track::MetricSink::for_test(),
            seed: None,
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
            custody: LaunchCustody::given(blut_types::trust::DataClass::Internal),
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
            handoff: None,
            release: Default::default(),
            needs: None,
            class: blut_types::admission::QueueClass::Interactive,
            track: crate::framework::track::MetricSink::default(),
            seed: None,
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
