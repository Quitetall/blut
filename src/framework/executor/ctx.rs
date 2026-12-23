// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Caller-facing execution context (`ExecCtx`), failure policy and the
//! per-plan result types.

use super::*;

/// Default bound on concurrently-spawned node tasks in the parallel
/// executor. The real throttle is the per-`Resource` semaphores; this
/// only caps task/memory overhead so a very wide DAG can't spawn
/// thousands of futures at once.
pub const DEFAULT_MAX_IN_FLIGHT: usize = 8;

/// Default memory-admission budget (GiB): effectively unlimited, so a stage's
/// `MEMORY_GIB` reservation never blocks until the CLI sizes the budget to
/// box-fit. Picked large enough to never gate, small enough to stay a valid
/// `tokio::Semaphore` permit count.
pub const UNLIMITED_MEM_GIB: u32 = 1_000_000;

/// Per-node launch facts selected by the trusted admission boundary. These are
/// execution-only and are never exposed as cookbook args or cache inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TrainingIoNodeAdmission {
    pub(crate) admitted_decode_workers: Option<u32>,
    pub(crate) admitted_batch_size: Option<u32>,
    pub(crate) cache_warm: bool,
    pub(crate) calibrated_base_floor_bytes: Option<u64>,
    /// Optional node-local ceiling captured by a launcher that holds a fixed
    /// whole-job reservation. Runtime HPO children use this to downgrade or
    /// refuse instead of selecting a profile larger than the initial tenant
    /// reservation. The global executor/live-snapshot ceiling still applies;
    /// selection uses the smaller value.
    pub(crate) selection_budget_bytes: Option<u64>,
}

/// Optional child-aware admission resolver. It is captured in the same
/// immutable select-once witness as the resource budget, then applied to both
/// post-DCE static nodes and runtime-injected PBT/TPE/map nodes. `None` is an
/// explicit choice to use the launch-wide defaults for an irrelevant stage;
/// a required node that cannot be calibrated must return `Err` and fail closed.
pub(crate) type TrainingIoNodeAdmissionResolver = Arc<
    dyn Fn(
            &str,
            &serde_json::Value,
            &serde_json::Value,
        ) -> Result<Option<TrainingIoNodeAdmission>, String>
        + Send
        + Sync
        + 'static,
>;

/// Caller-supplied execution context. Threaded through every
/// `StageContext`. Lives for the duration of one `execute` call.
pub struct ExecCtx {
    pub job_dir: PathBuf,
    pub cache: Arc<CacheHandle>,
    /// Owning tenant, threaded into every StageContext and remote-dispatch
    /// decision. Restricted tenants are node-local through M5.
    pub tenant: crate::tenant::Tenant,
    /// Status fan-out hub. Subscribe a live receiver via
    /// `ctx.status.subscribe()`; the executor emits through it.
    pub status: Arc<StatusHub>,
    /// The lossless lifecycle receiver, handed to the status writer by
    /// the executor's prelude. `None` once taken (after one execute).
    pub(super) lifecycle_rx: Option<mpsc::UnboundedReceiver<StageEvent>>,
    pub cancel: CancellationToken,
    /// Per-resource semaphores. Stages acquire all permits in
    /// their `RESOURCES` slice before `run` is called. Default
    /// limits: Cpu=num_cpus, Network=4, Disk=2. GPU is NOT here — it is
    /// scheduled by [`gpu`](Self::gpu) (ADR 0087). Override via
    /// ExecCtx::with_resource_limit.
    pub resources: std::collections::HashMap<Resource, Arc<tokio::sync::Semaphore>>,
    /// GPU-aware scheduler (ADR 0087): per-device exclusive permits + VRAM-aware
    /// placement, admitted in series with the RAM broker. Default is a single
    /// device (byte-identical to the legacy `Semaphore::new(1)`); the CLI sizes
    /// it from the live inventory via `with_gpu_scheduler`.
    pub gpu: Arc<crate::broker::gpu::GpuScheduler>,
    /// Max concurrently-spawned node tasks (parallel executor only).
    pub max_in_flight: usize,
    /// Optional plan-level deadline (D2). When `Instant::now()` reaches
    /// it the executor cancels and returns `PlanError::DeadlineExceeded`.
    pub deadline: Option<Instant>,
    /// Optional retry hook (D1). Invoked when a stage attempt fails with
    /// a retryable error, BEFORE the backoff. The cookbook wires the
    /// broker's OOM-escalation here; the framework stays broker-agnostic.
    pub on_retry: Option<crate::framework::retry::RetryHook>,
    /// Capacity-aware memory admission (Phase 5). A stage holds
    /// `Stage::MEMORY_GIB` permits from this for its whole run. The CLI caps the
    /// budget to the whole-job RAM reservation (and never above the tenant
    /// ceiling), so concurrent stages cannot spend more declared RAM than the
    /// job acquired. This is admission accounting, not an OOM guarantee:
    /// declarations can be wrong and the default budget is effectively
    /// unlimited for direct library callers.
    pub memory: Arc<tokio::sync::Semaphore>,
    pub memory_budget_gib: u32,
    /// Where stages place their work (#3). `Local` (default) = this box; a
    /// launcher-aware backend reads this from `StageContext` to submit to
    /// Slurm/Ray instead. Set by the CLI `--launcher` flag.
    pub launch_target: crate::config::launcher::LaunchTarget,
    /// Runtime DAG control policy (#4). `None` (default) = the static plan
    /// runs unchanged — the executor never watches the metric stream, so the
    /// behaviour is byte-identical to the pre-control path. `Some(policy)`
    /// (parallel executor only) consults the policy against each live
    /// `StageStep` and may `KillBranch` a diverged node. Set the env
    /// `BLUT_KILL_ON_NAN=1` (or call `with_control`) to wire the built-in
    /// `KillOnNaN`.
    pub control: Option<Arc<dyn ControlPolicy>>,
    /// Transitional LamQuant compatibility signal for a warmed per-sample
    /// cache. The generic CLI leaves it false and never interprets recipe keys.
    pub fb_warm: bool,
    /// Transitional LamQuant compatibility override for decode workers. The
    /// generic CLI leaves it `None`.
    pub admitted_workers: Option<u32>,
    /// Transitional LamQuant compatibility override for batch size. The
    /// generic CLI leaves it `None`.
    pub admitted_batch_size: Option<u32>,
    /// ADR 0103 node-keyed effective profiles. Selection is resolved once from
    /// immutable launch hints before scheduling; each StageContext sees only
    /// its own node's value. Empty preserves legacy behavior.
    pub(crate) training_io_profiles: HashMap<NodeId, crate::framework::async_io::TrainingIoProfile>,
    pub(super) training_io_node_hints: HashMap<NodeId, crate::framework::async_io::TrainingIoHints>,
    /// One private immutable resolver shared by static preparation and runtime
    /// graph injection. Populated only by `prepare_plan_with_mode`.
    pub(super) training_io_resolver: Option<TrainingIoResolver>,
    /// Optional launcher/HPO calibration callback captured into the resolver.
    /// It receives actual post-DCE or injected node args and must fail closed
    /// when a required child-specific floor cannot be produced.
    pub(super) training_io_node_admission_resolver: Option<TrainingIoNodeAdmissionResolver>,
    /// Force every declaring stage onto its explicit Inline candidate.
    pub sync_io: bool,
    /// Where mid-stage checkpoint slots are created (CONTRACT.md §8).
    /// `None` resolves [`crate::framework::stage_checkpoint::checkpoints_root`]
    /// from `job_dir`.
    pub checkpoint_root: Option<PathBuf>,
    /// Optional live-availability ceiling used only while selecting a profile.
    /// Executor permits still use `memory_budget_gib`; this tighter byte value
    /// prevents choosing a fast profile that whole-job admission would
    /// immediately refuse under the same resource snapshot.
    pub training_io_selection_budget_bytes: Option<u64>,
    /// Calibrated/OOM-corrected whole-job synchronous-base FLOOR used for
    /// profile selection when the production launcher has one declaring node.
    /// Stage-owned structure (for example DDP rank replication) may raise it.
    /// `None` lets each stage derive its exact base from args + immutable hints.
    pub training_io_whole_job_base_bytes: Option<u64>,
    /// Explicit conservative downgrade selected by the launch boundary. The
    /// framework derives the same reason for direct callers when this is absent.
    pub(super) training_io_downgrade_reason:
        Option<crate::framework::async_io::TrainingIoDowngradeReason>,
    /// Select-once witness consumed by the chosen executor implementation.
    pub(super) prepared_execution: Option<PreparedExecution>,
    /// Treat a node's terminal stage failure like an advisory one: record it,
    /// prune the node's descendants and keep running every other branch,
    /// instead of failing the plan fast. Set for HPO plans, whose trials are
    /// independent branches: one trial that crashes (or diverges past its
    /// retries) must not cancel healthy siblings. Parallel executor only.
    pub(super) isolate_stage_failures: bool,
    #[cfg(test)]
    pub(super) status_writer_failure: Option<std::io::ErrorKind>,
    #[cfg(test)]
    pub(super) status_writer_started: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Phase-G scheduler: the GPU DEVICE index this whole job is pinned to,
    /// or `None` for the box default. Threaded into every `StageContext` so a
    /// launcher-aware backend exports `CUDA_VISIBLE_DEVICES=<idx>` for the
    /// trainer subprocess — so `capacity` partition cells run one-per-device
    /// concurrently. Set by the parallel-backfill scheduler.
    pub device_index: Option<usize>,
    /// Force-recompute (INC D / S4). `false` (default) = the executor honours
    /// the stage cache: a warm entry skips the run. `true` = the cache READ is
    /// bypassed, so every stage EXECUTES even when a cached entry exists; the
    /// fresh result is STILL written to the cache (later runs hit again). This
    /// is the A/B "force recompute" semantic — set by the CLI `--no-cache` /
    /// `--force` flag. Default false ⇒ byte-identical to the pre-INC-D path.
    pub bypass_cache: bool,
    /// P2P dispatch policy decides whether a node enters the canonical remote
    /// execution adapter; it owns no transport lifecycle itself.
    #[cfg(feature = "p2p")]
    pub dispatch_policy: Option<Arc<dyn crate::p2p::dispatch::DispatchPolicy>>,
    /// Canonical A08 execution adapter for P2P or cloud placement.
    #[cfg(feature = "p2p")]
    pub execution_adapter: Option<Arc<dyn ExecutionAdapter>>,
    /// DAG optimizer. When set, the executor runs its enabled passes before
    /// execution. The established DCE/critical-path/memory passes default on;
    /// advanced cache-aware and user-priority ordering default off.
    pub dag_optimizer: Option<crate::framework::dag_opt::DagOptimizer>,
    /// What a failed node does to the rest of the plan (general runner,
    /// #137). The executor ignores it until P137; today every plan fails fast.
    pub failure_policy: FailurePolicy,
    /// Host admission (general runner, #138): consulted for every node before
    /// the in-process resource semaphores. `None` (the default) skips it.
    pub host_admission: Option<Arc<dyn crate::broker::host_admission::HostAdmission>>,
    /// The queue class this job runs in (`--class`).
    pub class: blut_types::admission::QueueClass,
    /// How long a node may wait for host admission before the run fails with
    /// [`PlanError::NotAdmitted`]. `None` waits until cancelled or the plan
    /// deadline; zero tries once.
    pub admission_wait: Option<std::time::Duration>,
    /// The systemd slice the job's nodes run in (#138, P138-slices).
    pub(crate) node_slice: Option<String>,
    /// Remote node execution over SSH (#144).
    pub(crate) remote: Option<Arc<crate::framework::remote_exec::RemoteExecutor>>,
    /// Variables every process of the run gets, last and so above whatever a
    /// node declares ([`with_run_env`](Self::with_run_env)).
    pub(super) run_env: Arc<Vec<(String, String)>>,
    /// What every node's host-queue ticket carries besides class and needs
    /// (0.4 scheduling track): project, priority, supersede tag, ...
    pub(crate) ticket_meta: blut_types::sched::TicketMeta,
    /// What `[queue.class.<class>]` sets for the units of the job's nodes.
    pub(crate) node_class_settings: Option<crate::config::broker::classes::ClassSettings>,
    /// Whether a node's declared `cpu=` takes that many in-process CPU
    /// permits (`[queue.admission] cpu` for the job's class). Off (the
    /// default), a declared `cpu=` takes no CPU permit beyond what the stage
    /// itself declares, and a `cpu=` above this machine's cores is not an
    /// error: the kernel shares the CPU.
    pub(crate) node_cpu_admission: bool,
    /// A custody class the caller gave ([`with_custody`](Self::with_custody):
    /// a test, a host that runs another host's node). A launch records its
    /// custody instead ([`run_custody`](Self::run_custody)), which wins.
    pub(crate) custody: Option<blut_types::trust::DataClass>,
    /// The custody the launch recorded (docs/EXPORT_BOUNDARY.md §4): its
    /// record and log, the judged leaves the node-start gate checks, and
    /// the judge the spawn and node-start gates ask. Every way off the box
    /// (an execution adapter, an SSH host, a cluster launch target, a stage
    /// that sends bytes itself, the remote cache tier) obeys it, as it is
    /// when asked. With neither this nor a given class the run is
    /// Restricted for every dispatch.
    pub(crate) run_custody: Option<std::sync::Arc<crate::custody::gate::RunCustody>>,
}

/// What a failed node does to the rest of the plan (general runner, #137).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FailurePolicy {
    /// Cancel the plan at the first failed node (today's behaviour).
    #[default]
    FailFast,
    /// Keep running every node that does not depend on a failed one; the plan
    /// still fails at the end ([`PlanError::NodesFailed`]).
    ContinueIndependent,
}

impl ExecCtx {
    /// Construct an `ExecCtx` rooted at `job_dir`. The caller is
    /// responsible for creating `job_dir` if it doesn't exist.
    pub fn new(job_dir: PathBuf) -> Self {
        let job_dir = if job_dir.is_absolute() {
            job_dir
        } else {
            std::env::current_dir()
                .map(|current| current.join(&job_dir))
                .unwrap_or(job_dir)
        };
        let cache = Arc::new(CacheHandle::job_local(job_dir.join("_cache")));
        let (status, lifecycle_rx) = StatusHub::new();
        let cancel = CancellationToken::new();
        let mut resources = std::collections::HashMap::new();
        let cpu_n = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        resources.insert(Resource::Cpu, Arc::new(tokio::sync::Semaphore::new(cpu_n)));
        resources.insert(Resource::Network, Arc::new(tokio::sync::Semaphore::new(4)));
        resources.insert(Resource::Disk, Arc::new(tokio::sync::Semaphore::new(2)));
        Self {
            job_dir,
            cache,
            tenant: crate::tenant::Tenant::default(),
            status,
            lifecycle_rx: Some(lifecycle_rx),
            cancel,
            resources,
            // Default 1 device ⇒ byte-identical to the legacy Semaphore::new(1);
            // the CLI sizes it from the live inventory via with_gpu_scheduler.
            gpu: Arc::new(crate::broker::gpu::GpuScheduler::new(
                crate::broker::gpu::GpuInventory::default(),
            )),
            max_in_flight: DEFAULT_MAX_IN_FLIGHT,
            deadline: None,
            on_retry: None,
            // Effectively unlimited until the CLI binds it to the job reservation; a stage
            // requesting MEMORY_GIB ≪ this never blocks, so default = no gating.
            memory: Arc::new(tokio::sync::Semaphore::new(UNLIMITED_MEM_GIB as usize)),
            memory_budget_gib: UNLIMITED_MEM_GIB,
            launch_target: crate::config::launcher::LaunchTarget::Local,
            control: None,
            fb_warm: false,
            admitted_workers: None,
            admitted_batch_size: None,
            training_io_profiles: HashMap::new(),
            training_io_node_hints: HashMap::new(),
            training_io_resolver: None,
            training_io_node_admission_resolver: None,
            sync_io: false,
            checkpoint_root: None,
            training_io_selection_budget_bytes: None,
            training_io_whole_job_base_bytes: None,
            training_io_downgrade_reason: None,
            prepared_execution: None,
            isolate_stage_failures: false,
            #[cfg(test)]
            status_writer_failure: None,
            #[cfg(test)]
            status_writer_started: None,
            device_index: None,
            bypass_cache: false,
            #[cfg(feature = "p2p")]
            dispatch_policy: None,
            #[cfg(feature = "p2p")]
            execution_adapter: None,
            dag_optimizer: Some(crate::framework::dag_opt::DagOptimizer::new()),
            failure_policy: FailurePolicy::FailFast,
            host_admission: None,
            class: blut_types::admission::QueueClass::Interactive,
            admission_wait: None,
            node_slice: None,
            remote: None,
            run_env: Arc::new(Vec::new()),
            ticket_meta: blut_types::sched::TicketMeta::default(),
            node_class_settings: None,
            node_cpu_admission: false,
            custody: None,
            run_custody: None,
        }
    }

    /// Set what a failed node does to the rest of the plan.
    pub fn with_failure_policy(mut self, policy: FailurePolicy) -> Self {
        self.failure_policy = policy;
        self
    }

    /// Consult `host` before admitting each node (general runner, #138).
    pub fn with_host_admission(
        mut self,
        host: Option<Arc<dyn crate::broker::host_admission::HostAdmission>>,
    ) -> Self {
        self.host_admission = host;
        self
    }

    /// Give a node's declared `cpu=` that many in-process CPU permits, and
    /// refuse one above this machine's cores (`[queue.admission] cpu` on).
    /// Off by default: the kernel shares the CPU.
    pub fn with_cpu_admission(mut self, on: bool) -> Self {
        self.node_cpu_admission = on;
        self
    }

    /// Run in queue class `class`.
    pub fn with_class(mut self, class: blut_types::admission::QueueClass) -> Self {
        self.class = class;
        self
    }

    /// Carry `meta` on every node's host-queue ticket.
    pub(crate) fn with_ticket_meta(mut self, meta: blut_types::sched::TicketMeta) -> Self {
        self.ticket_meta = meta;
        self
    }

    /// Bound how long a node waits for host admission (`None` = unbounded).
    pub fn with_admission_wait(mut self, wait: Option<std::time::Duration>) -> Self {
        self.admission_wait = wait;
        self
    }

    /// Place stages on `target` (#3). Default `Local`.
    pub fn with_launch_target(mut self, target: crate::config::launcher::LaunchTarget) -> Self {
        self.launch_target = target;
        self
    }

    /// Bind this execution to a tenant (ADR 0096).
    pub fn with_tenant(mut self, tenant: crate::tenant::Tenant) -> Self {
        self.tenant = tenant;
        self
    }

    /// Declare the custody class of a run that no launch recorded (a test,
    /// a peer running another host's node): a node, a stage's own put or
    /// the whole plan leaves this machine only when it and the tenant allow
    /// it ([`blut_types::trust::custody_allows_off_box`]). A launch records
    /// its custody instead ([`with_run_custody`](Self::with_run_custody)).
    pub fn with_custody(mut self, custody: blut_types::trust::DataClass) -> Self {
        self.custody = Some(custody);
        self
    }

    /// The custody the launch recorded
    /// ([`crate::custody::gate::JudgedLaunch::run_custody`]).
    pub fn with_run_custody(
        mut self,
        run: std::sync::Arc<crate::custody::gate::RunCustody>,
    ) -> Self {
        self.run_custody = Some(run);
        self
    }

    /// Pin the job to GPU `device_index` (Phase-G scheduler). Default `None`
    /// (box default device).
    pub fn with_device_index(mut self, device_index: Option<usize>) -> Self {
        self.device_index = device_index;
        self
    }

    /// Set the transitional LamQuant warm-cache compatibility signal.
    pub fn with_fb_warm(mut self, warm: bool) -> Self {
        self.fb_warm = warm;
        self
    }
    /// Set the transitional LamQuant decode-worker compatibility override.
    pub fn with_admitted_workers(mut self, workers: u32) -> Self {
        self.admitted_workers = Some(workers);
        self
    }

    /// Set the transitional LamQuant batch-size compatibility override.
    pub fn with_admitted_batch_size(mut self, batch_size: u32) -> Self {
        self.admitted_batch_size = Some(batch_size);
        self
    }

    /// Force every stage with async-I/O candidates onto its explicit fully
    /// inline tail. This is execution-only and cache-neutral.
    pub fn with_sync_io(mut self, sync_io: bool) -> Self {
        self.sync_io = sync_io;
        self
    }

    /// Isolate terminal stage failures to their own branch (see the field).
    pub(crate) fn with_isolated_stage_failures(mut self) -> Self {
        self.isolate_stage_failures = true;
        self
    }

    /// Create mid-stage checkpoint slots under `root` instead of the default
    /// sibling of the jobs directory. It must outlive the job directory and,
    /// for a multi-node stage, be reachable from the node that runs rank 0.
    pub fn with_checkpoint_root(mut self, root: PathBuf) -> Self {
        self.checkpoint_root = Some(root);
        self
    }

    pub fn with_training_io_selection_budget_bytes(mut self, budget_bytes: u64) -> Self {
        self.training_io_selection_budget_bytes = Some(budget_bytes);
        self
    }

    /// Select a single declaring stage against at least this calibrated
    /// whole-job base. Resolution rejects ambiguity if more than one node
    /// declares profiles.
    pub fn with_training_io_whole_job_base_bytes(mut self, base_bytes: u64) -> Self {
        self.training_io_whole_job_base_bytes = Some(base_bytes);
        self
    }

    /// Install a launch-owned child-aware hints/calibration resolver.
    /// Crate-private by design: cookbook authors declare candidates and stage
    /// structure, while the trusted launch admission path owns calibration.
    pub(crate) fn with_training_io_node_admission_resolver(
        mut self,
        resolver: TrainingIoNodeAdmissionResolver,
    ) -> Self {
        self.training_io_node_admission_resolver = Some(resolver);
        self
    }

    pub(crate) fn set_training_io_downgrade_reason(
        &mut self,
        reason: Option<crate::framework::async_io::TrainingIoDowngradeReason>,
    ) {
        self.training_io_downgrade_reason = reason;
    }

    /// Place dispatchable stages through the canonical A08 lifecycle adapter.
    #[cfg(feature = "p2p")]
    pub fn with_execution_adapter(
        mut self,
        policy: Arc<dyn crate::p2p::dispatch::DispatchPolicy>,
        adapter: Arc<dyn ExecutionAdapter>,
    ) -> Self {
        self.dispatch_policy = Some(policy);
        self.execution_adapter = Some(adapter);
        self
    }

    /// Force-recompute (INC D / S4): bypass the stage cache READ so every stage
    /// runs even with a warm entry, while STILL writing the fresh result to the
    /// cache. `false` (default) = honour the cache (skip on hit). Wired from the
    /// CLI `--no-cache` / `--force` flag.
    pub fn with_bypass_cache(mut self, bypass: bool) -> Self {
        self.bypass_cache = bypass;
        self
    }

    /// Wire a runtime DAG control policy (#4). With a policy set, the
    /// PARALLEL executor watches the live step stream and can prune a
    /// diverged branch. `None` (default) = static plan, no watching.
    pub fn with_control(mut self, policy: Arc<dyn ControlPolicy>) -> Self {
        self.control = Some(policy);
        self
    }

    pub fn with_resource_limit(mut self, resource: Resource, permits: usize) -> Self {
        // GPU is no longer a plain semaphore (ADR 0087): sizing the "Gpu limit"
        // sizes the per-device scheduler to `permits` homogeneous devices, so
        // existing callers/tests keep the same concurrency semantics.
        if resource == Resource::Gpu {
            self.gpu = Arc::new(crate::broker::gpu::GpuScheduler::new(
                crate::broker::gpu::GpuInventory::homogeneous(permits.max(1), 40960),
            ));
            return self;
        }
        self.resources
            .insert(resource, Arc::new(tokio::sync::Semaphore::new(permits)));
        self
    }

    /// Install a GPU scheduler built from the live inventory (ADR 0087) — the
    /// CLI's production path (VRAM-aware placement). Replaces `with_resource_limit
    /// (Gpu, …)`'s homogeneous sizing.
    pub fn with_gpu_scheduler(mut self, sched: crate::broker::gpu::GpuScheduler) -> Self {
        self.gpu = Arc::new(sched);
        self
    }

    /// Size the concurrent-stage memory budget to `gib`.
    /// A stage's `MEMORY_GIB` is clamped to this, so a stage needing the whole
    /// box runs alone rather than deadlocking.
    pub fn with_memory_budget(mut self, gib: u32) -> Self {
        let gib = gib.max(1);
        self.memory_budget_gib = gib;
        self.memory = Arc::new(tokio::sync::Semaphore::new(gib as usize));
        self
    }

    pub fn with_max_in_flight(mut self, n: usize) -> Self {
        self.max_in_flight = n.max(1);
        self
    }

    pub fn with_deadline(mut self, after: std::time::Duration) -> Self {
        self.deadline = Some(Instant::now() + after);
        self
    }

    /// Set the variables that tell every process of the run which run it is:
    /// its job, its experiment and its trial. Stages read them from
    /// `StageContext::track`. They are not part of any cache key.
    pub fn with_run_env(mut self, env: Vec<(String, String)>) -> Self {
        self.run_env = Arc::new(env);
        self
    }

    pub fn with_retry_hook(mut self, hook: crate::framework::retry::RetryHook) -> Self {
        self.on_retry = Some(hook);
        self
    }
}

/// What the executor returns on success. Carries the final node's
/// output (when the plan has one) plus diagnostics about how the
/// run went.
#[derive(Debug)]
pub struct PlanResult {
    pub final_output: Option<ErasedArtifact>,
    pub n_stages: usize,
    pub n_cache_hits: usize,
    pub n_cache_misses: usize,
    pub elapsed: std::time::Duration,
    /// Advisory stages that FAILED (ADR 0156): each warns + prunes its
    /// descendants but does not fail the plan. NON-EMPTY ⇒ the run completed
    /// "with warnings" — the machine-parseable signal that distinguishes this
    /// from a clean success (both exit 0). Tooling that acts on `final_output`
    /// (e.g. a promoter) MUST check this is empty first.
    pub warnings: Vec<StageWarning>,
}

/// One advisory stage that tripped (ADR 0156).
#[derive(Debug, Clone)]
pub struct StageWarning {
    /// Topo index of the advisory stage.
    pub idx: u32,
    pub stage: String,
    /// The failure the advisory stage produced (downgraded from fatal).
    pub reason: String,
    /// Who's at fault for the advisory failure — engine, cookbook glue, or
    /// external (ADR 0072). `None` when the underlying `StageError` doesn't
    /// carry a `StageFailure` to extract it from (the common case today;
    /// cookbooks don't yet attach structured failures to advisory stages).
    pub origin: Option<crate::framework::error_domain::FaultOrigin>,
}

/// Whether advisory stages are forced FATAL for this run (ADR 0156 strict mode),
/// via `BLUT_STRICT_ADVISORY=1` — for CI that wants the old fail-hard behaviour.
pub(super) fn strict_advisory() -> bool {
    crate::config::env_flag("BLUT_STRICT_ADVISORY")
}
