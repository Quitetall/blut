// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Per-run node environment, node task/outcome types, the kill slot and the
//! deadline-aware timeout helpers shared by both executors.

use super::*;

// ════════════════════════════════════════════════════════════════════
// Shared per-stage core (run_node) + its env/task/outcome types. BOTH
// executors drive this, so FW-2 atomicity lives in exactly one place.
// ════════════════════════════════════════════════════════════════════

/// Immutable per-run environment shared by every node task. Cheaply
/// cloneable handles only — a worker task borrows nothing from the plan.
pub(super) struct NodeEnv {
    pub(super) started_at: Instant,
    pub(super) job_dir: PathBuf,
    pub(super) cache: Arc<CacheHandle>,
    pub(super) tenant: crate::tenant::Tenant,
    /// The launch custody every dispatch off the box obeys with the tenant
    /// ([`plan_custody`](super::request::plan_custody)).
    pub(super) custody: crate::framework::stage::LaunchCustody,
    pub(super) status: Arc<StatusHub>,
    pub(super) cancel: CancellationToken,
    pub(super) resources: HashMap<Resource, Arc<tokio::sync::Semaphore>>,
    /// GPU-aware scheduler (ADR 0087): per-device exclusive permits + VRAM-aware
    /// placement, in series with the RAM `memory` broker below. Replaces the old
    /// single `Resource::Gpu` semaphore; sized 1 == the legacy behaviour.
    pub(super) gpu: Arc<crate::broker::gpu::GpuScheduler>,
    pub(super) memory: Arc<tokio::sync::Semaphore>,
    pub(super) memory_budget_gib: u32,
    pub(super) launch_target: crate::config::launcher::LaunchTarget,
    pub(super) device_index: Option<usize>,
    pub(super) fb_warm: bool,
    pub(super) admitted_workers: Option<u32>,
    pub(super) admitted_batch_size: Option<u32>,
    /// Insert-once node profiles. Runtime Spawn extends this registry on the
    /// single-threaded coordinator seam before a new node becomes ready; task
    /// threads can only clone an already-resolved immutable profile.
    pub(super) training_io_profiles: std::sync::RwLock<HashMap<NodeId, ResolvedTrainingIoNode>>,
    pub(super) training_io_resolver: TrainingIoResolver,
    /// Force-recompute (INC D / S4). When true, `run_node` skips the cache READ
    /// so the stage always runs; the fresh result is still cached.
    pub(super) bypass_cache: bool,
    pub(super) recipe_name: String,
    pub(super) on_retry: Option<crate::framework::retry::RetryHook>,
    pub(super) deadline: Option<Instant>,
    /// Divergence registry (S1 / ADR 0044 P7). Node id → the offending step's
    /// divergence detail, populated by the coordinator at the KILL site (a
    /// `Control::KillBranch` or a `Stage::divergence_check` true) BEFORE it
    /// cancels the node's token. `run_node` reads it under `task.node_id` to
    /// skip the stage on a targeted KILL (vs plan-wide cancel).
    /// tell a DIVERGENCE kill (→ retryable `StageError::Diverged`, auto-resume)
    /// apart from a plain targeted kill / plan cancel (→ unchanged Killed /
    /// Cancelled). The `Mutex` is held only for a tiny insert/get/remove — NEVER
    /// across an `.await` — so it can't deadlock the coordinator seam. Empty when
    /// no control policy is set, so the non-control path never touches it.
    pub(super) diverged: Arc<std::sync::Mutex<HashMap<NodeId, String>>>,
    /// P2P placement policy and canonical adapter.
    #[cfg(feature = "p2p")]
    pub(super) dispatch_policy: Option<Arc<dyn crate::p2p::dispatch::DispatchPolicy>>,
    #[cfg(feature = "p2p")]
    pub(super) execution_adapter: Option<Arc<dyn ExecutionAdapter>>,
    /// Root of mid-stage checkpoint slots. `None` disables slots (private
    /// speculative environments).
    pub(super) checkpoint_root: Option<PathBuf>,
    /// Identity of this plan execution, shared by in-process retries and
    /// different for a `plan resume` or a requeued job.
    pub(super) invocation: String,
    /// The job id (the job directory's file name), for host admission.
    pub(super) job_id: String,
    /// Host admission (#138); see [`ExecCtx::host_admission`].
    pub(super) host_admission: Option<Arc<dyn crate::broker::host_admission::HostAdmission>>,
    /// The job's queue class.
    pub(super) class: blut_types::admission::QueueClass,
    /// Bound on a node's host-admission wait; see [`ExecCtx::admission_wait`].
    pub(super) admission_wait: Option<std::time::Duration>,
    /// The systemd slice the job's nodes run in.
    pub(super) node_slice: Option<String>,
    /// Remote node execution over SSH (#144).
    pub(super) remote: Option<Arc<crate::framework::remote_exec::RemoteExecutor>>,
    /// Woken when a host lease is released so waiting nodes re-poll at once.
    pub(super) admission_notify: Arc<tokio::sync::Notify>,
    /// See [`ExecCtx::with_run_env`].
    pub(super) run_env: Arc<Vec<(String, String)>>,
    /// See [`ExecCtx::ticket_meta`].
    pub(super) ticket_meta: blut_types::sched::TicketMeta,
    /// See [`ExecCtx::node_class_settings`].
    pub(super) node_class_settings: Option<crate::config::broker::classes::ClassSettings>,
    /// See [`ExecCtx::node_ram_ceiling`].
    pub(super) node_ram_ceiling: Option<u64>,
    /// See [`ExecCtx::node_cpu_admission`].
    pub(super) node_cpu_admission: bool,
    /// Each node's estimate and remaining critical path, by node index
    /// (`broker::sched::plan_facts`, once per plan).
    pub(super) plan_facts: Arc<Vec<(Option<blut_types::queue::Estimate>, Option<u64>)>>,
}

impl NodeEnv {
    /// Whether a node of this plan may leave the machine now: the one
    /// custody rule ([`blut_types::trust::custody_allows_off_box`]) over the
    /// tenant and the launch custody, settled at the restriction epoch as it
    /// reads now. Every dispatch off the box (p2p, cloud, SSH) asks it
    /// first, and the adapter asks the custody again right before each send
    /// ([`ExecutionRequest::may_leave_now`](crate::framework::execution::ExecutionRequest::may_leave_now)).
    pub(super) fn may_leave_box(&self) -> bool {
        self.custody.allows_leaving_now(&self.tenant)
    }

    /// The host-admission query of node `idx`: its label, needs and class,
    /// and the scheduling facts (ticket metadata, estimate, critical path,
    /// hard timeout, parent lease).
    pub(super) fn host_query(
        &self,
        idx: u32,
        stage_name: &str,
        request: &AdmissionRequest,
        hard_timeout: Option<std::time::Duration>,
    ) -> crate::broker::host_admission::AdmissionQuery {
        let (estimate, cp_ms) = self
            .plan_facts
            .get(idx as usize)
            .cloned()
            .unwrap_or((None, None));
        crate::broker::host_admission::AdmissionQuery::new(self.job_id.clone(), idx, stage_name)
            .with_label(request.host_label.clone())
            .with_step(request.host_step.clone())
            .with_needs(request.host_needs.clone())
            .with_class(self.class)
            .with_meta(if request.preemptible {
                self.ticket_meta
                    .clone()
                    .with_preemptible(true)
                    .with_drain(request.drain)
            } else {
                self.ticket_meta.clone()
            })
            .with_estimate(estimate)
            .with_cp_ms(cp_ms)
            .with_timeout_ms(hard_timeout.map(|t| u64::try_from(t.as_millis()).unwrap_or(u64::MAX)))
            .with_parent(crate::broker::nested::parent_lease().map(|p| p.parent))
    }

    pub(super) fn training_io_node(&self, node_id: NodeId) -> Option<ResolvedTrainingIoNode> {
        self.training_io_profiles
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&node_id)
            .cloned()
    }

    /// Install a fully-resolved batch for fresh global node ids. No caller can
    /// update an existing entry: one node receives one immutable profile for
    /// its whole cache/admission/execution lifecycle.
    pub(super) fn install_training_io_profiles(
        &self,
        profiles: impl IntoIterator<Item = (NodeId, ResolvedTrainingIoNode)>,
    ) -> Result<(), PlanError> {
        let profiles: Vec<_> = profiles.into_iter().collect();
        let mut selected = self
            .training_io_profiles
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((node_id, _)) = profiles
            .iter()
            .find(|(node_id, _)| selected.contains_key(node_id))
        {
            return Err(PlanError::Other(format!(
                "training I/O profile for runtime node {node_id} was already resolved"
            )));
        }
        selected.extend(profiles);
        Ok(())
    }

    pub(super) fn training_io_snapshot(&self) -> HashMap<NodeId, ResolvedTrainingIoNode> {
        self.training_io_profiles
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

/// A REPLACEABLE per-node kill token (#4 / S1). Shared between the coordinator
/// (which fires it on a divergence/targeted kill) and `run_node` (which derives
/// each attempt's `stage_cancel` from it). A plain `CancellationToken` can never
/// be un-cancelled, so a DIVERGENCE kill — which must let the node RETRY — would
/// otherwise poison every later attempt. The slot lets `run_node` swap in a
/// fresh token (a child of the plan token) for the next attempt after a
/// divergence kill, while the coordinator still targets the CURRENT token for a
/// second divergence or a plan cancel. The `Mutex` is held only for a token
/// clone/swap — never across an `.await`. Without a divergence retry the slot
/// holds one token for the node's whole life → identical to the prior single
/// `CancellationToken`.
#[derive(Clone)]
pub(super) struct KillSlot(pub(super) Arc<std::sync::Mutex<CancellationToken>>);

impl KillSlot {
    pub(super) fn new(tok: CancellationToken) -> Self {
        KillSlot(Arc::new(std::sync::Mutex::new(tok)))
    }
    /// The CURRENT live token (clone). Cheap; lock held only for the clone.
    pub(super) fn current(&self) -> CancellationToken {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
    /// Did the current token fire?
    pub(super) fn is_cancelled(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_cancelled()
    }
    /// Cancel the current token (coordinator's kill).
    pub(super) fn cancel(&self) {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).cancel();
    }
    /// Swap in a fresh token (run_node re-arm before a divergence retry), so the
    /// next attempt is not poisoned by the prior kill but is STILL killable by
    /// the coordinator. Rooted at the plan token so a plan cancel still reaches it.
    pub(super) fn rearm(&self, plan: &CancellationToken) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = plan.child_token();
    }
}

/// Everything one node needs to run, snapshotted by the coordinator
/// (which alone reads the `outputs`/`logical_outputs` maps). Owned /
/// Arc fields so the task can move to another tokio worker thread.
pub(super) struct NodeTask {
    pub(super) node_id: NodeId,
    /// Position in topo order — STABLE across executors and runs, so
    /// status consumers key on it (never on event arrival order).
    pub(super) node_idx: u32,
    pub(super) stage: Arc<dyn StageDyn>,
    pub(super) args: serde_json::Value,
    pub(super) canon_args: Vec<u8>,
    pub(super) input: ErasedArtifact,
    /// Portable identities of predecessor outputs. Kept distinct from
    /// `input_hash`, which is the folded logical digest used by invocation keys.
    pub(super) input_content_ids: Vec<ArtifactContentId>,
    /// Logical predecessor identity used only for deterministic invocation keys.
    pub(super) input_hash: ContentHash,
    pub(super) key: InvocationKey,
    /// Cache artifact already decoded by cache-aware ready-queue probing. The
    /// parallel executor carries it into `run_node` so a warm node is read once
    /// and can short-circuit before optional remote dispatch.
    pub(super) prepared_cache_hit: Option<Arc<CacheHit>>,
    /// Resolved retry policy + timeout (node override, else stage const).
    pub(super) retry: crate::framework::retry::RetryPolicy,
    pub(super) timeout: crate::framework::retry::StageTimeout,
    /// Per-node kill SLOT (#4 / S1). Holds a CHILD of the plan token, so a
    /// plan-wide cancel still propagates here, but the coordinator can ALSO fire
    /// it alone to kill THIS node's branch (KILL-on-NaN) without touching
    /// siblings. A divergence kill re-arms it with a fresh token so the node can
    /// retry. With no control policy it holds one token for the node's whole life
    /// → behaviour is identical to the pre-#4 single-token path.
    pub(super) node_cancel: KillSlot,
    /// Present only for an optimizer-witnessed, runtime-admitted map parent.
    /// The stage must explicitly emit manifest-indexed items through this
    /// semantic lane; ordinary/default-off tasks retain `None`.
    pub(super) pipeline_emitter: Option<crate::framework::stage::PipelineEmitter>,
    /// The node's general-runner control (needs, launch, cache policy).
    pub(super) control: crate::framework::plan::NodeControl,
    /// The node's partition, for re-keying after cache extras.
    pub(super) partition: Option<blut_types::partition::PartitionKey>,
    /// The node's bound seed (`PlanNode::seed`): part of its key, and handed
    /// to the stage as `StageContext::seed`.
    pub(super) seed: Option<u64>,
}

/// A node's result, fed back to the coordinator to advance scheduling.
pub(super) struct NodeOutcome {
    pub(super) node_id: NodeId,
    pub(super) output: ErasedArtifact,
    /// Present only on the fused fast path. The next stage consumes this box
    /// directly instead of decoding `output` through bincode again.
    pub(super) in_process_output: Option<InProcessArtifact>,
    pub(super) content_id: ArtifactContentId,
    pub(super) logical: ContentHash,
    pub(super) cache_hit: bool,
    /// The cache key the node ran under, once its reads salted it
    /// (`cache::salted_with_reads`): a speculative run's output is
    /// published under this key, as the node's own run would publish it,
    /// never under the key it was planned with.
    pub(super) key: InvocationKey,
}

pub(super) struct StageRunOutput {
    pub(super) erased: ErasedArtifact,
    pub(super) in_process: Option<InProcessArtifact>,
}

#[cfg(not(feature = "p2p"))]
pub(super) type AttemptRunResult = Result<
    (
        StageRunOutput,
        Option<ArtifactContentId>,
        Option<LocalExecutionAdapter>,
    ),
    StageError,
>;

/// How often a running node of a launcher that runs the plan off this
/// machine (slurm, ray, cloud) asks whether its job's bytes may still leave
/// (docs/EXPORT_BOUNDARY.md §4.2, §4.4).
pub(super) const WITHDRAW_POLL: std::time::Duration = std::time::Duration::from_secs(2);

/// How long a withdrawn node is given to stop once it is told to.
const WITHDRAW_GRACE: std::time::Duration = std::time::Duration::from_secs(30);

/// Why [`withdraw_when_closed`] stopped waiting for a node.
#[derive(Debug)]
pub(super) struct Withdrawn;

/// Run `run_fut`, a node a launcher sends off this machine (a stage that
/// submits itself to a cluster, or an attempt an adapter placed on a cloud
/// queue), and withdraw it once `check` (its job's custody, with the
/// restriction epoch settled) says its bytes may no longer leave: a job
/// tightened, revoked or restricted in the registry while the node runs
/// there. The node is told to stop (`stage_cancel`: a stage stops its
/// cluster job, an adapter cancels its queued or running job, and the
/// executor cancels a Slurm job of the node), given [`WITHDRAW_GRACE`] to do
/// so, and the answer is [`Withdrawn`]. With no `check` (a job with no
/// recorded custody, which never runs off the box), `run_fut` runs as it
/// is.
pub(super) async fn withdraw_when_closed<F: std::future::Future>(
    run_fut: F,
    check: Option<Arc<dyn crate::custody::gate::LeaveCheck>>,
    stage_cancel: &CancellationToken,
    poll: std::time::Duration,
) -> Result<F::Output, Withdrawn> {
    let Some(check) = check else {
        return Ok(run_fut.await);
    };
    tokio::pin!(run_fut);
    let mut tick = tokio::time::interval(poll);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // The first tick is now: the node-start gate has just asked.
    tick.tick().await;
    loop {
        tokio::select! {
            res = &mut run_fut => return Ok(res),
            _ = tick.tick() => {
                if crate::custody::gate::may_leave_off_thread(check.clone()).await {
                    continue;
                }
                stage_cancel.cancel();
                let _ = tokio::time::timeout(WITHDRAW_GRACE, &mut run_fut).await;
                return Err(Withdrawn);
            }
        }
    }
}

/// [`withdraw_when_closed`] for a stage run: withdrawn, the node fails with
/// the refusal `what` says, not to be retried.
pub(super) async fn withdrawn_when_closed<T>(
    run_fut: impl std::future::Future<Output = Result<T, StageError>>,
    check: Option<Arc<dyn crate::custody::gate::LeaveCheck>>,
    stage_cancel: &CancellationToken,
    poll: std::time::Duration,
    what: impl FnOnce() -> String,
) -> Result<T, StageError> {
    withdraw_when_closed(run_fut, check, stage_cancel, poll)
        .await
        .unwrap_or_else(|Withdrawn| Err(crate::broker::placement::refusal(what())))
}

/// The leave check a node this machine drives is watched by while it runs:
/// its job's recorded custody when the launcher runs the plan off this
/// machine (slurm, ray, cloud: the stage sends itself to the cluster), none
/// when the node runs here.
pub(super) fn launched_off_box_check(
    env: &NodeEnv,
) -> Option<Arc<dyn crate::custody::gate::LeaveCheck>> {
    env.launch_target
        .runs_plan_off_box()
        .then(|| placed_off_box_check(env))
        .flatten()
}

/// The leave check a node placed off this machine (by an execution adapter:
/// a mesh peer, a cloud queue; or on an SSH host) is watched by while it
/// runs there: its job's recorded custody, whatever the plan's launcher.
pub(super) fn placed_off_box_check(
    env: &NodeEnv,
) -> Option<Arc<dyn crate::custody::gate::LeaveCheck>> {
    env.custody
        .run()
        .cloned()
        .map(|run| run as Arc<dyn crate::custody::gate::LeaveCheck>)
}

/// The refusal a withdrawn node fails with; `how` says how it runs off
/// this machine.
pub(super) fn withdrawn_refusal(idx: u32, stage_name: &str, how: &str) -> String {
    format!(
        "node {idx} ({stage_name}): {how} runs it off this machine and its job's custody is \
         no longer Open; it was withdrawn"
    )
}

/// Bound one stage attempt by an optional soft/hard timeout (D2). With
/// neither set, awaits the run directly. The SOFT deadline fires
/// `stage_cancel` (cooperative wind-down — a Python trainer SIGTERMs its
/// child); a run that then returns is FAILED with `Timeout` (its output
/// exceeded budget and must not be promoted). The HARD deadline drops
/// the run future (its `kill_on_drop` subprocess is reaped) and returns
/// `Timeout`.
///
/// Pause (#142): `pause` watches the node's pause record and reports
/// `StagePaused` / `StageResumed`. Time spent paused does not count: both
/// deadlines move by the paused total and neither fires while the node is
/// paused. `plan_deadline` stays wall-clock: the hard deadline never moves
/// past it, paused or not. `elapsed` in a `Timeout` is the unpaused time.
pub(super) async fn run_with_timeout<T>(
    run_fut: impl std::future::Future<Output = Result<T, StageError>>,
    stage_cancel: &CancellationToken,
    soft: Option<std::time::Duration>,
    hard: Option<std::time::Duration>,
    started: Instant,
    plan_deadline: Option<Instant>,
    mut pause: crate::pause::NodePause,
) -> Result<T, StageError> {
    tokio::pin!(run_fut);
    pause.start(Instant::now());
    let active = |pause: &crate::pause::NodePause| {
        let now = Instant::now();
        now.saturating_duration_since(started)
            .saturating_sub(pause.paused_total(now))
    };
    let mut soft_fired = false;
    loop {
        let shift = pause.paused_total(Instant::now());
        let paused = pause.is_paused();
        let soft_at = soft
            .filter(|_| !paused && !soft_fired)
            .map(|d| started + d + shift);
        let hard_at = match hard {
            None => None,
            Some(_) if paused => plan_deadline,
            Some(d) => Some(
                plan_deadline.map_or(started + d + shift, |plan| (started + d + shift).min(plan)),
            ),
        };
        tokio::select! {
            res = &mut run_fut => {
                return if soft_fired {
                    Err(StageError::Timeout { limit: soft.unwrap(), elapsed: active(&pause) })
                } else {
                    res
                };
            }
            _ = sleep_until_opt(soft_at), if soft_at.is_some() => {
                soft_fired = true;
                stage_cancel.cancel();
            }
            _ = sleep_until_opt(hard_at), if hard_at.is_some() => {
                return Err(StageError::Timeout {
                    limit: hard.unwrap(),
                    elapsed: active(&pause),
                });
            }
            () = pause.next() => {}
        }
    }
}

/// Sleep until `at`, or never (pending) when `None` — lets a
/// `tokio::select!` branch be a no-op for an unset deadline.
pub(super) async fn sleep_until_opt(at: Option<Instant>) {
    match at {
        Some(t) => tokio::time::sleep_until(tokio::time::Instant::from_std(t)).await,
        None => std::future::pending::<()>().await,
    }
}
