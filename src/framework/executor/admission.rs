// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Resource admission: requests, leases, in-process fast paths, fusion
//! admission and host-admission asks.

use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct AdmissionRequest {
    pub(super) resources: Vec<Resource>,
    pub(super) gpu: Option<crate::broker::gpu::GpuRequest>,
    pub(super) memory_gib: u32,
    /// What host admission (#138) is asked for: the node's declared needs,
    /// else needs derived from the stage's resource envelope.
    pub(super) host_needs: blut_types::admission::ResourceNeeds,
    /// The node's label for queue views.
    pub(super) host_label: Option<String>,
    /// The node's identity for memory admission (P14,
    /// `broker::mem_admit::node_identity`); `None` outside a plan task.
    pub(super) host_step: Option<String>,
    /// The node may give its GPU back by checkpointing and exiting
    /// ([`Stage::preemptible`](crate::framework::stage::Stage::preemptible));
    /// its ticket says so.
    pub(super) preemptible: bool,
    /// It can also stop at its next checkpoint when asked
    /// ([`Stage::drains`](crate::framework::stage::Stage::drains)), with a
    /// checkpoint slot to stop into; its ticket says so.
    pub(super) drain: bool,
}

impl AdmissionRequest {
    pub(super) fn for_stage(
        stage: &dyn StageDyn,
        args: &serde_json::Value,
        memory_budget_gib: u32,
        profile: Option<&crate::framework::async_io::TrainingIoProfile>,
        explicit_needs: Option<&blut_types::admission::ResourceNeeds>,
        cpu_admission: bool,
    ) -> Result<Self, String> {
        let host_label = stage.node_label_erased(args);
        if let Some(needs) = explicit_needs {
            return Self::for_explicit_needs(
                stage,
                needs,
                memory_budget_gib,
                host_label,
                cpu_admission,
            );
        }
        let host_needs = blut_types::admission::ResourceNeeds::from_envelope(
            &stage.resource_envelope(args),
            stage.resources().contains(&Resource::Gpu),
            stage.cpu_cores(),
        );
        let mut resources: Vec<Resource> = stage
            .resources()
            .iter()
            .copied()
            .filter(|resource| *resource != Resource::Gpu)
            .collect();
        resources.sort();
        if profile.is_none() {
            // A stage that declares no profile keeps the exact historical
            // admission behavior. ADR 0103's fail-closed byte envelope applies
            // only after a cookbook opts into the new profile contract.
            return Ok(Self {
                resources,
                gpu: stage
                    .resources()
                    .contains(&Resource::Gpu)
                    .then(|| stage.gpu_request(args)),
                memory_gib: stage.memory_gib_for(args).min(memory_budget_gib),
                host_needs,
                host_label,
                host_step: None,
                preemptible: false,
                drain: false,
            });
        }
        let base_bytes = profile.map_or_else(
            || u64::from(stage.memory_gib_for(args)) * crate::broker::footprint::GIB,
            |profile| profile.sync_base_bytes,
        );
        let overhead_bytes = profile.map_or(0, |profile| profile.billed_overhead_bytes);
        let total_bytes = base_bytes
            .checked_add(overhead_bytes)
            .ok_or_else(|| format!("stage '{}' memory envelope overflow", stage.name()))?;
        let memory_gib = total_bytes
            .checked_add(crate::broker::footprint::GIB - 1)
            .ok_or_else(|| format!("stage '{}' rounded memory envelope overflow", stage.name()))?
            / crate::broker::footprint::GIB;
        let memory_gib = u32::try_from(memory_gib)
            .map_err(|_| format!("stage '{}' memory envelope exceeds u32 GiB", stage.name()))?;
        if memory_gib > memory_budget_gib {
            return Err(format!(
                "stage '{}' memory envelope {memory_gib} GiB exceeds memory budget {memory_budget_gib} GiB",
                stage.name()
            ));
        }
        Ok(Self {
            resources,
            gpu: stage
                .resources()
                .contains(&Resource::Gpu)
                .then(|| stage.gpu_request(args)),
            memory_gib,
            host_needs,
            host_label,
            host_step: None,
            preemptible: false,
            drain: false,
        })
    }

    /// The in-process envelope of a node that declares its needs (#138,
    /// P138-exec). The declaration replaces the stage's own resource
    /// declarations for CPU, RAM and GPU, as it does for host admission:
    /// - CPU, when `cpu_admission` is on (`[queue.admission] cpu` for the
    ///   job's class): `ceil(cpu_millis / 1000)` permits, at least one, as
    ///   that many repeated `Resource::Cpu` entries (repeated entries are
    ///   repeated permits, as in `combine_pipeline`). Off (the default), the
    ///   stage's own `Resource::Cpu` declarations are kept and `cpu=` takes
    ///   no permit and is never "more than the executor has": like host
    ///   admission, the executor leaves the CPU to the kernel;
    /// - RAM: `ceil(ram_bytes / GiB)` memory permits, which replaces the
    ///   stage's `MEMORY_GIB` and any training-I/O profile envelope;
    /// - GPU: `gpu.count` devices with `gpu.min_vram_mib` each, none for zero.
    ///
    /// The stage's network and disk declarations are kept. A need that can
    /// never fit is an error naming both numbers, instead of a wait that never
    /// ends.
    pub(super) fn for_explicit_needs(
        stage: &dyn StageDyn,
        needs: &blut_types::admission::ResourceNeeds,
        memory_budget_gib: u32,
        host_label: Option<String>,
        cpu_admission: bool,
    ) -> Result<Self, String> {
        let cpu_permits = needs.cpu_millis.div_ceil(1000).max(1);
        // The size ExecCtx::new gives the Cpu semaphore. A tokio semaphore
        // does not report its size, so a library caller that resizes it with
        // `with_resource_limit` is not checked here.
        let cpu_capacity = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        if cpu_admission && cpu_permits as usize > cpu_capacity {
            return Err(format!(
                "stage '{}' needs {cpu_permits} CPU cores but the executor has {cpu_capacity} CPU permits",
                stage.name()
            ));
        }
        let memory_gib = needs.ram_bytes.div_ceil(crate::broker::footprint::GIB);
        let memory_gib = u32::try_from(memory_gib)
            .ok()
            .filter(|gib| *gib <= memory_budget_gib)
            .ok_or_else(|| {
                format!(
                    "stage '{}' needs {memory_gib} GiB RAM but the memory budget is {memory_budget_gib} GiB",
                    stage.name()
                )
            })?;
        let mut resources: Vec<Resource> = if cpu_admission {
            stage
                .resources()
                .iter()
                .copied()
                .filter(|resource| !matches!(resource, Resource::Gpu | Resource::Cpu))
                .chain(std::iter::repeat_n(Resource::Cpu, cpu_permits as usize))
                .collect()
        } else {
            stage
                .resources()
                .iter()
                .copied()
                .filter(|resource| !matches!(resource, Resource::Gpu))
                .collect()
        };
        resources.sort();
        let gpu = (needs.gpu.count > 0).then(|| crate::broker::gpu::GpuRequest {
            count: needs.gpu.count,
            min_vram_mib: needs.gpu.min_vram_mib,
            ..crate::broker::gpu::GpuRequest::default()
        });
        Ok(Self {
            resources,
            gpu,
            memory_gib,
            host_needs: needs.clone(),
            host_label,
            host_step: None,
            preemptible: false,
            drain: false,
        })
    }

    pub(super) fn for_task(task: &NodeTask, env: &NodeEnv) -> Result<Self, String> {
        let selected = env.training_io_node(task.node_id);
        let mut request = Self::for_stage(
            task.stage.as_ref(),
            &task.args,
            env.memory_budget_gib,
            selected.as_ref().map(|selected| &selected.profile),
            task.control.needs.as_ref(),
            env.node_cpu_admission,
        )?;
        request.host_step = Some(crate::broker::mem_admit::node_identity(
            &env.recipe_name,
            task.node_idx,
            task.stage.name(),
            &task.canon_args,
        ));
        request.preemptible = task.stage.preemptible_erased(&task.args);
        // Only a stage that gets its handoff files can drain: it drains, and
        // it has a checkpoint slot (executor::release::ReleaseWatch).
        request.drain = request.preemptible
            && env.checkpoint_root.is_some()
            && task.stage.checkpoint_slot_erased(&task.args)
            && task.stage.drains_erased(&task.args);
        Ok(request)
    }

    pub(super) fn for_chain(
        nodes: &[crate::framework::plan::PlanNode],
        memory_budget_gib: u32,
        cpu_admission: bool,
    ) -> Option<Self> {
        let request_for = |node: &crate::framework::plan::PlanNode| {
            Self::for_stage(
                node.stage.as_ref(),
                &node.args,
                memory_budget_gib,
                None,
                node.control.needs.as_ref(),
                cpu_admission,
            )
            .ok()
        };
        let mut requests = nodes.iter().map(request_for);
        let first = requests.next()??;
        // A chain-wide union would reserve resources for a later node before
        // its input-dependent cache lookup is possible. If that node is warm,
        // fusion could block or fail on a GPU/network/memory envelope it never
        // uses. The first conservative slice therefore fuses only identical
        // envelopes; one shared grant is then exactly what every miss would
        // have requested, never a synthetic or premature superset.
        requests
            .all(|request| request.as_ref() == Some(&first))
            .then_some(first)
    }

    /// Exact simultaneous parent + one-consumer envelope for ADR 0102's
    /// conservative pipeline lane. V1 declines GPU stages because one combined
    /// heterogeneous device grant cannot be divided into truthful per-stage
    /// `StageContext` assignments. Repeated CPU/network/disk resources are
    /// retained as repeated semaphore permits, and memory is summed checked.
    pub(super) fn combine_pipeline(
        mut parent: Self,
        child: Self,
        memory_budget_gib: u32,
    ) -> Option<Self> {
        if parent.gpu.is_some() || child.gpu.is_some() {
            return None;
        }
        parent.resources.extend(child.resources);
        parent.resources.sort();
        parent.memory_gib = parent.memory_gib.checked_add(child.memory_gib)?;
        parent.host_needs.cpu_millis = parent
            .host_needs
            .cpu_millis
            .checked_add(child.host_needs.cpu_millis)?;
        parent.host_needs.ram_bytes = parent
            .host_needs
            .ram_bytes
            .checked_add(child.host_needs.ram_bytes)?;
        (parent.memory_gib <= memory_budget_gib).then_some(parent)
    }
}

pub(super) struct AdmissionLease {
    pub(super) resources: Vec<tokio::sync::OwnedSemaphorePermit>,
    pub(super) gpu: Option<crate::broker::gpu::GpuGrant>,
    pub(super) _memory: Option<tokio::sync::OwnedSemaphorePermit>,
    /// The host admission lease (#138), released when this lease drops.
    pub(super) host: Option<crate::broker::host_admission::HostLease>,
    /// Signalled once this lease gives permits back, so nodes waiting in
    /// `acquire_admission` retry at once (#138, P138-exec). Only granted
    /// leases carry it: a failed try's rollback must not wake the other
    /// waiters, or two waiters would wake each other in a loop.
    pub(super) released: Option<Arc<tokio::sync::Notify>>,
}

impl AdmissionLease {
    pub(super) fn empty() -> Self {
        Self {
            resources: Vec::new(),
            gpu: None,
            _memory: None,
            host: None,
            released: None,
        }
    }

    pub(super) fn release_non_gpu_resources(&mut self) {
        if self.resources.is_empty() {
            return;
        }
        self.resources.clear();
        if let Some(released) = &self.released {
            released.notify_waiters();
        }
    }
}

impl Drop for AdmissionLease {
    fn drop(&mut self) {
        // Give everything back first, then signal: a waiter woken by the
        // notify must find the permits already free.
        self.resources.clear();
        self.gpu.take();
        self._memory.take();
        self.host.take();
        if let Some(released) = self.released.take() {
            released.notify_waiters();
        }
    }
}

/// Try to acquire a complete speculative envelope without waiting or emitting
/// normal lifecycle events. Any failed component drops all earlier permits
/// before returning `None`.
pub(super) fn try_acquire_admission_from(
    request: &AdmissionRequest,
    resources: &HashMap<Resource, Arc<tokio::sync::Semaphore>>,
    gpu_scheduler: &crate::broker::gpu::GpuScheduler,
    memory: &Arc<tokio::sync::Semaphore>,
) -> Option<AdmissionLease> {
    try_in_process(request, resources, gpu_scheduler, memory, true).ok()
}

/// [`try_acquire_admission_from`] for the pipelined and speculative
/// pre-acquire paths. A granted lease signals `NodeEnv::admission_notify`
/// when it gives its permits back, as `acquire_admission`'s grants do, so a
/// node waiting for those permits retries at once instead of at its next
/// `ADMISSION_RETRY_TICK`.
pub(super) fn try_preacquire_admission(
    request: &AdmissionRequest,
    env: &NodeEnv,
) -> Option<AdmissionLease> {
    let mut lease = try_acquire_admission_from(request, &env.resources, &env.gpu, &env.memory)?;
    lease.released = Some(env.admission_notify.clone());
    Some(lease)
}

/// Why one in-process try failed: the first part of the envelope that was
/// not free, or a closed semaphore.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum InProcessMiss {
    Resource(Resource),
    Gpu,
    Memory,
    Closed(&'static str),
}

/// One all-or-nothing try at an in-process envelope (#138, P138-exec): the
/// resource semaphores, then the GPU, then memory, never waiting. At the first
/// part that is not free every permit already taken drops before this
/// returns, so a failed try holds nothing. A resource with no semaphore is a
/// miss when `unknown_is_miss` (the speculative rule) and free otherwise
/// (`acquire_admission`'s historical rule).
pub(super) fn try_in_process(
    request: &AdmissionRequest,
    resources: &HashMap<Resource, Arc<tokio::sync::Semaphore>>,
    gpu_scheduler: &crate::broker::gpu::GpuScheduler,
    memory: &Arc<tokio::sync::Semaphore>,
    unknown_is_miss: bool,
) -> Result<AdmissionLease, InProcessMiss> {
    use tokio::sync::TryAcquireError;
    let mut permits = Vec::with_capacity(request.resources.len());
    for &resource in &request.resources {
        let Some(semaphore) = resources.get(&resource) else {
            if unknown_is_miss {
                return Err(InProcessMiss::Resource(resource));
            }
            continue;
        };
        let permit = semaphore
            .clone()
            .try_acquire_owned()
            .map_err(|error| match error {
                TryAcquireError::Closed => InProcessMiss::Closed("resource"),
                TryAcquireError::NoPermits => InProcessMiss::Resource(resource),
            })?;
        permits.push(permit);
    }

    let gpu = match request.gpu {
        Some(request) => Some(
            gpu_scheduler
                .try_acquire(request)
                .ok_or(InProcessMiss::Gpu)?,
        ),
        None => None,
    };
    let memory = match request.memory_gib {
        0 => None,
        count => Some(memory.clone().try_acquire_many_owned(count).map_err(
            |error| match error {
                TryAcquireError::Closed => InProcessMiss::Closed("memory"),
                TryAcquireError::NoPermits => InProcessMiss::Memory,
            },
        )?),
    };

    Ok(AdmissionLease {
        resources: permits,
        gpu,
        _memory: memory,
        host: None,
        released: None,
    })
}

/// Every part of `request` that looks short right now, `first` (the part the
/// failed try stopped at) included. Read from free counts without taking
/// anything, so it is a report for status events, not a decision.
pub(super) fn in_process_misses(
    request: &AdmissionRequest,
    env: &NodeEnv,
    first: InProcessMiss,
) -> Vec<InProcessMiss> {
    let mut misses = vec![first];
    let mut wanted: Vec<(Resource, usize)> = Vec::new();
    for &resource in &request.resources {
        match wanted.iter_mut().find(|(seen, _)| *seen == resource) {
            Some((_, count)) => *count += 1,
            None => wanted.push((resource, 1)),
        }
    }
    for (resource, count) in wanted {
        if env
            .resources
            .get(&resource)
            .is_some_and(|semaphore| semaphore.available_permits() < count)
        {
            misses.push(InProcessMiss::Resource(resource));
        }
    }
    if let Some(gpu) = request.gpu {
        let need = (gpu.count.max(1) as usize).min(env.gpu.device_count());
        if env.gpu.available_device_count() < need {
            misses.push(InProcessMiss::Gpu);
        }
    }
    if request.memory_gib > 0 && env.memory.available_permits() < request.memory_gib as usize {
        misses.push(InProcessMiss::Memory);
    }
    let mut seen = HashSet::new();
    misses.retain(|miss| seen.insert(*miss));
    misses
}

/// The hold reasons a node waiting on in-process permits reports when its
/// wait runs out.
pub(super) fn in_process_holds(
    request: &AdmissionRequest,
    env: &NodeEnv,
    misses: &[InProcessMiss],
) -> Vec<blut_types::admission::HoldReason> {
    use blut_types::admission::{HoldKind, HoldReason};
    misses
        .iter()
        .filter_map(|miss| {
            let hold = HoldReason::new("executor", HoldKind::Capacity);
            Some(match *miss {
                InProcessMiss::Resource(resource) => {
                    let wanted = request
                        .resources
                        .iter()
                        .filter(|&&item| item == resource)
                        .count();
                    let free = env
                        .resources
                        .get(&resource)
                        .map_or(0, |semaphore| semaphore.available_permits());
                    hold.with_resource(resource.tag())
                        .with_current(free as f64)
                        .with_limit(">=", wanted as f64)
                        .with_reason("free in-process permits")
                }
                InProcessMiss::Gpu => {
                    let wanted = request.gpu.map_or(1, |gpu| gpu.count.max(1));
                    hold.with_resource("gpu")
                        .with_current(env.gpu.available_device_count() as f64)
                        .with_limit(">=", f64::from(wanted))
                        .with_reason("free in-process GPU devices")
                }
                InProcessMiss::Memory => hold
                    .with_resource("memory")
                    .with_current(env.memory.available_permits() as f64)
                    .with_limit(">=", f64::from(request.memory_gib))
                    .with_unit("G")
                    .with_reason("free in-process memory budget"),
                InProcessMiss::Closed(_) => return None,
            })
        })
        .collect()
}

/// Whether a speculative request can fit after reserving every ordinary
/// in-flight request against the permits visible right now.
///
/// Ordinary tasks acquire after their authoritative cache lookup, so merely
/// spawning one does not immediately move the underlying semaphores. Counting
/// its full envelope here prevents optional work from taking that unclaimed
/// capacity first. A task that already owns permits is conservatively counted
/// twice (once in `available_permits`, once here); that may decline speculation
/// but can never delay ordinary work.
pub(super) fn admission_is_spare_after_ordinary(
    candidate: &AdmissionRequest,
    ordinary: &HashMap<NodeId, AdmissionRequest>,
    resources: &HashMap<Resource, Arc<tokio::sync::Semaphore>>,
    gpu: &crate::broker::gpu::GpuScheduler,
    memory: &tokio::sync::Semaphore,
) -> bool {
    let candidate_resources: HashSet<Resource> = candidate.resources.iter().copied().collect();
    for resource in candidate_resources {
        let Some(semaphore) = resources.get(&resource) else {
            return false;
        };
        let candidate_need = candidate
            .resources
            .iter()
            .filter(|&&item| item == resource)
            .count();
        let ordinary_need: usize = ordinary
            .values()
            .map(|request| {
                request
                    .resources
                    .iter()
                    .filter(|&&item| item == resource)
                    .count()
            })
            .sum();
        if semaphore.available_permits() < ordinary_need.saturating_add(candidate_need) {
            return false;
        }
    }

    if let Some(request) = candidate.gpu {
        // A count-only shadow cannot reserve the right devices on a
        // heterogeneous box: a permissive speculative request could otherwise
        // take the sole high-VRAM device before an ordinary request reaches
        // authoritative admission. Optional work may always decline, so keep
        // the ordinary path dominant until a residual-device reservation can be
        // acquired atomically with the speculative grant.
        if ordinary.values().any(|request| request.gpu.is_some()) {
            return false;
        }
        let capacity = gpu.device_count();
        let effective_need = |count: u32| (count.max(1) as usize).min(capacity);
        let candidate_need = effective_need(request.count);
        if gpu.available_device_count() < candidate_need {
            return false;
        }
    }

    if candidate.memory_gib > 0 {
        let ordinary_need: usize = ordinary
            .values()
            .map(|request| request.memory_gib as usize)
            .sum();
        if memory.available_permits() < ordinary_need.saturating_add(candidate.memory_gib as usize)
        {
            return false;
        }
    }

    true
}

pub(super) struct FusionAdmission {
    pub(super) request: AdmissionRequest,
    pub(super) lease: Option<AdmissionLease>,
}

impl FusionAdmission {
    pub(super) fn new(request: AdmissionRequest) -> Self {
        Self {
            request,
            lease: None,
        }
    }

    pub(super) async fn ensure_acquired(
        &mut self,
        env: &NodeEnv,
        idx: u32,
        stage_name: &str,
        hard_timeout: Option<std::time::Duration>,
    ) -> Result<&AdmissionLease, NodeFailure> {
        if self.lease.is_none() {
            self.lease =
                Some(acquire_admission(&self.request, env, idx, stage_name, hard_timeout).await?);
        }
        Ok(self.lease.as_ref().expect("fusion admission initialized"))
    }
}

/// How long a node short of in-process permits sleeps before it tries again
/// when no lease release wakes it first. Every granted lease, the speculative
/// and pipelined pre-acquired ones included (`try_preacquire_admission`),
/// signals its release, so the tick is only a fallback.
pub(super) const ADMISSION_RETRY_TICK: std::time::Duration = std::time::Duration::from_secs(1);

/// Admit one node: all of its in-process permits at once, then the host.
///
/// Ordering (#138, P138-exec):
/// 1. One all-or-nothing try at the whole in-process envelope (resource
///    semaphores, GPU, memory; `try_in_process`). A miss takes nothing, so a
///    node never holds some permits while it waits for others, and two nodes
///    whose needs cross cannot deadlock. Each resource the node waits on is
///    reported with one `StageBlocked` per wait; without a host layer, a node
///    that reported one emits `StageAdmitted` (no grant) when it is granted.
/// 2. Only with every in-process permit in hand is the host layer asked; the
///    node is filed with the host once, at its first ask. Admit: the host lease
///    joins the in-process lease and the node runs. Hold: the in-process
///    permits go back before the node waits, so a node held by the host never
///    keeps local permits from the plan's other nodes. Refuse: the node fails.
/// 3. The wait ends on a release (`NodeEnv::admission_notify`, signalled when
///    a granted lease gives permits back), after the host's poll interval
///    (held by the host) or `ADMISSION_RETRY_TICK` (short in process), on
///    cancel or at the plan deadline. Then back to 1.
///
/// `admission_wait` bounds the time from the node's first host ask to its
/// grant, as `ExecCtx::admission_wait` documents it (a wait for host
/// admission): before that first ask the node waits for permits its own
/// plan's nodes hold, which is scheduling and runs until cancel or the
/// deadline, as it always has. On expiry the node is withdrawn from the host
/// and fails with `PlanError::NotAdmitted`. Without a host layer
/// `admission_wait` is not consulted.
///
/// Retries are not fair: a node that needs many permits may wait while
/// smaller nodes keep taking them, but it runs once they are done.
pub(super) async fn acquire_admission(
    request: &AdmissionRequest,
    env: &NodeEnv,
    idx: u32,
    stage_name: &str,
    hard_timeout: Option<std::time::Duration>,
) -> Result<AdmissionLease, NodeFailure> {
    let mut host = env
        .host_admission
        .clone()
        .map(|layer| HostAsk::new(layer, request, env, idx, stage_name, hard_timeout));
    let mut blocked: HashSet<Resource> = HashSet::new();
    let mut gpu_checked = false;
    let asked = Instant::now();
    loop {
        // Registered before the try, so a release between the try and the
        // wait below still wakes this node.
        let released = env.admission_notify.notified();
        tokio::pin!(released);
        released.as_mut().enable();

        let (pause, holds) =
            match try_in_process(request, &env.resources, &env.gpu, &env.memory, false) {
                Ok(mut lease) => {
                    let Some(host) = host.as_mut() else {
                        // A wait that reported `StageBlocked` ends here. Say so,
                        // or status readers keep the node blocked until it ends.
                        // With a host layer the host's own `StageAdmitted` or
                        // `StageHeld` does this.
                        if !blocked.is_empty() {
                            env.status.emit(StageEvent::StageAdmitted {
                                node_idx: idx,
                                stage_name: stage_name.to_string(),
                                waited_ms: u64::try_from(asked.elapsed().as_millis())
                                    .unwrap_or(u64::MAX),
                                grant: None,
                                profile: None,
                            });
                        }
                        lease.released = Some(env.admission_notify.clone());
                        return Ok(lease);
                    };
                    // On a hold or an error the in-process permits drop here
                    // without signalling: they were never granted, and a
                    // signal would wake the other held nodes into asking the
                    // host again, round after round.
                    match host.ask(env, idx, stage_name).await? {
                        HostAnswer::Admit(host_lease) => {
                            lease.host = Some(host_lease);
                            lease.released = Some(env.admission_notify.clone());
                            return Ok(lease);
                        }
                        HostAnswer::Hold => {
                            drop(lease);
                            (host.layer.poll_interval(), host.last_holds.clone())
                        }
                    }
                }
                Err(InProcessMiss::Closed(what)) => {
                    if let Some(host) = &host {
                        host.withdraw().await;
                    }
                    return Err(NodeFailure::Other(format!("{what} semaphore closed")));
                }
                Err(first) => {
                    let misses = in_process_misses(request, env, first);
                    for miss in &misses {
                        let resource = match *miss {
                            InProcessMiss::Resource(resource) => resource,
                            InProcessMiss::Gpu => Resource::Gpu,
                            InProcessMiss::Memory | InProcessMiss::Closed(_) => continue,
                        };
                        if blocked.insert(resource) {
                            env.status.emit(StageEvent::StageBlocked {
                                node_idx: idx,
                                stage_name: stage_name.to_string(),
                                resource,
                            });
                        }
                    }
                    // A GPU request no device set can ever satisfy (a VRAM
                    // floor above every device) fails now instead of waiting:
                    // the scheduler's blocking acquire reports that before its
                    // first await, so one poll of it is enough.
                    if !gpu_checked && let Some(gpu) = request.gpu {
                        gpu_checked = true;
                        if let Some(Err(error)) = env.gpu.acquire(gpu).now_or_never() {
                            if let Some(host) = &host {
                                host.withdraw().await;
                            }
                            return Err(NodeFailure::Other(format!("GPU admission: {error}")));
                        }
                    }
                    (
                        ADMISSION_RETRY_TICK,
                        in_process_holds(request, env, &misses),
                    )
                }
            };

        let mut pause = pause;
        if let Some(waited) = host.as_ref().and_then(HostAsk::waited)
            && let Some(wait) = env.admission_wait
        {
            let remaining = wait.saturating_sub(waited);
            if remaining.is_zero() {
                if let Some(host) = &host {
                    host.withdraw().await;
                }
                return Err(NodeFailure::Plan(PlanError::NotAdmitted {
                    node_idx: idx as usize,
                    stage: stage_name.to_string(),
                    waited,
                    holds,
                }));
            }
            pause = pause.min(remaining);
        }
        tokio::select! {
            _ = &mut released => {}
            _ = env.cancel.cancelled() => {
                if let Some(host) = &host {
                    host.withdraw().await;
                }
                return Err(NodeFailure::Cancelled);
            }
            _ = sleep_until_opt(env.deadline) => {
                if let Some(host) = &host {
                    host.withdraw().await;
                }
                return Err(deadline_failure(env));
            }
            _ = tokio::time::sleep(pause) => {}
        }
    }
}

/// What identifies a hold for change detection: the rule, its kind, the
/// resource and the host, not the reading, which moves on every poll.
pub(super) fn hold_identity(
    holds: &[blut_types::admission::HoldReason],
) -> Vec<(
    String,
    blut_types::admission::HoldKind,
    String,
    Option<String>,
)> {
    holds
        .iter()
        .map(|hold| {
            (
                hold.rule.clone(),
                hold.kind,
                hold.resource.clone(),
                hold.host.clone(),
            )
        })
        .collect()
}

/// The host layer's answer to one ask, once `HostAsk::ask` has handled
/// refusals and events.
pub(super) enum HostAnswer {
    Admit(crate::broker::host_admission::HostLease),
    Hold,
}

/// One node's standing with the host admission layer (#138) across
/// `acquire_admission`'s tries. Layers do file I/O, so every call runs on a
/// blocking thread.
pub(super) struct HostAsk {
    pub(super) layer: Arc<dyn crate::broker::host_admission::HostAdmission>,
    pub(super) base: crate::broker::host_admission::AdmissionQuery,
    /// When the node was filed with the host; `None` before its first ask.
    pub(super) filed: Option<Instant>,
    /// The last hold's reasons, handed back to the layer as `prior_holds` and
    /// reported by `PlanError::NotAdmitted`.
    pub(super) last_holds: Vec<blut_types::admission::HoldReason>,
    /// Whether this wait has emitted a `StageHeld` yet.
    pub(super) held_emitted: bool,
}

impl HostAsk {
    pub(super) fn new(
        layer: Arc<dyn crate::broker::host_admission::HostAdmission>,
        request: &AdmissionRequest,
        env: &NodeEnv,
        idx: u32,
        stage_name: &str,
        hard_timeout: Option<std::time::Duration>,
    ) -> Self {
        let base = env.host_query(idx, stage_name, request, hard_timeout);
        Self {
            layer,
            base,
            filed: None,
            last_holds: Vec::new(),
            held_emitted: false,
        }
    }

    /// How long since the node was filed with the host, once it has been.
    pub(super) fn waited(&self) -> Option<std::time::Duration> {
        self.filed.map(|filed| filed.elapsed())
    }

    /// Ask the host once, filing the node first if this is its first ask.
    /// Emits `StageAdmitted` on admission and `StageHeld` when the hold's
    /// reasons differ from the last one emitted. A refusal withdraws the node
    /// and fails it.
    pub(super) async fn ask(
        &mut self,
        env: &NodeEnv,
        idx: u32,
        stage_name: &str,
    ) -> Result<HostAnswer, NodeFailure> {
        use crate::broker::host_admission::HostVerdict;
        let filed = match self.filed {
            Some(filed) => filed,
            None => {
                let filed = Instant::now();
                let layer = self.layer.clone();
                let query = self.base.clone();
                host_blocking("enqueue", move || layer.enqueue(&query)).await?;
                self.filed = Some(filed);
                filed
            }
        };
        let waited = filed.elapsed();
        let verdict = {
            let layer = self.layer.clone();
            let query = self.base.clone().with_waited(waited);
            let prior = self.last_holds.clone();
            host_blocking("poll", move || layer.try_admit(&query, &prior)).await?
        };
        match verdict {
            HostVerdict::Admit(lease) => {
                env.status.emit(StageEvent::StageAdmitted {
                    node_idx: idx,
                    stage_name: stage_name.to_string(),
                    waited_ms: u64::try_from(waited.as_millis()).unwrap_or(u64::MAX),
                    grant: lease.grant.clone(),
                    profile: lease.profile.clone(),
                });
                Ok(HostAnswer::Admit(lease))
            }
            HostVerdict::Refuse(message) => {
                self.withdraw().await;
                Err(NodeFailure::Other(message))
            }
            // Withdrawn from outside (superseded, #233): the node, and with
            // it the plan, ends cancelled rather than failed.
            HostVerdict::Cancel(message) => {
                self.withdraw().await;
                tracing::info!("{} cancelled: {message}", self.base.job_id);
                Err(NodeFailure::Cancelled)
            }
            HostVerdict::Hold(holds) => {
                if !self.held_emitted || hold_identity(&holds) != hold_identity(&self.last_holds) {
                    env.status.emit(StageEvent::StageHeld {
                        node_idx: idx,
                        stage_name: stage_name.to_string(),
                        hold: holds.clone(),
                    });
                    self.held_emitted = true;
                }
                self.last_holds = holds;
                Ok(HostAnswer::Hold)
            }
        }
    }

    /// Withdraw the node from the host, if it was filed. A failure is logged,
    /// since the node is giving up either way.
    pub(super) async fn withdraw(&self) {
        let Some(waited) = self.waited() else {
            return;
        };
        let layer = self.layer.clone();
        let query = self.base.clone().with_waited(waited);
        if let Err(NodeFailure::Other(error)) =
            host_blocking("withdraw", move || layer.withdraw(&query)).await
        {
            tracing::warn!("{error}");
        }
    }
}

/// Run one host layer call on a blocking thread.
pub(super) async fn host_blocking<T: Send + 'static>(
    what: &str,
    f: impl FnOnce() -> T + Send + 'static,
) -> Result<T, NodeFailure> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|error| NodeFailure::Other(format!("host admission {what}: {error}")))
}
