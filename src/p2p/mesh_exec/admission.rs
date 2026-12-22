// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The worker host's admission (#144): may an accepted stage start now?

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use blut_types::admission::{HoldReason, QueueClass, ResourceNeeds};

use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use crate::framework::stage::{StageContext, StageDyn};
use crate::p2p::task::TaskManifest;

// ── the worker host's admission (#144) ────────────────────────────────────

/// A mesh worker's host admission: the layer it was given, else the layers
/// the host's `broker.toml` configures, read once at its first task. Shared by
/// [`MeshStageWorker`] and [`SharedCacheRunner`](crate::p2p::mesh_runner::SharedCacheRunner).
pub(crate) struct WorkerAdmission {
    given: Option<Arc<dyn HostAdmission>>,
    configured: OnceLock<Option<Arc<dyn HostAdmission>>>,
    class: QueueClass,
}

/// The less privileged of two classes: the one with the higher
/// [`QueueClass::rank`].
fn least_privileged(a: QueueClass, b: QueueClass) -> QueueClass {
    if a.rank() >= b.rank() { a } else { b }
}

/// What the worker host's admission said about one task.
pub(crate) enum WorkerVerdict {
    /// Run it, holding the lease (none when the host has no admission layer)
    /// until it ends.
    Admit(Option<HostLease>),
    /// Not now. Nothing stays filed. The reasons each name this host; ask
    /// again after `retry_after`.
    Held {
        holds: Vec<HoldReason>,
        retry_after: Duration,
    },
    /// Never on this host, with why.
    Refused(String),
}

impl WorkerAdmission {
    /// The host's configured admission, the `batch` class.
    pub(crate) fn new() -> Self {
        Self {
            given: None,
            configured: OnceLock::new(),
            class: QueueClass::Batch,
        }
    }

    /// Admit through `layer`; `None` goes back to the host's configured layers.
    pub(crate) fn set_layer(&mut self, layer: Option<Arc<dyn HostAdmission>>) {
        self.given = layer;
    }

    /// Admit tasks as `class`.
    pub(crate) fn set_class(&mut self, class: QueueClass) {
        self.class = class;
    }

    /// The class one task is admitted and run as (PARTICIPATION.md P4, P9).
    ///
    /// The submitter's class travels in the signed manifest, but the
    /// submitter is another machine, so it never outranks this worker: the
    /// task runs as the less privileged ([`QueueClass::rank`]) of the
    /// submitter's class and the worker's ceiling. The ceiling is the
    /// worker's own class, and never `interactive`, which means a person is
    /// waiting at this machine: a worker configured `interactive` runs mesh
    /// work as `ci`. A remote `interactive` is downgraded, not refused, so
    /// the work still runs, at the worker's ceiling. A manifest with no
    /// class (a submitter that predates the field) runs at the ceiling.
    pub(crate) fn class_for(&self, manifest: &TaskManifest) -> QueueClass {
        let ceiling = least_privileged(self.class, QueueClass::Ci);
        manifest
            .queue_class
            .map_or(ceiling, |asked| least_privileged(asked, ceiling))
    }

    /// The query for one dispatched task of `stage`: job `p2p-<task id>`,
    /// node 0, the stage's label (else the submitter), [`task_needs`] and
    /// [`class_for`](Self::class_for) the task.
    pub(crate) fn query(&self, stage: &dyn StageDyn, manifest: &TaskManifest) -> AdmissionQuery {
        let label = stage
            .node_label_erased(&manifest.args)
            .unwrap_or_else(|| format!("p2p task from {}", manifest.coordinator_id.short()));
        AdmissionQuery::new(format!("p2p-{}", manifest.task_id), 0, &manifest.stage_name)
            .with_label(Some(label))
            .with_needs(task_needs(stage, manifest))
            .with_class(self.class_for(manifest))
    }

    async fn layer(&self) -> Result<Option<Arc<dyn HostAdmission>>, String> {
        if let Some(layer) = &self.given {
            return Ok(Some(layer.clone()));
        }
        if let Some(resolved) = self.configured.get() {
            return Ok(resolved.clone());
        }
        // Reading broker.toml is file I/O; a failure is not cached, so a fixed
        // file is read again at the next task.
        let resolved = tokio::task::spawn_blocking(crate::broker::host_admission::configured)
            .await
            .map_err(|e| format!("read this host's broker.toml: {e}"))?
            .map_err(|e| format!("this host's admission configuration: {e}"))?
            .admission;
        Ok(self.configured.get_or_init(|| resolved).clone())
    }

    /// Ask the host once: file the task, ask, and withdraw it unless it was
    /// admitted. The layers do file I/O, so this runs on a blocking thread.
    pub(crate) async fn admit(&self, query: AdmissionQuery) -> WorkerVerdict {
        let layer = match self.layer().await {
            Ok(Some(layer)) => layer,
            Ok(None) => return WorkerVerdict::Admit(None),
            Err(message) => return WorkerVerdict::Refused(message),
        };
        let asked = tokio::task::spawn_blocking(move || {
            layer.enqueue(&query);
            let verdict = layer.try_admit(&query, &[]);
            if !matches!(verdict, HostVerdict::Admit(_)) {
                layer.withdraw(&query);
            }
            (verdict, layer.poll_interval())
        })
        .await;
        match asked {
            Ok((HostVerdict::Admit(lease), _)) => WorkerVerdict::Admit(Some(lease)),
            Ok((HostVerdict::Hold(holds), interval)) => {
                let host = crate::host_identity::hostname();
                WorkerVerdict::Held {
                    holds: holds
                        .into_iter()
                        .map(|hold| {
                            if hold.host.is_some() {
                                hold
                            } else {
                                hold.with_host(host.clone())
                            }
                        })
                        .collect(),
                    retry_after: interval,
                }
            }
            Ok((HostVerdict::Refuse(message) | HostVerdict::Cancel(message), _)) => {
                WorkerVerdict::Refused(message)
            }
            Err(e) => WorkerVerdict::Refused(format!("host admission: {e}")),
        }
    }
}

/// What a dispatched task asks of the worker's host: the needs a local run of
/// the stage asks for (its resource envelope, GPU declaration and cores), each
/// raised to what the signed manifest requests.
pub(crate) fn task_needs(stage: &dyn StageDyn, manifest: &TaskManifest) -> ResourceNeeds {
    let mut needs = ResourceNeeds::from_envelope(
        &stage.resource_envelope(&manifest.args),
        stage
            .resources()
            .contains(&crate::framework::resource::Resource::Gpu),
        stage.cpu_cores(),
    );
    let asked = &manifest.resources;
    needs.cpu_millis = needs.cpu_millis.max(asked.cpu_cores.saturating_mul(1000));
    needs.ram_bytes = needs
        .ram_bytes
        .max(u64::from(asked.memory_gib).saturating_mul(crate::broker::GIB));
    if asked.gpu {
        needs.gpu.count = needs.gpu.count.max(1);
        if let Some(gib) = asked.gpu_vram_gib {
            needs.gpu.min_vram_mib = needs
                .gpu
                .min_vram_mib
                .max(u64::from(gib).saturating_mul(1024));
        }
    }
    needs
}

/// The GPU devices a host lease granted a task that needs `needs`, as the
/// stage sees them (the executor's rule: at most the count it asked for, at
/// least one).
pub(crate) fn granted_gpu_devices(lease: Option<&HostLease>, needs: &ResourceNeeds) -> Vec<usize> {
    lease
        .and_then(|lease| lease.grant.as_ref())
        .map(|grant| {
            grant
                .gpu_devices
                .iter()
                .map(|&device| device as usize)
                .take(needs.gpu.count.max(1) as usize)
                .collect()
        })
        .unwrap_or_default()
}

/// Place a task's context the way its host admission granted: its class and,
/// when the lease granted devices, those GPUs.
pub(crate) fn place_context(ctx: &mut StageContext, class: QueueClass, gpu_devices: Vec<usize>) {
    ctx.class = class;
    if !gpu_devices.is_empty() {
        ctx.device_index = gpu_devices.first().copied();
        ctx.gpu_devices = gpu_devices;
    }
}
