// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! [`MeshStageWorker`]: serves the stage plane on a `p2p node`.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use blut_types::admission::QueueClass;
use ed25519_dalek::{Signature, VerifyingKey};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::broker::host_admission::HostAdmission;
use crate::framework::artifact::ArtifactContentId;
use crate::framework::artifact_store::{ArtifactRole, StoredArtifact, bundle, unbundle};
use crate::framework::cache::CacheHandle;
use crate::framework::code_identity::CodeIdentity;
use crate::framework::cookbook::Catalog;
use crate::framework::execution::{ExecutionFailure, ExecutionFailureKind};
use crate::framework::object_store::ObjectKey;
use crate::framework::stage::{StageContext, StageDyn};
use crate::p2p::crypto::{KeyPair, verify};
use crate::p2p::dispatch::{DefaultDispatchPolicy, DispatchPolicy};
use crate::p2p::objects::MeshObjects;
use crate::p2p::peer::PeerId;
use crate::p2p::task::{TASK_PROTOCOL_VERSION, TaskManifest, TaskResult};
use crate::p2p::transport::tls_authenticated_pubkey;
use crate::p2p::trust::DispatchMatrix;

use super::admission::{WorkerAdmission, WorkerVerdict, granted_gpu_devices, place_context};
use super::wire::{
    RefusalCode, StageDispatch, StageRefusal, StageReply, StageRequest, WorkerHello,
    dispatch_payload, read_msg, signature_from_hex, write_msg,
};
use super::{CONTROL_TIMEOUT, STAGE_PLANE_VERSION, STAGE_STOP_GRACE};

// ── worker ────────────────────────────────────────────────────────────────

/// Runs stages dispatched over the stage plane by the submitters it accepts.
/// Attach it to a node with
/// [`MeshNode::set_stage_worker`](crate::p2p::node::MeshNode::set_stage_worker).
pub struct MeshStageWorker {
    registry: Arc<Catalog>,
    objects: Arc<MeshObjects>,
    keypair: Arc<KeyPair>,
    work_root: PathBuf,
    accept: HashSet<[u8; 32]>,
    identity: CodeIdentity,
    identity_digest: [u8; 32],
    policy: Arc<dyn DispatchPolicy>,
    slots: Arc<Semaphore>,
    max_tasks: u32,
    running: AtomicU32,
    memory_gib: u32,
    admission: WorkerAdmission,
    /// The judge of this host's own stores; `None` asks
    /// [`launch_judge`](crate::custody::gate::launch_judge) at each stage.
    judge: Option<Arc<dyn crate::custody::gate::LaunchJudge>>,
}

impl MeshStageWorker {
    /// A worker that runs `registry`'s stages, moving data through `objects`
    /// and working under `work_root`. It accepts no submitter until
    /// [`accept_from`](Self::accept_from) names one, and it runs with this
    /// process's installed code identity.
    pub fn new(
        registry: Arc<Catalog>,
        objects: Arc<MeshObjects>,
        keypair: Arc<KeyPair>,
        work_root: PathBuf,
    ) -> Self {
        let identity = crate::framework::code_identity::current().clone();
        let max_tasks = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16);
        Self {
            registry,
            objects,
            keypair,
            work_root,
            accept: HashSet::new(),
            identity_digest: identity.digest(),
            identity,
            policy: Arc::new(DefaultDispatchPolicy::new(DispatchMatrix::default())),
            slots: Arc::new(Semaphore::new(max_tasks)),
            max_tasks: max_tasks as u32,
            running: AtomicU32::new(0),
            memory_gib: crate::broker::tenant_quota::TenantAdmission::prepare(
                crate::tenant::Tenant::default(),
            )
            .map(|admission| admission.snapshot().mem_total_gb.max(0.0) as u32)
            .unwrap_or(0),
            admission: WorkerAdmission::new(),
            judge: None,
        }
    }

    /// Judge each stage's work by `judge` instead of the judge of this
    /// host's stores (tests).
    pub fn with_judge(mut self, judge: Arc<dyn crate::custody::gate::LaunchJudge>) -> Self {
        self.judge = Some(judge);
        self
    }

    /// Run stages for the submitter holding `key`.
    pub fn accept_from(mut self, key: VerifyingKey) -> Self {
        self.accept.insert(key.to_bytes());
        self
    }

    /// Stages running now, and the most this worker runs at once (`blut
    /// cluster status`, PARTICIPATION.md P9).
    pub fn task_load(&self) -> (u32, u32) {
        (self.running.load(Ordering::Relaxed), self.max_tasks)
    }

    /// Run at most `n` stages at once (default: the CPU count, at most 16).
    pub fn with_max_tasks(mut self, n: usize) -> Self {
        let n = n.clamp(1, 1024);
        self.slots = Arc::new(Semaphore::new(n));
        self.max_tasks = n as u32;
        self
    }

    /// Compare submitters against `identity` instead of this process's
    /// installed one (tests, and tools that host several builds).
    pub fn with_code_identity(mut self, identity: CodeIdentity) -> Self {
        self.identity_digest = identity.digest();
        self.identity = identity;
        self
    }

    /// Decide eligibility with `policy` instead of the default (which honours
    /// each stage's own declaration).
    pub fn with_policy(mut self, policy: Arc<dyn DispatchPolicy>) -> Self {
        self.policy = policy;
        self
    }

    /// Ask `host` whether each accepted stage may start (#144). With `None`
    /// (the default) the worker asks the layers this host's `broker.toml`
    /// configures ([`configured`](crate::broker::host_admission::configured)),
    /// read at its first stage; with no `broker.toml` there are none and every
    /// accepted stage starts as before.
    pub fn with_host_admission(mut self, host: Option<Arc<dyn HostAdmission>>) -> Self {
        self.admission.set_layer(host);
        self
    }

    /// This worker's class (default `batch`): the most privileged class a
    /// submitter's task runs as here, and the class of a task whose manifest
    /// names none. `interactive` acts as `ci`: mesh work never runs
    /// interactive.
    pub fn with_queue_class(mut self, class: QueueClass) -> Self {
        self.admission.set_class(class);
        self
    }

    fn hello(&self, submitter: Option<[u8; 32]>) -> WorkerHello {
        WorkerHello {
            code_identity: self.identity.clone(),
            x25519_pub: self.keypair.x25519_public.to_bytes(),
            accepts_from_you: submitter.is_some_and(|key| self.accept.contains(&key)),
            cpu_cores: std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(1),
            memory_gib: self.memory_gib,
            max_tasks: self.max_tasks,
            running: self.running.load(Ordering::Relaxed),
        }
    }

    /// Serve one stage-plane stream whose tag byte the node already read.
    /// Returns the reputation signal for the submitter: `Some(true)` when it
    /// sent valid work this worker served, `None` otherwise.
    pub(crate) async fn serve_stream(
        &self,
        peer: &PeerId,
        conn: &quinn::Connection,
        mut send: quinn::SendStream,
        mut recv: quinn::RecvStream,
    ) -> Option<bool> {
        let mut version = [0u8; 1];
        match tokio::time::timeout(CONTROL_TIMEOUT, recv.read_exact(&mut version)).await {
            Ok(Ok(())) => {}
            _ => return None,
        }
        if version[0] != STAGE_PLANE_VERSION {
            let refusal = StageRefusal::new(
                RefusalCode::BadRequest,
                format!(
                    "stage plane version {} unsupported (this worker speaks {STAGE_PLANE_VERSION})",
                    version[0]
                ),
            );
            let _ = write_msg(&mut send, &StageReply::Refused(refusal)).await;
            let _ = send.finish();
            return None;
        }
        let request = match tokio::time::timeout(
            CONTROL_TIMEOUT,
            read_msg::<StageRequest>(&mut recv),
        )
        .await
        {
            Ok(Ok(Some(request))) => request,
            Ok(Ok(None)) | Err(_) => return None,
            Ok(Err(e)) => {
                let refusal = StageRefusal::new(RefusalCode::BadRequest, e.to_string());
                let _ = write_msg(&mut send, &StageReply::Refused(refusal)).await;
                let _ = send.finish();
                return None;
            }
        };
        let submitter_key = tls_authenticated_pubkey(conn);
        match request {
            StageRequest::Hello => {
                let _ = write_msg(&mut send, &StageReply::Hello(self.hello(submitter_key))).await;
                let _ = send.finish();
                None
            }
            StageRequest::Cancel { .. } => None,
            StageRequest::Run(dispatch) => {
                self.serve_run(peer, conn, submitter_key, *dispatch, send, recv)
                    .await
            }
        }
    }

    /// Every check a dispatch must pass before anything is fetched or run.
    fn admit(
        &self,
        peer: &PeerId,
        submitter_key: Option<[u8; 32]>,
        dispatch: &StageDispatch,
    ) -> Result<(Arc<dyn StageDyn>, VerifyingKey), StageRefusal> {
        let bad = |message: String| StageRefusal::new(RefusalCode::BadRequest, message);
        let Some(key_bytes) = submitter_key else {
            return Err(StageRefusal::new(
                RefusalCode::NotAccepted,
                "the connection carries no client identity (mutual TLS is required)",
            ));
        };
        if !self.accept.contains(&key_bytes) {
            return Err(StageRefusal::new(
                RefusalCode::NotAccepted,
                format!(
                    "this worker runs stages only for the dispatchers named by its \
                     --coordinator-pubkey; {} is not one of them",
                    peer.short()
                ),
            ));
        }
        let key = VerifyingKey::from_bytes(&key_bytes).map_err(|e| bad(format!("key: {e}")))?;
        let manifest = &dispatch.manifest;
        let identity_digest = dispatch.code_identity.digest();
        let signature = signature_from_hex(&dispatch.signature)
            .ok_or_else(|| bad("dispatch signature is not 64 hex bytes".into()))?;
        if !verify(
            &key,
            &dispatch_payload(manifest, &identity_digest),
            &signature,
        ) {
            return Err(bad(
                "dispatch signature does not verify against the submitter's key".into(),
            ));
        }
        // The code identity: a worker that runs different code would compute
        // something else under the same cache key.
        if identity_digest != self.identity_digest {
            return Err(StageRefusal::new(
                RefusalCode::CodeIdentityMismatch,
                format!(
                    "this worker runs {}, the submitter runs {}; a stage runs only on a \
                     worker with the code that submitted it",
                    self.identity, dispatch.code_identity
                ),
            ));
        }
        if manifest.protocol_version != TASK_PROTOCOL_VERSION {
            return Err(bad(format!(
                "task protocol v{} unsupported (want v{TASK_PROTOCOL_VERSION})",
                manifest.protocol_version
            )));
        }
        if !verify(&key, &manifest.sign_payload(), &manifest.signature) {
            return Err(bad("task manifest signature invalid".into()));
        }
        manifest
            .verify_args(&manifest.args)
            .map_err(|e| bad(e.to_string()))?;
        if manifest.coordinator_id != *peer {
            return Err(bad(format!(
                "the manifest names coordinator {}, but the connection is {}",
                manifest.coordinator_id.short(),
                peer.short()
            )));
        }
        if !crate::p2p::peer_exec::is_safe_task_id(&manifest.task_id) {
            return Err(bad(format!("unsafe task id '{}'", manifest.task_id)));
        }
        if manifest.deadline.hard_remaining().is_zero() {
            return Err(bad("the stage's deadline has already passed".into()));
        }
        // A short name two cookbooks share is refused, never guessed (#174).
        let stage = self
            .registry
            .instantiate_stage(&manifest.stage_name)
            .map_err(|e| {
                StageRefusal::new(
                    RefusalCode::UnknownStage,
                    e.describe("stage", || {
                        format!(
                            "no stage named '{}' is registered on this worker",
                            manifest.stage_name
                        )
                    }),
                )
            })?;
        if stage.schema() != manifest.stage_schema {
            return Err(StageRefusal::new(
                RefusalCode::CodeIdentityMismatch,
                format!(
                    "stage '{}' is schema {} here, {} on the submitter",
                    manifest.stage_name,
                    stage.schema(),
                    manifest.stage_schema
                ),
            ));
        }
        let Some(class) = self.policy.remote_class(stage.as_ref(), &manifest.args) else {
            return Err(StageRefusal::new(
                RefusalCode::StaysLocal,
                format!(
                    "stage '{}' does not declare that it may run on another machine",
                    manifest.stage_name
                ),
            ));
        };
        if class != manifest.data_class {
            return Err(bad(format!(
                "stage '{}' declares {class:?} data here, {:?} in the manifest",
                manifest.stage_name, manifest.data_class
            )));
        }
        Ok((stage, key))
    }

    async fn serve_run(
        &self,
        peer: &PeerId,
        conn: &quinn::Connection,
        submitter_key: Option<[u8; 32]>,
        dispatch: StageDispatch,
        mut send: quinn::SendStream,
        recv: quinn::RecvStream,
    ) -> Option<bool> {
        let stage_name = dispatch.manifest.stage_name.clone();
        let refuse = |refusal: StageRefusal| {
            tracing::info!(
                "mesh worker: refused stage '{stage_name}' from {}: {}",
                peer.short(),
                refusal.message
            );
            refusal
        };
        let (stage, _key) = match self.admit(peer, submitter_key, &dispatch) {
            Ok(admitted) => admitted,
            Err(refusal) => {
                let refusal = refuse(refusal);
                let _ = write_msg(&mut send, &StageReply::Refused(refusal)).await;
                let _ = send.finish();
                return None;
            }
        };
        let manifest = dispatch.manifest;
        // The coordinator judged the work by its own stores. What it names
        // is judged by this host's (docs/EXPORT_BOUNDARY.md §4.3, §14): a
        // path open there may name what is restricted here, and restricted
        // data never leaves the host that holds it. The judgement is asked
        // again right before the output is stored, granted and announced.
        let judged = {
            let judge = self
                .judge
                .clone()
                .unwrap_or_else(crate::custody::gate::launch_judge);
            let stage_name = manifest.stage_name.clone();
            let args = manifest.args.clone();
            let scope = crate::custody::JobScope {
                job_id: manifest.task_id.clone(),
                job_dir: self.work_root.join(&manifest.task_id),
            };
            tokio::task::spawn_blocking(move || {
                Arc::new(crate::custody::gate::HostJudged::remote_node(
                    judge,
                    &stage_name,
                    &args,
                    &crate::tenant::Tenant::default(),
                    &scope,
                ))
            })
            .await
            .ok()
        };
        let verdict = judged.as_ref().map_or_else(
            || {
                crate::custody::Verdict::Restricted(vec![crate::custody::Reason {
                    code: crate::custody::ReasonCode::Unjudgeable,
                    origin: None,
                    pointer: String::new(),
                }])
            },
            |judged| judged.verdict(),
        );
        let judged = match judged {
            Some(judged) if verdict == crate::custody::Verdict::Open => judged,
            _ => {
                let refusal = refuse(StageRefusal::new(
                    RefusalCode::StaysLocal,
                    format!(
                        "stage '{}' is not Open by this worker's own stores ({}), and restricted \
                     data never leaves the host that holds it",
                        manifest.stage_name,
                        verdict.stderr_line(&manifest.task_id)
                    ),
                ));
                let _ = write_msg(&mut send, &StageReply::Refused(refusal)).await;
                let _ = send.finish();
                return None;
            }
        };
        let Ok(slot) = self.slots.clone().try_acquire_owned() else {
            let refusal = refuse(StageRefusal::new(
                RefusalCode::Busy,
                format!("all {} stage slots are in use", self.max_tasks),
            ));
            let _ = write_msg(&mut send, &StageReply::Refused(refusal)).await;
            let _ = send.finish();
            return None;
        };
        // The worker host's own admission (#144): its rules and ledger decide
        // whether the stage starts now, as for a node of a plan run here.
        let query = self.admission.query(stage.as_ref(), &manifest);
        let needs = query.needs.clone();
        let host_lease = match self.admission.admit(query).await {
            WorkerVerdict::Admit(lease) => lease,
            WorkerVerdict::Held { holds, retry_after } => {
                let refusal = refuse(StageRefusal::held(holds, retry_after));
                let _ = write_msg(&mut send, &StageReply::Refused(refusal)).await;
                let _ = send.finish();
                return None;
            }
            WorkerVerdict::Refused(message) => {
                let refusal = refuse(StageRefusal::new(
                    RefusalCode::NotAdmitted,
                    format!("this worker's host admission refuses it: {message}"),
                ));
                let _ = write_msg(&mut send, &StageReply::Refused(refusal)).await;
                let _ = send.finish();
                return None;
            }
        };
        let gpu_devices = granted_gpu_devices(host_lease.as_ref(), &needs);
        // Memory admission (P14), as `reserve_stage_memory` says.
        let ram_admitted = host_lease.as_ref().is_some_and(|lease| lease.ram_admitted);
        let envelope_ram = stage.resource_envelope(&manifest.args).ram_bytes;
        // The resource probe reads the host and may start a GPU tool, so it
        // stays off the task that serves this connection's other streams.
        let admitted = tokio::task::spawn_blocking(move || {
            let default_ram = crate::config::broker::load()?.queue.admission().default_ram;
            let footprint = peer_footprint(envelope_ram, default_ram);
            crate::broker::tenant_quota::TenantAdmission::prepare(crate::tenant::Tenant::default())
                .and_then(|admission| reserve_stage_memory(&admission, &footprint, ram_admitted))
        })
        .await;
        let admitted = admitted
            .map_err(|e| e.to_string())
            .and_then(|reserved| reserved.map_err(|e| e.to_string()));
        let reservation = match admitted {
            Ok(reservation) => reservation,
            Err(why) => {
                let refusal = refuse(StageRefusal::new(
                    RefusalCode::NoMemory,
                    format!("memory admission refused: {why}"),
                ));
                let _ = write_msg(&mut send, &StageReply::Refused(refusal)).await;
                let _ = send.finish();
                return None;
            }
        };
        if write_msg(&mut send, &StageReply::Accepted).await.is_err() {
            return None;
        }
        self.running.fetch_add(1, Ordering::Relaxed);
        tracing::info!(
            "mesh worker: running stage '{}' ({}) for {}",
            manifest.stage_name,
            manifest.task_id,
            peer.short()
        );

        // Anything that ends the submitter's side of the stream (a cancel
        // message, a clean finish before the result, a reset, the connection
        // closing or timing out) stops the stage.
        let cancel = CancellationToken::new();
        let watcher = {
            let cancel = cancel.clone();
            let mut recv = recv;
            tokio::spawn(async move {
                let reason = loop {
                    match read_msg::<StageRequest>(&mut recv).await {
                        Ok(Some(StageRequest::Cancel { reason })) => {
                            break format!("the submitter cancelled it: {reason}");
                        }
                        Ok(Some(_)) => continue,
                        Ok(None) => break "the submitter closed the stream".to_string(),
                        Err(e) => break format!("lost the submitter: {e}"),
                    }
                };
                cancel.cancel();
                reason
            })
        };

        let (progress_tx, mut progress_rx) = tokio::sync::mpsc::channel::<()>(1);
        let run = self.execute(
            stage,
            &manifest,
            peer,
            conn,
            cancel.clone(),
            progress_tx,
            gpu_devices,
            &judged,
        );
        tokio::pin!(run);
        let outcome = loop {
            tokio::select! {
                outcome = &mut run => break outcome,
                Some(()) = progress_rx.recv() => {
                    let _ = write_msg(&mut send, &StageReply::Running).await;
                }
            }
        };
        // The host lease lasts as long as the stage, output included.
        drop(host_lease);
        drop(reservation);
        drop(slot);
        self.running.fetch_sub(1, Ordering::Relaxed);
        let cancelled_because = if cancel.is_cancelled() {
            watcher.await.ok()
        } else {
            watcher.abort();
            None
        };
        // The output goes back only while the work is still Open by this
        // host's stores, asked right before it is granted and announced, and
        // again before each read of it (docs/EXPORT_BOUNDARY.md §4.3). So
        // does a failure: its text can quote what the stage read.
        let outcome = if crate::custody::gate::may_leave_off_thread(judged.clone()).await {
            outcome
        } else {
            Err(withheld(&manifest, &judged))
        };
        let (reply, signal) = match outcome {
            Ok(result) => {
                self.objects
                    .grant_checked(peer, result.content_id, Some(judged.clone()));
                tracing::info!(
                    "mesh worker: stage '{}' ({}) done in {} ms, output {}",
                    manifest.stage_name,
                    manifest.task_id,
                    result.wall_time_ms,
                    result.content_id.to_hex()
                );
                (StageReply::Done(Box::new(result)), Some(true))
            }
            Err(_) if cancelled_because.is_some() => {
                let reason = cancelled_because.unwrap_or_default();
                tracing::info!(
                    "mesh worker: stopped stage '{}' ({}): {reason}",
                    manifest.stage_name,
                    manifest.task_id
                );
                (StageReply::Cancelled { reason }, None)
            }
            Err(failure) => {
                tracing::warn!(
                    "mesh worker: stage '{}' ({}) failed: {failure}",
                    manifest.stage_name,
                    manifest.task_id
                );
                (StageReply::Failed(failure), None)
            }
        };
        let _ = write_msg(&mut send, &reply).await;
        let _ = send.finish();
        signal
    }

    /// Fetch the input, run the stage, publish the output while the work
    /// is still Open by `judged`, this host's judgement of it.
    #[allow(clippy::result_large_err)] // Canonical adapter trait fixes ExecutionFailure by value.
    #[allow(clippy::too_many_arguments)]
    async fn execute(
        &self,
        stage: Arc<dyn StageDyn>,
        manifest: &TaskManifest,
        peer: &PeerId,
        conn: &quinn::Connection,
        cancel: CancellationToken,
        progress: tokio::sync::mpsc::Sender<()>,
        gpu_devices: Vec<usize>,
        judged: &Arc<crate::custody::gate::HostJudged>,
    ) -> Result<TaskResult, ExecutionFailure> {
        let stage_dir = self.work_root.join(&manifest.task_id);
        let _cleanup = RemoveOnDrop(stage_dir.clone());
        std::fs::create_dir_all(&stage_dir).map_err(|e| {
            ExecutionFailure::new(
                ExecutionFailureKind::Storage,
                "EXECUTION_STORAGE",
                format!("create {}: {e}", stage_dir.display()),
            )
        })?;
        let budget = manifest.deadline.hard_remaining();
        let input_id = manifest.input_content_id;

        // Input: from this node's store, or pulled from the submitter.
        let local = read_stored(&self.objects, input_id).await;
        let (stored_in, fetched) = match local {
            Some(stored) => (stored, false),
            None => {
                let fetch = self.objects.fetch_artifact(conn, input_id, budget);
                tokio::select! {
                    fetched = fetch => (fetched.map_err(|e| ExecutionFailure::transport(format!(
                        "fetch input {} from {}: {e}", input_id.to_hex(), peer.short()
                    )))?, true),
                    _ = cancel.cancelled() => {
                        return Err(ExecutionFailure::new(
                            ExecutionFailureKind::Unknown, "EXECUTION_CANCELLED", "cancelled"));
                    }
                }
            }
        };
        let restore_stage = stage.clone();
        let restore_dir = stage_dir.clone();
        let (input, stored_in) = tokio::task::spawn_blocking(move || {
            unbundle(
                restore_stage.as_ref(),
                &stored_in.manifest,
                &stored_in.pack,
                &restore_dir,
                Some(input_id),
                ArtifactRole::Input,
            )
            .map(|input| (input, stored_in))
        })
        .await
        .map_err(|e| ExecutionFailure::artifact(format!("restore input task: {e}")))?
        .map_err(|e| ExecutionFailure::artifact(format!("restore input: {e}")))?;
        if fetched {
            // Verified by `unbundle`; keep it so a re-dispatch is not fetched again.
            match bincode::serialize(&stored_in) {
                Ok(bytes) => {
                    if let Err(e) = self
                        .objects
                        .store()
                        .put(ObjectKey::Artifact(input_id), bytes)
                        .await
                    {
                        tracing::warn!("mesh worker: keep input {}: {e}", input_id.to_hex());
                    }
                }
                Err(e) => tracing::warn!("mesh worker: encode input {}: {e}", input_id.to_hex()),
            }
        }
        drop(stored_in);
        let _ = progress.try_send(());

        let mut ctx = StageContext::for_peer(
            stage_dir.clone(),
            stage_dir.clone(),
            Arc::new(CacheHandle::job_local(stage_dir.join(".cache"))),
            manifest.invocation_key,
        );
        ctx.cancel = cancel.child_token();
        place_context(&mut ctx, self.admission.class_for(manifest), gpu_devices);
        let started = Instant::now();
        let run = stage.run_erased(&ctx, input, manifest.args.clone());
        tokio::pin!(run);
        let cancelled = || {
            ExecutionFailure::new(
                ExecutionFailureKind::Unknown,
                "EXECUTION_CANCELLED",
                "cancelled",
            )
        };
        let output = tokio::select! {
            // The stage first: one that saw the cancel through its context
            // finishes its own teardown before anything is dropped.
            biased;
            output = &mut run => output.map_err(|e| ExecutionFailure::from_stage_error(&manifest.stage_name, &e))?,
            _ = cancel.cancelled() => {
                // `ctx.cancel` fired with it: give the stage time to stop its
                // processes, then drop it (which kills a contained child).
                let _ = tokio::time::timeout(STAGE_STOP_GRACE, &mut run).await;
                return Err(cancelled());
            }
            _ = tokio::time::sleep(budget) => {
                return Err(ExecutionFailure::new(
                    ExecutionFailureKind::Stage,
                    "EXECUTION_TIMEOUT",
                    format!("stage '{}' passed its deadline on the worker", manifest.stage_name),
                ));
            }
        };
        let wall_time_ms = started.elapsed().as_millis().try_into().unwrap_or(u64::MAX);

        let pack_stage = stage.clone();
        let pack_dir = stage_dir.clone();
        let (out_manifest, out_pack) = tokio::task::spawn_blocking(move || {
            bundle(
                pack_stage.as_ref(),
                output,
                &pack_dir,
                ArtifactRole::Output,
                None,
            )
        })
        .await
        .map_err(|e| ExecutionFailure::artifact(format!("pack output task: {e}")))?
        .map_err(|e| ExecutionFailure::artifact(format!("pack output: {e}")))?;
        let output_id = out_manifest.content_id;
        let bytes = bincode::serialize(&StoredArtifact {
            manifest: out_manifest,
            pack: out_pack,
        })
        .map_err(|e| ExecutionFailure::artifact(format!("encode output: {e}")))?;
        // The store may be shared, off this machine: the work must still be
        // Open here (§4.3).
        if !crate::custody::gate::may_leave_off_thread(judged.clone()).await {
            return Err(withheld(manifest, judged));
        }
        self.objects
            .store()
            .put(ObjectKey::Artifact(output_id), bytes)
            .await
            .map_err(|e| {
                ExecutionFailure::new(
                    ExecutionFailureKind::Storage,
                    "EXECUTION_STORAGE",
                    format!("store output: {e}"),
                )
            })?;
        let mut result = TaskResult {
            protocol_version: TASK_PROTOCOL_VERSION,
            task_id: manifest.task_id.clone(),
            peer_id: PeerId::from_pubkey(&self.keypair.verifying),
            content_id: output_id,
            encrypted_output: None,
            wall_time_ms,
            signature: Signature::from_bytes(&[0u8; 64]),
        };
        result.signature = self.keypair.sign(&result.sign_payload());
        Ok(result)
    }
}

/// The refusal of the output of `manifest`'s stage, which `judged` (this
/// host's judgement of the work, asked again) no longer holds Open.
fn withheld(
    manifest: &TaskManifest,
    judged: &crate::custody::gate::HostJudged,
) -> ExecutionFailure {
    ExecutionFailure::withheld(format!(
        "the output of stage '{}' is not Open by this worker's own stores ({}), and \
         restricted data never leaves the host that holds it",
        manifest.stage_name,
        judged.verdict().stderr_line(&manifest.task_id)
    ))
}

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) async fn read_stored(
    objects: &MeshObjects,
    id: ArtifactContentId,
) -> Option<StoredArtifact> {
    let bytes = objects.store().get(ObjectKey::Artifact(id)).await.ok()??;
    bincode::deserialize(&bytes).ok()
}

/// What a peer's stage is billed on this worker (P14, M6): what its
/// envelope says, else `[queue.admission] default_ram`, as the host ledger
/// bills a node with nothing declared or learned (a peer's stage writes no
/// `usage.json`, so nothing is learned for it).
fn peer_footprint(envelope_ram: u64, default_ram: u64) -> crate::broker::Footprint {
    crate::broker::Footprint {
        ram_bytes: crate::broker::mem_admit::billed_ram(envelope_ram, None, default_ram, u64::MAX),
        vram_mib: 0,
    }
}

/// Reserve a peer's stage's memory on this worker (docs/PARTICIPATION.md
/// P14). When this host's ledger admitted its memory (`ram_admitted`), the
/// stage waited there until its footprint fit beside what was committed, so
/// only a footprint the box can never hold is refused. Otherwise nothing
/// here looked at memory (no ledger, or a class with `ram = false`), and a
/// peer's stage cannot wait on this host: it is checked against what is
/// free now, and refused (`NoMemory`) for its submitter to place elsewhere
/// rather than started on a box that cannot hold it.
fn reserve_stage_memory(
    admission: &crate::broker::tenant_quota::TenantAdmission,
    footprint: &crate::broker::Footprint,
    ram_admitted: bool,
) -> crate::error::Result<crate::broker::tenant_quota::TenantQuotaReservation> {
    if ram_admitted {
        admission.reserve(footprint)
    } else {
        admission.reserve_now(footprint)
    }
}

#[cfg(test)]
mod memory_tests {
    use super::{peer_footprint, reserve_stage_memory};
    use crate::broker::tenant_quota::TenantAdmission;
    use crate::broker::{Footprint, GIB, ResourceSnapshot};

    /// A box with 6 of 62.5 GiB free: a stage whose memory this host's
    /// ledger admitted starts (it waited for room there); one no ledger
    /// looked at is refused, to be placed elsewhere.
    #[test]
    fn a_stage_no_ledger_admitted_is_checked_against_free_ram() {
        let busy = TenantAdmission::from_snapshot_for_test(
            crate::tenant::Tenant::default(),
            1.0,
            ResourceSnapshot {
                mem_total_gb: 62.5,
                mem_avail_gb: 6.0,
                ..Default::default()
            },
        );
        let fp = Footprint {
            ram_bytes: 8 * GIB,
            vram_mib: 0,
        };
        drop(reserve_stage_memory(&busy, &fp, true).expect("the ledger admitted it"));
        assert!(reserve_stage_memory(&busy, &fp, false).is_err());
        // Never fits: refused either way.
        let huge = Footprint {
            ram_bytes: 100 * GIB,
            vram_mib: 0,
        };
        assert!(reserve_stage_memory(&busy, &huge, true).is_err());
    }

    /// M6: an undeclared peer stage is billed the default, as the host
    /// ledger bills one, not a flat 1 GiB; a declared one its envelope.
    #[test]
    fn a_peer_stage_is_billed_as_the_ledger_bills_it() {
        assert_eq!(peer_footprint(0, 2 * GIB).ram_bytes, 2 * GIB);
        assert_eq!(peer_footprint(6 * GIB, 2 * GIB).ram_bytes, 6 * GIB);
        assert_eq!(peer_footprint(GIB / 2, 2 * GIB).ram_bytes, GIB / 2);
    }
}
