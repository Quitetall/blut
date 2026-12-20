// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Recipe-level dispatch over the `p2p node` mesh: the execution adapter that
//! `recipe run --launcher p2p` installs, and the worker that runs what it sends.
//!
//! **Which stages leave.** The executor asks
//! [`DispatchPolicy::remote_class`],
//! whose default is the stage's own declaration
//! ([`Stage::placement`](crate::framework::Stage::placement)). A stage that
//! does not declare it may leave runs on the submitting machine as part of the
//! same plan, contained like any local stage; each such decision is logged.
//!
//! **Where they go.** [`MeshExecutionAdapter`] picks, for each eligible stage,
//! a connected peer that (a) answers on the stage plane, (b) runs the same
//! [code identity](crate::framework::code_identity) as the submitter, (c)
//! accepts work from it, (d) holds the trust the stage's data class needs
//! ([`DispatchMatrix`]), and (e) has the
//! declared cores and memory, and (f) whose participation profile in force,
//! from its advert, does not cap BLUT below what the stage needs
//! (PARTICIPATION.md P4). Among those it picks the one with the earliest
//! estimated finish (`broker::cluster_place`, PT-PLACE): the stage's duration
//! on that node from the run history by node (when the adapter has an
//! estimator), else the node's calibrated speed, stretched by its profile
//! headroom and load, plus moving the input there unless it already holds
//! it. Peers within the tie tolerance go to the one holding the input, then
//! the one with the fewest of this submitter's stages in flight, then the one
//! it has used least, then the best local reputation, so a plan's stages
//! spread over the mesh. Each choice is logged with its reason. A peer that
//! sends no advert (an older node) is placed by its hello alone.
//!
//! **No peer is a failure.** When no such peer appears within the configured
//! wait ([`MeshExecutionAdapter::with_peer_wait`]) the attempt fails with
//! [`ExecutionFailureKind::Unavailable`], naming every peer it saw and why each
//! was passed over. Under `--launcher p2p` the executor fails the stage on it;
//! it never runs the stage here instead. Peers that are capable but busy are
//! waited for up to the stage's own deadline.
//!
//! **Data.** The input moves by the mesh's pull-based object plane
//! ([`MeshObjects`]): the submitter publishes it into its store and grants it
//! to the chosen worker, which fetches it by content id over the connection
//! the stage arrived on, verifying every chunk and the whole artifact. The
//! output comes back the same way, granted to the submitter, and the executor
//! restores and re-verifies it before anything downstream sees it.
//!
//! **Worker.** [`MeshStageWorker`] serves the stage plane on a `p2p node`. It
//! refuses a stage from a submitter it was not told to accept, a stage whose
//! submitter runs different code (the code identity digest must be equal: the
//! same engine build and the same cookbook builds, or the worker would compute
//! something else), an unknown stage, a stage its own build declares
//! local-only, and work beyond its slots or memory admission. It runs the stage
//! with a [`StageContext`] placed `Local`, so a stage that starts processes
//! starts them contained exactly as on the submitting machine.
//!
//! **The worker host's admission (#144).** Before it runs an accepted stage,
//! the worker asks its own host's admission ([`HostAdmission`]; unless
//! [`MeshStageWorker::with_host_admission`] names one, the layers the host's
//! `broker.toml` configures, read at the first stage) whether the stage may
//! start now. It asks with the needs a local run of the stage would ask for,
//! raised to what the dispatch requests, and the submitter's queue class,
//! which travels signed in the manifest (PARTICIPATION.md P9), capped at the
//! worker's own class ([`MeshStageWorker::with_queue_class`], default
//! `batch`) and never `interactive` (P4: a cluster cannot raise a node's
//! participation); a submitter that predates the field gets the worker's
//! class. A hold goes back
//! as a typed refusal carrying the hold reasons, each naming the host, and
//! nothing stays filed or starts: the submitter offers the stage to its other
//! peers and asks this one again after the worker's poll interval, until its
//! peer wait runs out; then the attempt fails naming the holds. An admitted
//! stage keeps its lease, and runs on the GPU devices the lease granted, until
//! it ends.
//!
//! **Cancel and loss.** The submitter keeps the stage's stream open while the
//! stage runs. Cancelling (`blut cancel <job>`, Ctrl-C) writes a cancel
//! message; a submitter that exits closes its connection; one that dies without
//! a word is detected by the QUIC idle timeout. Each ends the worker's watch on
//! the stream, which cancels the stage.
//!
//! **Wire.** One stage (or one hello) per QUIC bi-stream, opened by the
//! submitter: `[STAGE_STREAM_TAG][STAGE_PLANE_VERSION]`, then length-prefixed
//! JSON messages in both directions (`[len:u32-le][json]`). The tag byte
//! cannot collide with a mesh frame (which starts with its protocol version)
//! or the object plane ([`OBJECT_STREAM_TAG`](crate::p2p::objects::OBJECT_STREAM_TAG)).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use blut_types::admission::{HoldReason, QueueClass, ResourceNeeds};
use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::broker::cluster_place::{self, NodeView, PlaceNeeds, RunEstimator, Work};
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use crate::error::TrainError;
use crate::framework::artifact::{ArtifactContentId, ContentHash};
use crate::framework::artifact_store::{ArtifactRole, StoredArtifact, bundle, unbundle};
use crate::framework::cache::CacheHandle;
use crate::framework::code_identity::CodeIdentity;
use crate::framework::cookbook::Catalog;
use crate::framework::execution::{
    Assignment, EXECUTION_PROTOCOL_VERSION, ExecutionAdapter, ExecutionArtifact, ExecutionFailure,
    ExecutionFailureKind, ExecutionHandle, ExecutionLifecycle, ExecutionMode, ExecutionPhase,
    ExecutionPlacement, ExecutionRequest, ExecutionSnapshot, ExecutionTerminal,
};
use crate::framework::object_store::ObjectKey;
use crate::framework::stage::{StageContext, StageDyn};
use crate::p2p::crypto::{KeyPair, verify};
use crate::p2p::dispatch::{DefaultDispatchPolicy, DispatchPolicy};
use crate::p2p::node::MeshNode;
use crate::p2p::objects::MeshObjects;
use crate::p2p::peer::{PeerCapabilities, PeerId, PeerInfo};
use crate::p2p::task::{ResourceRequest, TASK_PROTOCOL_VERSION, TaskManifest, TaskResult};
use crate::p2p::transport::tls_authenticated_pubkey;
use crate::p2p::trust::{DataClass, DispatchMatrix, TrustLevel};

/// First byte of a stage-plane stream.
pub const STAGE_STREAM_TAG: u8 = 0xB8;

/// Version of the stage-plane message layout.
pub const STAGE_PLANE_VERSION: u8 = 1;

/// Default time an eligible stage waits for a capable peer before the attempt
/// fails as unavailable.
pub const DEFAULT_PEER_WAIT: Duration = Duration::from_secs(60);

/// Largest message on the stage plane (manifests and identities are small;
/// stage data moves on the object plane).
const MAX_STAGE_MESSAGE: usize = 8 * 1024 * 1024;

/// Bound on a hello exchange, and on any single control read.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(15);

/// How long a peer's hello is trusted before it is asked again.
const HELLO_TTL: Duration = Duration::from_secs(30);

/// How long a peer's advert (profile, caps, speed, load) is trusted before
/// it is asked again (PT-PLACE).
const ADVERT_TTL: Duration = Duration::from_secs(5);

/// The most content ids the adapter remembers a peer holding (locality).
const HOLDS_CAP: usize = 4096;

/// How long a peer that answered "busy" is left alone.
const BUSY_BACKOFF: Duration = Duration::from_secs(1);

/// How long a peer whose host held the stage is left alone when it does not
/// say (#144), and the bounds on what it may ask for.
const HELD_BACKOFF: Duration = Duration::from_secs(1);
const HELD_BACKOFF_MIN: Duration = Duration::from_millis(100);
const HELD_BACKOFF_MAX: Duration = Duration::from_secs(10);

/// How often a waiting stage looks at the mesh again.
const WAIT_POLL: Duration = Duration::from_millis(250);

/// How long a cancelled stage waits for the worker's acknowledgement.
const CANCEL_GRACE: Duration = Duration::from_secs(2);

/// How long a cancelled stage on a worker gets to stop on its own before it
/// is dropped.
const STAGE_STOP_GRACE: Duration = Duration::from_secs(10);

/// Domain tag of the dispatch signature.
const DISPATCH_DOMAIN: &[u8] = b"blut.mesh.stage-dispatch.v1";

// ── wire ──────────────────────────────────────────────────────────────────

/// Submitter → worker.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum StageRequest {
    /// Who are you, and will you run my stages?
    Hello,
    /// Run this stage.
    Run(Box<StageDispatch>),
    /// Stop the stage this stream carries.
    Cancel { reason: String },
}

/// A signed stage dispatch: the task manifest plus the submitter's code
/// identity, both covered by one signature from the submitter's key.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct StageDispatch {
    manifest: TaskManifest,
    code_identity: CodeIdentity,
    /// Hex Ed25519 signature over [`dispatch_payload`].
    signature: String,
}

fn dispatch_payload(manifest: &TaskManifest, identity_digest: &[u8; 32]) -> Vec<u8> {
    let mut payload = DISPATCH_DOMAIN.to_vec();
    payload.extend_from_slice(identity_digest);
    payload.extend_from_slice(&manifest.sign_payload());
    payload
}

fn signature_hex(signature: &Signature) -> String {
    faster_hex::hex_string(&signature.to_bytes())
}

fn signature_from_hex(hex: &str) -> Option<Signature> {
    let mut bytes = [0u8; 64];
    faster_hex::hex_decode(hex.as_bytes(), &mut bytes).ok()?;
    Some(Signature::from_bytes(&bytes))
}

/// Worker → submitter.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum StageReply {
    Hello(WorkerHello),
    /// Every check passed; the worker owns the stage now.
    Accepted,
    /// The input is in place and the stage is running.
    Running,
    /// The stage finished; its output is granted to the submitter.
    Done(Box<TaskResult>),
    /// The worker will not run it (nothing was started).
    Refused(StageRefusal),
    /// The stage ran and failed.
    Failed(ExecutionFailure),
    /// The stage was stopped.
    Cancelled {
        reason: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct WorkerHello {
    code_identity: CodeIdentity,
    x25519_pub: [u8; 32],
    /// Whether this worker runs stages for the peer that asked.
    accepts_from_you: bool,
    cpu_cores: u32,
    memory_gib: u32,
    max_tasks: u32,
    running: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum RefusalCode {
    CodeIdentityMismatch,
    UnknownStage,
    StaysLocal,
    NotAccepted,
    /// All slots in use: the stage waits for the worker.
    Busy,
    /// Memory admission refused it: not waited for past the peer wait, since
    /// a worker too small for the stage would otherwise hold it forever.
    NoMemory,
    BadRequest,
    /// The worker host's admission holds it (#144): its rules or ledger say
    /// not now. The refusal carries the reasons; ask again later, or place
    /// the stage elsewhere.
    Held,
    /// The worker host's admission refuses it outright (#144): a need its
    /// host can never meet, or an admission configuration it cannot use.
    NotAdmitted,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StageRefusal {
    code: RefusalCode,
    message: String,
    /// With [`RefusalCode::Held`]: why, each reason naming the worker's host.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    holds: Vec<HoldReason>,
    /// With [`RefusalCode::Held`]: when to ask again (the worker's admission
    /// poll interval), in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    retry_after_ms: Option<u64>,
}

impl StageRefusal {
    fn new(code: RefusalCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            holds: Vec::new(),
            retry_after_ms: None,
        }
    }

    /// The worker host's admission holds the stage for `holds`.
    fn held(holds: Vec<HoldReason>, retry_after: Duration) -> Self {
        Self {
            code: RefusalCode::Held,
            message: format!(
                "this worker's host admission holds it: {}",
                hold_list(&holds)
            ),
            holds,
            retry_after_ms: Some(u64::try_from(retry_after.as_millis()).unwrap_or(u64::MAX)),
        }
    }
}

/// Hold reasons as one line.
pub(crate) fn hold_list(holds: &[HoldReason]) -> String {
    if holds.is_empty() {
        return "held (no reason given)".to_string();
    }
    holds
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

async fn write_msg<T: Serialize>(
    send: &mut quinn::SendStream,
    message: &T,
) -> Result<(), TrainError> {
    let json = serde_json::to_vec(message)
        .map_err(|e| TrainError::other(format!("encode stage message: {e}")))?;
    if json.len() > MAX_STAGE_MESSAGE {
        return Err(TrainError::other(format!(
            "stage message too large: {} bytes",
            json.len()
        )));
    }
    let mut out = Vec::with_capacity(4 + json.len());
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    send.write_all(&out)
        .await
        .map_err(|e| TrainError::other(format!("write stage message: {e}")))
}

/// Read one message; `Ok(None)` when the other side finished its half cleanly.
async fn read_msg<T: DeserializeOwned>(
    recv: &mut quinn::RecvStream,
) -> Result<Option<T>, TrainError> {
    let mut len = [0u8; 4];
    match recv.read_exact(&mut len).await {
        Ok(()) => {}
        Err(quinn::ReadExactError::FinishedEarly(0)) => return Ok(None),
        Err(e) => return Err(TrainError::other(format!("read stage message: {e}"))),
    }
    let len = u32::from_le_bytes(len) as usize;
    if len > MAX_STAGE_MESSAGE {
        return Err(TrainError::other(format!(
            "stage message too large: {len} bytes"
        )));
    }
    let mut body = vec![0u8; len];
    recv.read_exact(&mut body)
        .await
        .map_err(|e| TrainError::other(format!("read stage message body: {e}")))?;
    serde_json::from_slice(&body)
        .map(Some)
        .map_err(|e| TrainError::other(format!("decode stage message: {e}")))
}

async fn open_stage_stream(
    conn: &quinn::Connection,
) -> Result<(quinn::SendStream, quinn::RecvStream), TrainError> {
    let (mut send, recv) = conn
        .open_bi()
        .await
        .map_err(|e| TrainError::other(format!("open stage stream: {e}")))?;
    send.write_all(&[STAGE_STREAM_TAG, STAGE_PLANE_VERSION])
        .await
        .map_err(|e| TrainError::other(format!("write stage stream header: {e}")))?;
    Ok((send, recv))
}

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
        }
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
        // Memory admission, as for a local run of the same stage.
        let envelope = stage.resource_envelope(&manifest.args);
        let footprint = crate::broker::Footprint {
            ram_bytes: envelope.ram_bytes.max(crate::broker::GIB),
            vram_mib: 0,
        };
        // The resource probe reads the host and may start a GPU tool, so it
        // stays off the task that serves this connection's other streams.
        let admitted = tokio::task::spawn_blocking(move || {
            crate::broker::tenant_quota::TenantAdmission::prepare(crate::tenant::Tenant::default())
                .and_then(|admission| {
                    admission.reserve(&footprint, crate::broker::admission::DEFAULT_FLOOR_GIB)
                })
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
        let (reply, signal) = match outcome {
            Ok(result) => {
                self.objects.grant(peer, result.content_id);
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

    /// Fetch the input, run the stage, publish the output.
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

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn read_stored(objects: &MeshObjects, id: ArtifactContentId) -> Option<StoredArtifact> {
    let bytes = objects.store().get(ObjectKey::Artifact(id)).await.ok()??;
    bincode::deserialize(&bytes).ok()
}

// ── submitter ─────────────────────────────────────────────────────────────

/// The execution adapter that places eligible stages on mesh peers
/// ([module docs](self)). Mode [`ExecutionMode::P2p`].
#[derive(Clone)]
pub struct MeshExecutionAdapter {
    inner: Arc<AdapterInner>,
}

struct AdapterInner {
    node: Arc<MeshNode>,
    objects: Arc<MeshObjects>,
    keypair: Arc<KeyPair>,
    policy: Arc<dyn DispatchPolicy>,
    identity: CodeIdentity,
    identity_digest: [u8; 32],
    peer_wait: Duration,
    generation: AtomicU64,
    peers: parking_lot::Mutex<HashMap<PeerId, PeerState>>,
    /// Each node's duration estimate of a stage (PT-PLACE); `None` leaves
    /// only speeds and adverts to the placement.
    estimator: Option<Arc<dyn RunEstimator>>,
    /// This machine's node identity and the node-to-peer bindings, for
    /// attributing a peer's runs to its node; without it no run names one.
    node_book: Option<Arc<dyn NodeBook>>,
    place_policy: cluster_place::Policy,
}

#[derive(Default)]
struct PeerState {
    /// The last hello (or why there was none), when, and on which connection.
    hello: Option<(Result<WorkerHello, String>, Instant, usize)>,
    in_flight: u32,
    dispatched: u64,
    busy_until: Option<Instant>,
    /// Until when the peer's host holds this submitter's stages (#144), and
    /// its reasons. A held peer is asked again after that, and is not waited
    /// for past the peer wait.
    held: Option<(Instant, String)>,
    /// The last advert (or `None` when it sent none), when, and on which
    /// connection (PT-PLACE).
    advert: Option<(Option<crate::p2p::cluster::NodeAdvert>, Instant, usize)>,
    /// Artifacts it holds: inputs it was sent and outputs it made (data
    /// locality; a worker reads an input from its own store first).
    holds: HashSet<ArtifactContentId>,
}

/// The order among tied peers: fewest in flight, least used, best
/// reputation, then peer id.
type LegacyRank = (u32, u64, i64, [u8; 32]);

/// One connected peer as the selection sees it.
struct Candidate {
    id: PeerId,
    conn: quinn::Connection,
    key: VerifyingKey,
    hello: WorkerHello,
    rank: (u32, u64, i64),
    /// The peer as cluster placement sees it, without this submitter's
    /// counts, which [`AdapterInner::reserve_best`] fills in.
    view: NodeView,
    /// Where the stage runs when this peer takes it: the host and node
    /// identity its advert names, for the submitter's history (PT-EST).
    placement: ExecutionPlacement,
    /// This machine's registry trusts the peer at `ADVERT_TRUST` or more,
    /// so it may bind a node identity.
    trusted: bool,
}

impl MeshExecutionAdapter {
    /// An adapter dispatching from `node` (which must have the scheduler
    /// capability), publishing inputs through `objects`, signing with
    /// `keypair`. Eligibility and trust come from `policy`; the code identity
    /// is this process's installed one.
    pub fn new(
        node: Arc<MeshNode>,
        objects: Arc<MeshObjects>,
        keypair: Arc<KeyPair>,
        policy: Arc<dyn DispatchPolicy>,
    ) -> Self {
        let identity = crate::framework::code_identity::current().clone();
        Self {
            inner: Arc::new(AdapterInner {
                node,
                objects,
                keypair,
                policy,
                identity_digest: identity.digest(),
                identity,
                peer_wait: DEFAULT_PEER_WAIT,
                generation: AtomicU64::new(0),
                peers: parking_lot::Mutex::new(HashMap::new()),
                estimator: None,
                node_book: None,
                place_policy: cluster_place::Policy::default(),
            }),
        }
    }

    fn inner_mut(&mut self) -> &mut AdapterInner {
        Arc::get_mut(&mut self.inner).expect("configure the adapter before sharing it")
    }

    /// How long an eligible stage waits for a capable peer before its attempt
    /// fails as unavailable (default [`DEFAULT_PEER_WAIT`]). Configure before
    /// the adapter is shared.
    pub fn with_peer_wait(mut self, wait: Duration) -> Self {
        self.inner_mut().peer_wait = wait;
        self
    }

    /// Estimate each peer's run of a stage with `estimator` (the run history
    /// by node, PT-PLACE), so the peer with the earliest estimated finish is
    /// chosen. Without one only calibrated speeds, profiles and load decide.
    /// Configure before the adapter is shared.
    pub(crate) fn with_estimator(mut self, estimator: Arc<dyn RunEstimator>) -> Self {
        self.inner_mut().estimator = Some(estimator);
        self
    }

    /// Attribute each stage a peer runs to the peer's node identity through
    /// `book` (PT-EST): this machine's identity is never accepted from a
    /// peer, and a node bound to one peer is never accepted from another.
    /// Configure before the adapter is shared.
    pub(crate) fn with_node_book(mut self, book: Arc<dyn NodeBook>) -> Self {
        self.inner_mut().node_book = Some(book);
        self
    }

    /// Dispatch under `identity` instead of this process's installed one
    /// (tests, and tools that host several builds). Configure before the
    /// adapter is shared.
    pub fn with_code_identity(mut self, identity: CodeIdentity) -> Self {
        let inner = self.inner_mut();
        inner.identity_digest = identity.digest();
        inner.identity = identity;
        self
    }
}

#[async_trait]
impl ExecutionAdapter for MeshExecutionAdapter {
    fn mode(&self) -> ExecutionMode {
        ExecutionMode::P2p
    }

    async fn submit(
        &self,
        request: ExecutionRequest,
    ) -> Result<Box<dyn ExecutionHandle>, ExecutionFailure> {
        if request.protocol_version != EXECUTION_PROTOCOL_VERSION {
            return Err(ExecutionFailure::protocol(format!(
                "execution protocol {} unsupported (want {EXECUTION_PROTOCOL_VERSION})",
                request.protocol_version
            )));
        }
        if request.input.is_none() {
            return Err(ExecutionFailure::protocol(
                "a mesh dispatch needs the portable input",
            ));
        }
        if request.tenant.is_restricted()
            || request.data_class == crate::framework::execution::DataClassification::Restricted
        {
            return Err(ExecutionFailure::protocol(
                "restricted data never leaves this machine",
            ));
        }
        let lifecycle = ExecutionLifecycle::new(ExecutionMode::P2p);
        let cancel = CancellationToken::new();
        let placement = Arc::new(parking_lot::Mutex::new(None));
        let task = tokio::spawn(run_dispatch(
            self.inner.clone(),
            request,
            lifecycle.clone(),
            cancel.clone(),
            placement.clone(),
        ));
        Ok(Box::new(MeshHandle {
            lifecycle,
            cancel,
            task,
            placement,
        }))
    }
}

struct MeshHandle {
    lifecycle: ExecutionLifecycle,
    cancel: CancellationToken,
    task: tokio::task::JoinHandle<()>,
    /// The peer that took the stage, once one did.
    placement: Arc<parking_lot::Mutex<Option<ExecutionPlacement>>>,
}

impl Drop for MeshHandle {
    fn drop(&mut self) {
        // Dropping the dispatch task drops its stream, which the worker sees
        // as the end of the submitter and stops the stage.
        self.task.abort();
    }
}

#[async_trait]
impl ExecutionHandle for MeshHandle {
    async fn snapshot(&self) -> Result<ExecutionSnapshot, ExecutionFailure> {
        Ok(self.lifecycle.snapshot())
    }

    fn placement(&self) -> Option<ExecutionPlacement> {
        self.placement.lock().clone()
    }

    async fn cancel(&self) -> Result<(), ExecutionFailure> {
        self.cancel.cancel();
        // Give the dispatch task the chance to put the cancel on the wire.
        let deadline = Instant::now() + CANCEL_GRACE;
        while self.lifecycle.snapshot().terminal.is_none() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let _ = self.lifecycle.finish(
            None,
            ExecutionTerminal::Cancelled {
                reason: "cancelled by the submitter".into(),
            },
        );
        Ok(())
    }
}

/// This machine's node identity and which peer holds each node identity,
/// as the mesh adapter needs them to attribute a peer's runs.
pub(crate) trait NodeBook: Send + Sync {
    /// This machine's node identity.
    fn local_id(&self) -> Option<String>;
    /// Bind `node` to peer `peer` (full peer id), or check the binding:
    /// `false` when another peer holds it, or when `trusted` is false
    /// (the registry trusts the peer below `ADVERT_TRUST`).
    fn bind(&self, node: &str, peer: &str, trusted: bool) -> bool;
}

/// [`NodeBook`] over `broker::node_identity` and the run history's
/// bindings (`history::bind_node_peer`).
pub(crate) struct HistoryNodeBook {
    local_id: Option<String>,
    /// The history directory; `None` is the default one.
    history: Option<std::path::PathBuf>,
    /// The peer registry on disk, read again for each new binding.
    registry: Option<std::path::PathBuf>,
}

impl HistoryNodeBook {
    /// This machine's identity, the default history, and the peer
    /// registry at `registry`.
    pub(crate) fn read(registry: Option<std::path::PathBuf>) -> Self {
        Self {
            local_id: crate::broker::node_identity::local_id(),
            history: None,
            registry,
        }
    }
}

/// Whether the registry at `path`, read now, trusts `peer` (full peer id)
/// at [`ADVERT_TRUST`](crate::p2p::node::ADVERT_TRUST) or more.
fn registry_trusts(path: Option<&std::path::Path>, peer: &str) -> bool {
    let Some(path) = path else {
        return false;
    };
    match crate::p2p::registry::PeerRegistry::load(path) {
        Ok(registry) => registry.list().iter().any(|p| {
            p.id.to_string() == peer && p.trust.level() >= crate::p2p::node::ADVERT_TRUST.level()
        }),
        Err(e) => {
            tracing::warn!("node binding: peer registry: {e}");
            false
        }
    }
}

impl NodeBook for HistoryNodeBook {
    fn local_id(&self) -> Option<String> {
        self.local_id.clone()
    }

    fn bind(&self, node: &str, peer: &str, trusted: bool) -> bool {
        // The snapshot from this process's start and the registry on disk,
        // read under the history lock, must both trust the peer.
        let registry = self.registry.as_deref();
        let trusted_now = || trusted && registry_trusts(registry, peer);
        let bound = match &self.history {
            Some(dir) => crate::broker::history::bind_node_peer_in(dir, node, peer, &trusted_now),
            None => crate::broker::history::bind_node_peer(node, peer, &trusted_now),
        };
        bound.unwrap_or_else(|e| {
            tracing::warn!("node binding of {node}: {e}");
            false
        })
    }
}

/// Where a stage runs when peer `id` takes it: target `p2p`. Its advert's
/// host and node identity count only when the advert is the peer's own
/// (its `peer_id` is the authenticated `id` of the connection) and the node
/// is not `local_node`, this machine's identity; otherwise the host is the
/// peer's short id and no node is named, so the run is never counted as
/// this machine's or as another node's. [`bound`] then checks that no other
/// peer holds the node.
fn placement_of(
    id: &PeerId,
    advert: Option<&crate::p2p::cluster::NodeAdvert>,
    local_node: Option<&str>,
) -> ExecutionPlacement {
    let own = advert.filter(|a| !a.withheld && a.peer_id == id.to_string());
    let node = own
        .map(|a| a.node.as_str())
        .filter(|n| !n.is_empty() && Some(*n) != local_node);
    match (own, node) {
        (Some(advert), Some(node)) => {
            let host = Some(advert.host.as_str())
                .filter(|h| !h.is_empty())
                .map_or_else(|| id.short(), str::to_string);
            ExecutionPlacement::new("p2p")
                .with_host(host)
                .with_node(node)
        }
        _ => anonymous(id),
    }
}

/// The placement of peer `id` when nothing it says about itself counts: its
/// short id as the host, and no node.
fn anonymous(id: &PeerId) -> ExecutionPlacement {
    ExecutionPlacement::new("p2p").with_host(id.short())
}

/// `placement` once `bind` (the history's node binding,
/// `history::bind_node_peer`) agrees that its node belongs to peer `id`;
/// otherwise the placement of a peer that names no node.
fn bound(
    placement: ExecutionPlacement,
    id: &PeerId,
    bind: impl FnOnce(&str, &str) -> bool,
) -> ExecutionPlacement {
    match placement.node.as_deref() {
        Some(node) if bind(node, &id.to_string()) => placement,
        Some(_) => anonymous(id),
        None => placement,
    }
}

fn unavailable(message: String) -> ExecutionFailure {
    let mut failure = ExecutionFailure::unavailable(message);
    // Waiting again would wait the same way: the wait is configured.
    failure.retryable = false;
    failure
}

fn trust_hint(id: &PeerId, class: DataClass) -> String {
    match class {
        DataClass::Internal => format!(
            "internal data needs a registered or trusted peer: `blut p2p peers trust \
             {} registered` on this machine",
            id.short()
        ),
        _ => format!("{class:?} data may not go to it under the trust matrix"),
    }
}

impl AdapterInner {
    async fn hello(&self, id: &PeerId, conn: &quinn::Connection) -> Result<WorkerHello, String> {
        let stable = conn.stable_id();
        if let Some(state) = self.peers.lock().get(id)
            && let Some((hello, at, conn_id)) = &state.hello
            && *conn_id == stable
            && at.elapsed() < HELLO_TTL
        {
            return hello.clone();
        }
        let exchange = async {
            let (mut send, mut recv) = open_stage_stream(conn).await?;
            write_msg(&mut send, &StageRequest::Hello).await?;
            let _ = send.finish();
            match read_msg::<StageReply>(&mut recv).await? {
                Some(StageReply::Hello(hello)) => Ok(hello),
                Some(StageReply::Refused(refusal)) => Err(TrainError::other(refusal.message)),
                Some(_) => Err(TrainError::other("unexpected reply to hello")),
                None => Err(TrainError::other("no reply to hello")),
            }
        };
        let hello = match tokio::time::timeout(CONTROL_TIMEOUT, exchange).await {
            Ok(Ok(hello)) => Ok(hello),
            Ok(Err(e)) => Err(e.to_string()),
            Err(_) => Err("no answer on the stage plane".to_string()),
        };
        self.peers.lock().entry(id.clone()).or_default().hello =
            Some((hello.clone(), Instant::now(), stable));
        hello
    }

    /// The peer's advert (PT-PLACE), cached for [`ADVERT_TTL`] per
    /// connection. `None` from a peer that sends none (an older node, one
    /// that is not a `p2p node`, or one whose registry does not trust this
    /// submitter and so withholds it): it is placed by its hello alone.
    async fn advert(
        &self,
        id: &PeerId,
        conn: &quinn::Connection,
    ) -> Option<crate::p2p::cluster::NodeAdvert> {
        let stable = conn.stable_id();
        if let Some(state) = self.peers.lock().get(id)
            && let Some((advert, at, conn_id)) = &state.advert
            && *conn_id == stable
            && at.elapsed() < ADVERT_TTL
        {
            return advert.clone();
        }
        let advert =
            match tokio::time::timeout(CONTROL_TIMEOUT, self.node.request_advert(conn)).await {
                // A peer that does not trust this submitter withholds all
                // but its identity (`ADVERT_TRUST`): placed by its hello.
                Ok(Ok(advert)) if !advert.withheld => Some(advert),
                Ok(Ok(_)) => {
                    tracing::debug!("peer {}: withholds its advert", id.short());
                    None
                }
                Ok(Err(e)) => {
                    tracing::debug!("peer {}: no advert: {e}", id.short());
                    None
                }
                Err(_) => None,
            };
        self.peers.lock().entry(id.clone()).or_default().advert =
            Some((advert.clone(), Instant::now(), stable));
        advert
    }

    /// The peer as cluster placement sees it: its advert, else its hello.
    fn view_of(
        id: &PeerId,
        hello: &WorkerHello,
        advert: Option<&crate::p2p::cluster::NodeAdvert>,
    ) -> NodeView {
        let mut view = match advert {
            Some(advert) => advert.node_view(),
            None => {
                let mut view = NodeView::new(id.short());
                view.cpus = hello.cpu_cores;
                view.ram_bytes = u64::from(hello.memory_gib) << 30;
                view
            }
        };
        view.running = view.running.max(hello.running);
        // The hello is what the worker accepts by.
        view.max_tasks = Some(hello.max_tasks);
        view
    }

    /// Every connected peer that may take this stage now, and why each other
    /// connected peer may not. `busy` counts capable peers that are full.
    /// A peer whose profile in force caps BLUT below what `work` needs is
    /// passed over (PARTICIPATION.md P4).
    async fn candidates(
        &self,
        request: &ExecutionRequest,
        excluded: &HashMap<PeerId, String>,
        work: &Work,
    ) -> (Vec<Candidate>, Vec<String>, usize) {
        let class = DataClass::from(request.data_class);
        let resources = ResourceRequest {
            cpu_cores: request.resources.cpu_cores,
            memory_gib: request.resources.memory_gib,
            gpu: request.resources.gpu,
            gpu_vram_gib: request.resources.gpu_vram_gib,
        };
        let mut out = Vec::new();
        let mut passed_over = Vec::new();
        let mut busy = 0usize;
        let mut reachable = Vec::new();
        for id in self.node.connected_peers().await {
            if let Some(reason) = excluded.get(&id) {
                passed_over.push(format!("{}: {reason}", id.short()));
                continue;
            }
            if let (Some(conn), Some(key)) = (
                self.node.connection_to(&id).await,
                self.node.peer_pubkey(&id).await,
            ) {
                reachable.push((id, conn, key));
            }
        }
        let (hellos, adverts) = futures::future::join(
            futures::future::join_all(reachable.iter().map(|(id, conn, _)| self.hello(id, conn))),
            futures::future::join_all(reachable.iter().map(|(id, conn, _)| self.advert(id, conn))),
        )
        .await;
        for (((id, conn, key), hello), advert) in reachable.into_iter().zip(hellos).zip(adverts) {
            let name = id.short();
            let hello = match hello {
                Ok(hello) => hello,
                Err(e) => {
                    passed_over.push(format!(
                        "{name}: does not run stages ({e}); a `p2p node` worker of this \
                         release answers on the stage plane"
                    ));
                    continue;
                }
            };
            if hello.code_identity.digest() != self.identity_digest {
                passed_over.push(format!(
                    "{name}: runs {}, not this submitter's {}",
                    hello.code_identity, self.identity
                ));
                continue;
            }
            if !hello.accepts_from_you {
                passed_over.push(format!(
                    "{name}: does not accept stages from this machine; start it with \
                     --coordinator-pubkey {}",
                    crate::p2p::peer::PeerId::from_pubkey(&self.keypair.verifying).short()
                ));
                continue;
            }
            let (trust, reputation) = self
                .node
                .peer_trust_and_reputation(&id)
                .await
                .unwrap_or((TrustLevel::Anonymous, 0.5));
            let mut info = PeerInfo::new(
                key,
                x25519_dalek::PublicKey::from(hello.x25519_pub),
                trust,
                PeerCapabilities {
                    cpu_cores: hello.cpu_cores,
                    memory_gib: hello.memory_gib,
                    gpu_model: None,
                    gpu_vram_gib: None,
                },
            );
            info.reputation = reputation;
            if self
                .policy
                .select_peer(&request.stage_name, &resources, class, &[info])
                .is_none()
            {
                let why = if resources.gpu {
                    "the stage needs a GPU, and a mesh worker does not place GPU stages".to_string()
                } else if DispatchMatrix::default().can_dispatch(class, trust) {
                    format!(
                        "has {} cores and {} GiB, the stage asks for {} and {}",
                        hello.cpu_cores,
                        hello.memory_gib,
                        resources.cpu_cores,
                        resources.memory_gib
                    )
                } else {
                    format!("holds {} trust; {}", trust.label(), trust_hint(&id, class))
                };
                passed_over.push(format!("{name}: {why}"));
                continue;
            }
            let state = {
                let peers = self.peers.lock();
                peers
                    .get(&id)
                    .map(|s| (s.in_flight, s.dispatched, s.busy_until, s.held.clone()))
                    .unwrap_or((0, 0, None, None))
            };
            let (in_flight, dispatched, busy_until, held) = state;
            if let Some((_, holds)) = held.filter(|(until, _)| *until > Instant::now()) {
                passed_over.push(format!("{name}: its host holds the stage ({holds})"));
                continue;
            }
            if in_flight >= hello.max_tasks || busy_until.is_some_and(|t| t > Instant::now()) {
                busy += 1;
                passed_over.push(format!("{name}: busy"));
                continue;
            }
            let view = Self::view_of(&id, &hello, advert.as_ref());
            if let Some(why) = cluster_place::refusal(work, &view) {
                passed_over.push(format!("{name}: {why}"));
                continue;
            }
            let rank = (in_flight, dispatched, -((reputation * 1_000_000.0) as i64));
            let local_node = self.node_book.as_ref().and_then(|b| b.local_id());
            let placement = placement_of(&id, advert.as_ref(), local_node.as_deref());
            out.push(Candidate {
                id,
                conn,
                key,
                hello,
                rank,
                view,
                placement,
                trusted: trust.level() >= crate::p2p::node::ADVERT_TRUST.level(),
            });
        }
        if let Some(estimator) = self.estimator.clone() {
            let asks: Vec<String> = out.iter().map(|c| c.view.id.clone()).collect();
            let workload = work.workload.clone();
            let runs = tokio::task::spawn_blocking(move || {
                asks.iter()
                    .map(|node| estimator.run_ms(&workload, node))
                    .collect::<Vec<_>>()
            })
            .await
            .unwrap_or_default();
            for (candidate, run) in out.iter_mut().zip(runs) {
                candidate.view.run = run;
            }
        }
        out.sort_by(|a, b| a.rank.cmp(&b.rank).then_with(|| a.id.0.cmp(&b.id.0)));
        (out, passed_over, busy)
    }

    fn sign(&self, manifest: TaskManifest) -> StageDispatch {
        sign_dispatch(&self.keypair, &self.identity, manifest)
    }
}

/// Sign `manifest`, and the dispatch of it under `identity`, with `keypair`.
fn sign_dispatch(
    keypair: &KeyPair,
    identity: &CodeIdentity,
    mut manifest: TaskManifest,
) -> StageDispatch {
    manifest.signature = keypair.sign(&manifest.sign_payload());
    let signature = keypair.sign(&dispatch_payload(&manifest, &identity.digest()));
    StageDispatch {
        manifest,
        code_identity: identity.clone(),
        signature: signature_hex(&signature),
    }
}

/// What came of offering the stage to one peer.
enum Offer {
    Accepted(quinn::SendStream, quinn::RecvStream),
    Refused(StageRefusal),
    Lost(String),
}

async fn offer(
    candidate: &Candidate,
    dispatch: &StageDispatch,
    cancel: &CancellationToken,
) -> Offer {
    let attempt = async {
        let (mut send, mut recv) = open_stage_stream(&candidate.conn).await?;
        write_msg(&mut send, &StageRequest::Run(Box::new(dispatch.clone()))).await?;
        match read_msg::<StageReply>(&mut recv).await? {
            Some(StageReply::Accepted) => Ok::<_, TrainError>(Offer::Accepted(send, recv)),
            Some(StageReply::Refused(refusal)) => Ok(Offer::Refused(refusal)),
            Some(_) => Ok(Offer::Lost("unexpected reply to a dispatch".into())),
            None => Ok(Offer::Lost("the worker closed the stream".into())),
        }
    };
    tokio::select! {
        result = tokio::time::timeout(CONTROL_TIMEOUT * 2, attempt) => match result {
            Ok(Ok(offer)) => offer,
            Ok(Err(e)) => Offer::Lost(e.to_string()),
            Err(_) => Offer::Lost("no answer to the dispatch".into()),
        },
        _ = cancel.cancelled() => Offer::Lost("cancelled".into()),
    }
}

async fn run_dispatch(
    inner: Arc<AdapterInner>,
    mut request: ExecutionRequest,
    lifecycle: ExecutionLifecycle,
    cancel: CancellationToken,
    placed: Arc<parking_lot::Mutex<Option<ExecutionPlacement>>>,
) {
    let finish_failed = |failure: ExecutionFailure| {
        let _ = lifecycle.finish(None, ExecutionTerminal::Failed { failure });
    };
    let stage_name = request.stage_name.clone();
    let input = request.input.take().expect("checked in submit");
    let input_id = input.manifest.content_id;

    // Publish the input where the chosen worker can pull it.
    let _ = lifecycle.transition(ExecutionPhase::UploadingInput, None);
    let bytes = match bincode::serialize(&input) {
        Ok(bytes) => bytes,
        Err(e) => return finish_failed(ExecutionFailure::artifact(format!("encode input: {e}"))),
    };
    drop(input);
    let work = Work {
        workload: stage_name.clone(),
        class: request.queue_class.unwrap_or(QueueClass::Batch),
        needs: PlaceNeeds {
            cpu_cores: f64::from(request.resources.cpu_cores),
            ram_bytes: u64::from(request.resources.memory_gib) << 30,
            gpus: u32::from(request.resources.gpu),
        },
        input_bytes: bytes.len() as u64,
    };
    if let Err(e) = inner
        .objects
        .store()
        .put(ObjectKey::Artifact(input_id), bytes)
        .await
    {
        return finish_failed(ExecutionFailure::new(
            ExecutionFailureKind::Storage,
            "EXECUTION_STORAGE",
            format!("publish input of '{stage_name}': {e}"),
        ));
    }
    let _ = lifecycle.transition(ExecutionPhase::Queued, None);

    let args_bytes = serde_json::to_vec(&request.args).unwrap_or_default();
    let manifest = TaskManifest {
        protocol_version: TASK_PROTOCOL_VERSION,
        task_id: request.execution_id.clone(),
        coordinator_id: PeerId::from_pubkey(&inner.keypair.verifying),
        stage_name: stage_name.clone(),
        stage_schema: request.stage_schema,
        input_content_id: input_id,
        invocation_key: request.invocation_key,
        args_hash: ContentHash::of_bytes(&args_bytes),
        expected_content_id: request.expected_content_id,
        args: request.args.clone(),
        resources: ResourceRequest {
            cpu_cores: request.resources.cpu_cores,
            memory_gib: request.resources.memory_gib,
            gpu: request.resources.gpu,
            gpu_vram_gib: request.resources.gpu_vram_gib,
        },
        data_class: request.data_class.into(),
        timeout_secs: request.deadline.hard_remaining().as_secs().max(1),
        deadline: request.deadline,
        encrypted_input: None,
        signature: Signature::from_bytes(&[0u8; 64]),
        queue_class: request.queue_class,
    };
    let dispatch = inner.sign(manifest);

    // Find a peer that takes it.
    let waited = Instant::now();
    let mut excluded: HashMap<PeerId, String> = HashMap::new();
    let mut announced = false;
    let (chosen, mut send, mut recv) = loop {
        if cancel.is_cancelled() {
            let _ = lifecycle.finish(
                None,
                ExecutionTerminal::Cancelled {
                    reason: "cancelled before a peer took it".into(),
                },
            );
            return;
        }
        let (mut candidates, mut passed_over, busy) =
            inner.candidates(&request, &excluded, &work).await;
        let mut accepted = None;
        // Choose and reserve under one lock, from the counts as they are now:
        // stages placed concurrently each see the others' reservations, so
        // they spread instead of all picking the peer that looked idlest.
        while let Some((candidate, why)) = inner.reserve_best(&mut candidates, &work, input_id) {
            inner.objects.grant(&candidate.id, input_id);
            match offer(&candidate, &dispatch, &cancel).await {
                Offer::Accepted(send, recv) => {
                    tracing::info!(
                        "stage {stage_name}: placed on {} ({}): {why}",
                        candidate.id.short(),
                        candidate.view.label
                    );
                    inner.note_holds(&candidate.id, input_id);
                    let (placement, peer, trusted) = (
                        candidate.placement.clone(),
                        candidate.id.clone(),
                        candidate.trusted,
                    );
                    let book = inner.node_book.clone();
                    let placement = tokio::task::spawn_blocking(move || {
                        bound(placement, &peer, |node, peer| {
                            book.is_some_and(|book| book.bind(node, peer, trusted))
                        })
                    })
                    .await
                    .unwrap_or_else(|_| ExecutionPlacement::new("p2p"));
                    *placed.lock() = Some(placement);
                    accepted = Some((candidate, send, recv));
                    break;
                }
                Offer::Refused(refusal) if refusal.code == RefusalCode::Busy => {
                    inner.release(&candidate.id, true);
                    inner
                        .peers
                        .lock()
                        .entry(candidate.id.clone())
                        .or_default()
                        .busy_until = Some(Instant::now() + BUSY_BACKOFF);
                }
                // The peer's host holds it (#144): try the other peers now,
                // and this one again once its admission polls again.
                Offer::Refused(refusal) if refusal.code == RefusalCode::Held => {
                    inner.release(&candidate.id, true);
                    let holds = hold_list(&refusal.holds);
                    let backoff = refusal
                        .retry_after_ms
                        .map_or(HELD_BACKOFF, Duration::from_millis)
                        .clamp(HELD_BACKOFF_MIN, HELD_BACKOFF_MAX);
                    let changed = {
                        let mut peers = inner.peers.lock();
                        let state = peers.entry(candidate.id.clone()).or_default();
                        let changed = state.held.as_ref().is_none_or(|(_, last)| *last != holds);
                        state.held = Some((Instant::now() + backoff, holds.clone()));
                        changed
                    };
                    if changed {
                        tracing::info!(
                            "stage {stage_name}: the host of {} holds it: {holds}",
                            candidate.id.short()
                        );
                    }
                    passed_over.push(format!(
                        "{}: its host holds the stage ({holds})",
                        candidate.id.short()
                    ));
                }
                Offer::Refused(refusal) => {
                    inner.release(&candidate.id, true);
                    tracing::info!(
                        "stage {stage_name}: {} refused it: {}",
                        candidate.id.short(),
                        refusal.message
                    );
                    excluded.insert(candidate.id.clone(), refusal.message);
                }
                Offer::Lost(reason) => {
                    inner.release(&candidate.id, true);
                    excluded.insert(candidate.id.clone(), reason);
                }
            }
        }
        if let Some(found) = accepted {
            break found;
        }
        // Candidates `reserve_best` left behind were full when it looked.
        let busy = busy + candidates.len();
        let waiting_for_busy = busy > 0 && !request.deadline.hard_remaining().is_zero();
        if !waiting_for_busy && waited.elapsed() >= inner.peer_wait {
            let seen = if passed_over.is_empty() {
                "no peer is connected".to_string()
            } else {
                passed_over.join("; ")
            };
            return finish_failed(unavailable(format!(
                "no mesh peer could take stage '{stage_name}' within {}s, so it did not \
                 run (--launcher p2p never runs an eligible stage on the submitting \
                 machine instead): {seen}",
                inner.peer_wait.as_secs()
            )));
        }
        if !announced {
            tracing::info!("stage {stage_name}: waiting for a mesh peer that can take it");
            announced = true;
        }
        tokio::select! {
            _ = tokio::time::sleep(WAIT_POLL) => {}
            _ = cancel.cancelled() => {}
        }
    };

    let generation = inner.generation.fetch_add(1, Ordering::Relaxed) + 1;
    let assignment = Assignment::new(chosen.id.short(), generation);
    // `reserve_best` counted it; the guard gives the slot back when the
    // stage ends, however it ends.
    let _guard = InFlight {
        inner: inner.clone(),
        id: chosen.id.clone(),
    };
    let _ = lifecycle.transition(ExecutionPhase::Assigned, Some(assignment.clone()));
    tracing::info!(
        "stage {stage_name} → peer {} at {} (same code identity)",
        chosen.id.short(),
        chosen.conn.remote_address()
    );
    let started = Instant::now();

    // Follow the stage on the worker.
    let terminal = loop {
        tokio::select! {
            reply = read_msg::<StageReply>(&mut recv) => match reply {
                Ok(Some(StageReply::Running)) => {
                    let _ = lifecycle.transition(ExecutionPhase::Running, None);
                }
                Ok(Some(StageReply::Done(result))) => break Ok(*result),
                Ok(Some(StageReply::Failed(failure))) => break Err(Some(failure)),
                Ok(Some(StageReply::Cancelled { reason })) => {
                    break Err(Some(ExecutionFailure::disconnected(format!(
                        "peer {} stopped stage '{stage_name}': {reason}",
                        chosen.id.short()
                    ))));
                }
                Ok(Some(_)) => continue,
                Ok(None) | Err(_) => {
                    let why = match reply {
                        Err(e) => e.to_string(),
                        _ => "it closed the stream".into(),
                    };
                    break Err(Some(ExecutionFailure::disconnected(format!(
                        "lost peer {} while it ran stage '{stage_name}': {why}",
                        chosen.id.short()
                    ))));
                }
            },
            _ = cancel.cancelled() => {
                let _ = write_msg(&mut send, &StageRequest::Cancel {
                    reason: "the run was cancelled".into(),
                }).await;
                let _ = send.finish();
                // Wait briefly for the worker to confirm.
                let _ = tokio::time::timeout(CANCEL_GRACE, async {
                    while let Ok(Some(reply)) = read_msg::<StageReply>(&mut recv).await {
                        if matches!(reply, StageReply::Cancelled { .. } | StageReply::Done(_) | StageReply::Failed(_)) {
                            break;
                        }
                    }
                }).await;
                break Err(None);
            }
        }
    };
    let result = match terminal {
        Ok(result) => result,
        Err(None) => {
            let _ = lifecycle.finish(
                None,
                ExecutionTerminal::Cancelled {
                    reason: "cancelled".into(),
                },
            );
            return;
        }
        Err(Some(failure)) => {
            tracing::warn!(
                "stage {stage_name} failed on peer {}: {failure}",
                chosen.id.short()
            );
            inner.record(&chosen, false).await;
            let _ = lifecycle.finish(Some(&assignment), ExecutionTerminal::Failed { failure });
            return;
        }
    };
    // The result must come from the worker it was sent to, for this task.
    let worker_id = PeerId::from_pubkey(&chosen.key);
    let bad_result = if result.peer_id != worker_id {
        Some(format!(
            "the result names peer {}, not {}",
            result.peer_id.short(),
            worker_id.short()
        ))
    } else if result.task_id != dispatch.manifest.task_id {
        Some("the result is for a different task".to_string())
    } else if !verify(&chosen.key, &result.sign_payload(), &result.signature) {
        Some("the result signature does not verify against the worker's key".to_string())
    } else {
        None
    };
    if let Some(why) = bad_result {
        inner.record(&chosen, false).await;
        let _ = lifecycle.finish(
            Some(&assignment),
            ExecutionTerminal::Failed {
                failure: ExecutionFailure::artifact(format!(
                    "stage '{stage_name}' on peer {}: {why}",
                    chosen.id.short()
                )),
            },
        );
        return;
    }
    let _ = lifecycle.transition(ExecutionPhase::Running, None);
    let _ = lifecycle.transition(ExecutionPhase::DownloadingOutput, None);
    let fetch_started = Instant::now();
    let fetched = match read_stored(&inner.objects, result.content_id).await {
        Some(stored) => Ok(stored),
        None => {
            inner
                .objects
                .fetch_artifact(
                    &chosen.conn,
                    result.content_id,
                    request.deadline.hard_remaining(),
                )
                .await
        }
    };
    let stored = match fetched {
        Ok(stored) => stored,
        Err(e) => {
            inner.record(&chosen, false).await;
            let _ = lifecycle.finish(
                Some(&assignment),
                ExecutionTerminal::Failed {
                    failure: ExecutionFailure::transport(format!(
                        "fetch the output of '{stage_name}' from peer {}: {e}",
                        chosen.id.short()
                    )),
                },
            );
            return;
        }
    };
    tracing::info!(
        "stage {stage_name} ran on peer {} in {} ms ({} ms there); output {} bytes back in {} ms",
        chosen.id.short(),
        started.elapsed().as_millis(),
        result.wall_time_ms,
        stored.pack.len(),
        fetch_started.elapsed().as_millis()
    );
    inner.record(&chosen, true).await;
    inner.note_holds(&chosen.id, result.content_id);
    let _ = lifecycle.finish(
        Some(&assignment),
        ExecutionTerminal::Succeeded {
            artifact: ExecutionArtifact {
                content_id: result.content_id,
                stored: Some(stored),
            },
            wall_time_ms: result.wall_time_ms,
        },
    );
    let _ = send.finish();
}

impl AdapterInner {
    /// Take the best of `candidates` for `work` with the current counts,
    /// skipping full or busy peers, and count it as in flight and used before
    /// the lock is released. Best is the earliest estimated finish
    /// (`cluster_place::choose`: the peer's run estimate, speed, profile
    /// headroom and load, and whether it holds the input); among ties the
    /// fewest in flight, then the least used, then reputation. Returns why
    /// it was chosen.
    fn reserve_best(
        &self,
        candidates: &mut Vec<Candidate>,
        work: &Work,
        input: ArtifactContentId,
    ) -> Option<(Candidate, String)> {
        let mut peers = self.peers.lock();
        let now = Instant::now();
        let mut open: Vec<(usize, NodeView, LegacyRank)> = candidates
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let state = peers.get(&c.id);
                let in_flight = state.map_or(0, |s| s.in_flight);
                let busy = state
                    .and_then(|s| s.busy_until)
                    .is_some_and(|until| until > now);
                (in_flight < c.hello.max_tasks && !busy).then(|| {
                    let dispatched = state.map_or(0, |s| s.dispatched);
                    let mut view = c.view.clone();
                    view.in_flight = in_flight;
                    view.max_tasks = Some(c.hello.max_tasks);
                    view.holds_input = state.is_some_and(|s| s.holds.contains(&input));
                    (i, view, (in_flight, dispatched, c.rank.2, c.id.0))
                })
            })
            .collect();
        open.sort_by_key(|(_, _, rank)| *rank);
        let views: Vec<NodeView> = open.iter().map(|(_, view, _)| view.clone()).collect();
        let choice = cluster_place::choose(work, &views, &self.place_policy);
        let best = open[choice.chosen_index?].0;
        let candidate = candidates.swap_remove(best);
        let state = peers.entry(candidate.id.clone()).or_default();
        state.in_flight += 1;
        state.dispatched += 1;
        Some((candidate, choice.why))
    }

    /// Remember that `id` holds `content` (locality).
    fn note_holds(&self, id: &PeerId, content: ArtifactContentId) {
        let mut peers = self.peers.lock();
        let holds = &mut peers.entry(id.clone()).or_default().holds;
        if holds.len() >= HOLDS_CAP {
            holds.clear();
        }
        holds.insert(content);
    }

    /// Undo [`reserve_best`](Self::reserve_best) for a peer that did not
    /// take the stage.
    fn release(&self, id: &PeerId, unused: bool) {
        if let Some(state) = self.peers.lock().get_mut(id) {
            state.in_flight = state.in_flight.saturating_sub(1);
            if unused {
                state.dispatched = state.dispatched.saturating_sub(1);
            }
        }
    }

    async fn record(&self, candidate: &Candidate, success: bool) {
        self.node
            .record_peer_outcome(&candidate.key, Some(candidate.hello.x25519_pub), success)
            .await;
    }
}

struct InFlight {
    inner: Arc<AdapterInner>,
    id: PeerId,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.inner.release(&self.id, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::artifact::{Artifact, InvocationKey};
    use crate::framework::artifact_store::capture;
    use crate::framework::code_identity::BuildIdentity;
    use crate::framework::cookbook::Cookbook;
    use crate::framework::error::StageError;
    use crate::framework::execution::{
        DataClassification, ExecutionDeadline, ExecutionResources, ExecutionResult, drive_execution,
    };
    use crate::framework::object_store::ObjectStore;
    use crate::framework::stage::{ErasedArtifact, ErasedStageCtor, Stage, StagePlacement};
    use crate::p2p::node::{MeshTaskRunner, NodeCapabilities};
    use crate::p2p::registry::PeerRegistry;
    use crate::p2p::smoke::{SMOKE_STAGE, SmokeEcho, SmokeText};
    use crate::recipes::recipe::RecipeDef;
    use std::net::SocketAddr;

    /// Holds until cancelled, leaving marker files where its args say: what a
    /// long remote stage looks like to cancel and to a lost submitter.
    struct Hold;

    #[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
    struct HoldArgs {
        markers: String,
    }

    #[async_trait]
    impl Stage for Hold {
        const NAME: &'static str = "mesh_exec_test.hold";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [crate::framework::Resource] = &[];
        type Input = SmokeText;
        type Output = SmokeText;
        type Args = HoldArgs;
        async fn run(
            &self,
            ctx: &StageContext,
            input: SmokeText,
            args: &HoldArgs,
        ) -> Result<SmokeText, StageError> {
            let markers = std::path::Path::new(&args.markers);
            std::fs::write(markers.join("started"), b"").unwrap();
            tokio::select! {
                _ = ctx.cancel.cancelled() => {
                    std::fs::write(markers.join("cancelled"), b"").unwrap();
                    Err(StageError::Cancelled)
                }
                _ = tokio::time::sleep(Duration::from_secs(120)) => Ok(input),
            }
        }
        fn placement(&self, _: &HoldArgs) -> StagePlacement {
            StagePlacement::remote(DataClassification::Public)
        }
    }

    /// Declares nothing: it must stay where its plan runs.
    struct StaysHome;

    #[async_trait]
    impl Stage for StaysHome {
        const NAME: &'static str = "mesh_exec_test.stays_home";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [crate::framework::Resource] = &[];
        type Input = SmokeText;
        type Output = SmokeText;
        type Args = serde_json::Value;
        async fn run(
            &self,
            _: &StageContext,
            input: SmokeText,
            _: &serde_json::Value,
        ) -> Result<SmokeText, StageError> {
            Ok(input)
        }
    }

    struct TestCookbook;

    impl Cookbook for TestCookbook {
        fn name(&self) -> &'static str {
            "mesh_exec_test"
        }
        fn recipes(&self) -> &'static [&'static RecipeDef] {
            &[]
        }
        fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
            static S: &[(&str, ErasedStageCtor)] = &[
                (Hold::NAME, || Arc::new(Hold)),
                (StaysHome::NAME, || Arc::new(StaysHome)),
            ];
            S
        }
    }

    struct NoTasks;

    #[async_trait]
    impl MeshTaskRunner for NoTasks {
        async fn run(&self, _: TaskManifest) -> Result<TaskResult, TrainError> {
            Err(TrainError::other("not used"))
        }
    }

    fn identity(version: &str) -> CodeIdentity {
        CodeIdentity::with_engine(BuildIdentity::engine())
            .with_cookbook(BuildIdentity::new("mesh-exec-test-cookbook", version))
    }

    fn objects(dir: &std::path::Path) -> Arc<MeshObjects> {
        Arc::new(MeshObjects::new(
            ObjectStore::filesystem(dir.join("store")),
            dir.join("chunks"),
        ))
    }

    struct Worker {
        node: Arc<MeshNode>,
        key: Arc<KeyPair>,
        addr: SocketAddr,
        _dir: tempfile::TempDir,
    }

    async fn worker(code: &CodeIdentity, accept: &KeyPair) -> Worker {
        worker_with(code, accept, None).await
    }

    /// A worker whose registry holds `accept` at `trust` (a cluster member
    /// at `Registered` sees its full advert).
    async fn worker_with(
        code: &CodeIdentity,
        accept: &KeyPair,
        trust: Option<TrustLevel>,
    ) -> Worker {
        let dir = tempfile::tempdir().unwrap();
        let key = Arc::new(KeyPair::generate());
        let mut peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
        if let Some(trust) = trust {
            peers.upsert(PeerInfo::new(
                accept.verifying,
                accept.x25519_public,
                trust,
                PeerCapabilities::default(),
            ));
        }
        let mut registry = Catalog::new();
        crate::p2p::smoke::register(&mut registry);
        registry.register(Box::new(TestCookbook));
        let objects = objects(dir.path());
        let node = MeshNode::bind(
            "127.0.0.1:0".parse().unwrap(),
            key.clone(),
            peers,
            NodeCapabilities {
                worker: true,
                scheduler: false,
            },
            Some(Arc::new(NoTasks)),
            false,
        )
        .await
        .unwrap();
        node.set_objects(objects.clone());
        node.set_stage_worker(Arc::new(
            MeshStageWorker::new(
                Arc::new(registry),
                objects,
                key.clone(),
                dir.path().join("work"),
            )
            .accept_from(accept.verifying)
            .with_code_identity(code.clone()),
        ));
        let addr = node.local_addr().unwrap();
        Worker {
            node,
            key,
            addr,
            _dir: dir,
        }
    }

    struct Submitter {
        node: Arc<MeshNode>,
        key: Arc<KeyPair>,
        objects: Arc<MeshObjects>,
        dir: tempfile::TempDir,
    }

    async fn submitter(key: Arc<KeyPair>, workers: &[&Worker]) -> Submitter {
        let dir = tempfile::tempdir().unwrap();
        let objects = objects(dir.path());
        let node = MeshNode::bind(
            "127.0.0.1:0".parse().unwrap(),
            key.clone(),
            PeerRegistry::load(&dir.path().join("peers.json")).unwrap(),
            NodeCapabilities {
                worker: false,
                scheduler: true,
            },
            None,
            false,
        )
        .await
        .unwrap();
        node.set_objects(objects.clone());
        for w in workers {
            tokio::time::timeout(
                crate::TEST_HANG_GUARD,
                node.connect_to(w.addr, w.key.verifying.to_bytes()),
            )
            .await
            .unwrap()
            .unwrap();
        }
        Submitter {
            node,
            key,
            objects,
            dir,
        }
    }

    impl Submitter {
        fn adapter(&self, code: &CodeIdentity, wait: Duration) -> MeshExecutionAdapter {
            MeshExecutionAdapter::new(
                self.node.clone(),
                self.objects.clone(),
                self.key.clone(),
                Arc::new(DefaultDispatchPolicy::new(DispatchMatrix::default())),
            )
            .with_code_identity(code.clone())
            .with_peer_wait(wait)
        }

        /// A request for `stage` on a text input.
        fn request(
            &self,
            stage: &dyn StageDyn,
            text: &str,
            args: serde_json::Value,
            class: DataClassification,
        ) -> ExecutionRequest {
            let src = self
                .dir
                .path()
                .join(format!("src-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&src).unwrap();
            let path = src.join("in.txt");
            std::fs::write(&path, text).unwrap();
            let input = SmokeText {
                content_hash: ContentHash::hash_file(&path).unwrap(),
                path,
            };
            let stored = capture(
                stage,
                ErasedArtifact::from_typed(&input).unwrap(),
                &src,
                ArtifactRole::Input,
                None,
            )
            .unwrap();
            ExecutionRequest {
                protocol_version: EXECUTION_PROTOCOL_VERSION,
                execution_id: format!("exec-test-{}", uuid::Uuid::new_v4()),
                tenant: crate::tenant::Tenant::default(),
                stage_name: stage.name().to_string(),
                stage_schema: stage.schema(),
                invocation_key: InvocationKey::from_digest(ContentHash::of_bytes(text.as_bytes())),
                args_hash: ContentHash::of_bytes(&serde_json::to_vec(&args).unwrap()),
                args,
                input: Some(stored),
                expected_content_id: None,
                resources: ExecutionResources {
                    cpu_cores: 1,
                    memory_gib: 0,
                    gpu: false,
                    gpu_vram_gib: None,
                },
                data_class: class,
                deadline: ExecutionDeadline::from_now(None, Duration::from_secs(120)),
                queue_class: None,
            }
        }
    }

    async fn wait_for(path: &std::path::Path, within: Duration) -> bool {
        let deadline = Instant::now() + within;
        while Instant::now() < deadline {
            if path.exists() {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        path.exists()
    }

    /// The whole path: an eligible stage goes to the worker with the same code,
    /// runs there, and its output comes back and restores, verified. The
    /// submitter's registry then counts the worker's completed task (it used
    /// to keep every peer at reputation 0.50 with nothing completed).
    #[tokio::test]
    async fn an_eligible_stage_runs_on_a_worker_and_its_output_comes_back_verified() {
        let code = identity("1");
        let sub_key = Arc::new(KeyPair::generate());
        let w = worker(&code, &sub_key).await;
        let s = submitter(sub_key, &[&w]).await;
        let adapter = s.adapter(&code, Duration::from_secs(10));
        let stage: Arc<dyn StageDyn> = Arc::new(SmokeEcho);
        let request = s.request(
            stage.as_ref(),
            "hello mesh dispatch",
            serde_json::json!({}),
            DataClassification::Public,
        );
        let out = tempfile::tempdir().unwrap();
        let result = tokio::time::timeout(
            crate::TEST_HANG_GUARD,
            drive_execution(
                &adapter,
                request,
                &CancellationToken::new(),
                stage,
                &out.path().join("attempt"),
                Duration::from_millis(20),
            ),
        )
        .await
        .unwrap();
        let ExecutionResult::Succeeded { artifact, .. } = result else {
            panic!("the stage must succeed on the worker");
        };
        let text: SmokeText = artifact.into_typed().unwrap();
        assert_eq!(
            std::fs::read_to_string(&text.path).unwrap(),
            "HELLO MESH DISPATCH"
        );
        assert!(
            text.path.starts_with(out.path()),
            "restored under the attempt"
        );
        assert_eq!(text.content_hash, text.content_hash(), "{text:?}");
        let worker_id = PeerId::from_pubkey(&w.key.verifying);
        let deadline = Instant::now() + Duration::from_secs(5);
        let reputation = loop {
            let rep = s.node.peer_trust_and_reputation(&worker_id).await;
            if rep.is_some() || Instant::now() > deadline {
                break rep;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let (trust, reputation) = reputation.expect("the worker is in the registry now");
        assert_eq!(trust, TrustLevel::Anonymous);
        assert!(
            reputation > 0.5,
            "a completed dispatch raises it: {reputation}"
        );
    }

    /// Stages placed at the same moment go to different workers: the choice
    /// and the reservation are one step, so the second sees the first.
    #[tokio::test]
    async fn concurrent_stages_spread_over_the_workers() {
        let code = identity("1");
        let sub_key = Arc::new(KeyPair::generate());
        let w1 = worker(&code, &sub_key).await;
        let w2 = worker(&code, &sub_key).await;
        let s = submitter(sub_key, &[&w1, &w2]).await;
        let adapter = s.adapter(&code, Duration::from_secs(10));
        let stage: Arc<dyn StageDyn> = Arc::new(SmokeEcho);
        let out = tempfile::tempdir().unwrap();
        let runs = ["one", "two"].map(|text| {
            let request = s.request(
                stage.as_ref(),
                text,
                serde_json::json!({}),
                DataClassification::Public,
            );
            let (adapter, stage) = (adapter.clone(), stage.clone());
            let dir = out.path().join(text);
            tokio::spawn(async move {
                drive_execution(
                    &adapter,
                    request,
                    &CancellationToken::new(),
                    stage,
                    &dir,
                    Duration::from_millis(20),
                )
                .await
            })
        });
        for run in runs {
            let result = tokio::time::timeout(crate::TEST_HANG_GUARD, run)
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(result, ExecutionResult::Succeeded { .. }));
        }
        for w in [&w1, &w2] {
            let id = PeerId::from_pubkey(&w.key.verifying);
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some((_, rep)) = s.node.peer_trust_and_reputation(&id).await
                    && rep > 0.5
                {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "worker {} ran nothing",
                    id.short()
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }

    /// A fixed advert (PT-PLACE tests).
    struct FixedAdvert(crate::p2p::cluster::NodeAdvert);

    impl crate::p2p::node::AdvertSource for FixedAdvert {
        fn advert(&self) -> crate::p2p::cluster::NodeAdvert {
            self.0.clone()
        }
    }

    /// Make `w` advertise itself as `name` with `speed` and `caps`.
    fn advertise(
        w: &Worker,
        name: &str,
        speed: f64,
        caps: crate::broker::cluster_place::ProfileCaps,
    ) {
        let advert = crate::p2p::cluster::NodeAdvert {
            node: name.into(),
            peer_id: PeerId::from_pubkey(&w.key.verifying).to_string(),
            host: name.into(),
            worker: true,
            capacity: crate::p2p::cluster::NodeCapacity::new(8, 16 << 30, 0, 4),
            profile: Some(if caps.is_empty() { "away" } else { "present" }.into()),
            caps,
            speed: Some(speed),
            ..Default::default()
        };
        w.node.set_advert_source(Arc::new(FixedAdvert(advert)));
    }

    /// Run `request` to the end, which must succeed.
    async fn run_ok(
        adapter: &MeshExecutionAdapter,
        stage: &Arc<dyn StageDyn>,
        request: ExecutionRequest,
        dir: &std::path::Path,
    ) {
        let result = tokio::time::timeout(
            crate::TEST_HANG_GUARD,
            drive_execution(
                adapter,
                request,
                &CancellationToken::new(),
                stage.clone(),
                dir,
                Duration::from_millis(20),
            ),
        )
        .await
        .unwrap();
        assert!(matches!(result, ExecutionResult::Succeeded { .. }));
    }

    /// Whether the submitter recorded a completed stage on `w`.
    async fn ran_on(s: &Submitter, w: &Worker) -> bool {
        let id = PeerId::from_pubkey(&w.key.verifying);
        s.node
            .peer_trust_and_reputation(&id)
            .await
            .is_some_and(|(_, rep)| rep > 0.5)
    }

    /// PT-PLACE: each stage goes to the worker with the earliest estimated
    /// finish (the fastest by its advertised speed), never to one whose
    /// profile in force caps BLUT below the stage's needs (P4), however fast.
    #[tokio::test]
    async fn stages_go_to_the_fastest_worker_and_never_past_a_profile() {
        let code = identity("1");
        let sub_key = Arc::new(KeyPair::generate());
        let slow = worker_with(&code, &sub_key, Some(TrustLevel::Registered)).await;
        let fast = worker_with(&code, &sub_key, Some(TrustLevel::Registered)).await;
        let capped = worker_with(&code, &sub_key, Some(TrustLevel::Registered)).await;
        advertise(&slow, "slow", 1.0, Default::default());
        advertise(&fast, "fast", 3.0, Default::default());
        let caps = crate::broker::cluster_place::ProfileCaps {
            classes: vec![QueueClass::Batch],
            cpu_cores: Some(0.5),
            ..Default::default()
        };
        advertise(&capped, "capped", 9.0, caps);
        let s = submitter(sub_key, &[&slow, &fast, &capped]).await;
        let adapter = s.adapter(&code, Duration::from_secs(10));
        let stage: Arc<dyn StageDyn> = Arc::new(SmokeEcho);
        let out = tempfile::tempdir().unwrap();
        // One at a time: without placement, the spread rule would move the
        // second and third to the workers used least.
        for text in ["one", "two", "three"] {
            let request = s.request(
                stage.as_ref(),
                text,
                serde_json::json!({}),
                DataClassification::Public,
            );
            run_ok(&adapter, &stage, request, &out.path().join(text)).await;
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ran_on(&s, &fast).await && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ran_on(&s, &fast).await, "the fast worker ran them");
        assert!(!ran_on(&s, &slow).await, "the slow worker ran nothing");
        assert!(
            !ran_on(&s, &capped).await,
            "the capped worker ran nothing (P4)"
        );
    }

    /// PT-PLACE: between equal workers, the one that already holds the input
    /// takes the stage again (locality), where the spread rule alone would
    /// pick the worker used least.
    #[tokio::test]
    async fn the_worker_holding_the_input_wins_a_tie() {
        let code = identity("1");
        let sub_key = Arc::new(KeyPair::generate());
        let w1 = worker_with(&code, &sub_key, Some(TrustLevel::Registered)).await;
        let w2 = worker_with(&code, &sub_key, Some(TrustLevel::Registered)).await;
        advertise(&w1, "w1", 1.0, Default::default());
        advertise(&w2, "w2", 1.0, Default::default());
        let s = submitter(sub_key, &[&w1, &w2]).await;
        let adapter = s.adapter(&code, Duration::from_secs(10));
        let stage: Arc<dyn StageDyn> = Arc::new(SmokeEcho);
        let out = tempfile::tempdir().unwrap();
        let first = s.request(
            stage.as_ref(),
            "same input",
            serde_json::json!({}),
            DataClassification::Public,
        );
        let mut again = first.clone();
        again.execution_id = format!("exec-test-{}", uuid::Uuid::new_v4());
        run_ok(&adapter, &stage, first, &out.path().join("first")).await;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !(ran_on(&s, &w1).await || ran_on(&s, &w2).await) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let (holder, other) = if ran_on(&s, &w1).await {
            (&w1, &w2)
        } else {
            (&w2, &w1)
        };
        let holder_id = PeerId::from_pubkey(&holder.key.verifying);
        let before = s
            .node
            .peer_trust_and_reputation(&holder_id)
            .await
            .unwrap()
            .1;
        run_ok(&adapter, &stage, again, &out.path().join("again")).await;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let now = s
                .node
                .peer_trust_and_reputation(&holder_id)
                .await
                .unwrap()
                .1;
            if now > before {
                break;
            }
            assert!(Instant::now() < deadline, "the holder ran it again");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!ran_on(&s, other).await, "the other worker ran nothing");
    }

    async fn raw_run(s: &Submitter, w: &Worker, dispatch: &StageDispatch) -> StageReply {
        let conn = s
            .node
            .connection_to(&PeerId::from_pubkey(&w.key.verifying))
            .await
            .unwrap();
        let (mut send, mut recv) = open_stage_stream(&conn).await.unwrap();
        write_msg(&mut send, &StageRequest::Run(Box::new(dispatch.clone())))
            .await
            .unwrap();
        tokio::time::timeout(crate::TEST_HANG_GUARD, read_msg::<StageReply>(&mut recv))
            .await
            .unwrap()
            .unwrap()
            .unwrap()
    }

    fn manifest(s: &Submitter, stage: &str, args: serde_json::Value) -> TaskManifest {
        TaskManifest {
            protocol_version: TASK_PROTOCOL_VERSION,
            task_id: format!("raw-{}", uuid::Uuid::new_v4()),
            coordinator_id: PeerId::from_pubkey(&s.key.verifying),
            stage_name: stage.into(),
            stage_schema: 1,
            input_content_id: ArtifactContentId::from_digest(ContentHash::of_bytes(b"in")),
            invocation_key: InvocationKey::from_digest(ContentHash::of_bytes(b"raw")),
            args_hash: ContentHash::of_bytes(&serde_json::to_vec(&args).unwrap()),
            expected_content_id: None,
            args,
            resources: ResourceRequest::default(),
            data_class: DataClass::Public,
            timeout_secs: 60,
            deadline: ExecutionDeadline::from_now(None, Duration::from_secs(60)),
            encrypted_input: None,
            signature: Signature::from_bytes(&[0u8; 64]),
            queue_class: None,
        }
    }

    /// A task manifest from a fresh submitter that asks for `class`.
    fn classed(class: Option<QueueClass>) -> TaskManifest {
        let mut m = TaskManifest {
            protocol_version: TASK_PROTOCOL_VERSION,
            task_id: "classed".into(),
            coordinator_id: PeerId::from_pubkey(&KeyPair::generate().verifying),
            stage_name: "x".into(),
            stage_schema: 1,
            input_content_id: ArtifactContentId::from_digest(ContentHash::of_bytes(b"in")),
            invocation_key: InvocationKey::from_digest(ContentHash::of_bytes(b"classed")),
            args_hash: ContentHash::of_bytes(b"{}"),
            expected_content_id: None,
            args: serde_json::json!({}),
            resources: ResourceRequest::default(),
            data_class: DataClass::Public,
            timeout_secs: 60,
            deadline: ExecutionDeadline::from_now(None, Duration::from_secs(60)),
            encrypted_input: None,
            signature: Signature::from_bytes(&[0u8; 64]),
            queue_class: None,
        };
        m.queue_class = class;
        m
    }

    fn admission_as(class: QueueClass) -> WorkerAdmission {
        let mut a = WorkerAdmission::new();
        a.set_class(class);
        a
    }

    /// A peer that takes a stage is named by its advert's host and node
    /// identity; without an advert, or with a withheld one, by its short
    /// peer id and no node (PT-EST attributes the run to it, never to the
    /// submitter).
    #[test]
    fn a_placement_names_the_peers_host_and_node() {
        let id = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let advert = crate::p2p::cluster::NodeAdvert {
            node: "node-desk".into(),
            host: "desk".into(),
            peer_id: id.to_string(),
            ..Default::default()
        };
        let p = placement_of(&id, Some(&advert), Some("node-me"));
        assert_eq!(p.target, "p2p");
        assert_eq!(p.host.as_deref(), Some("desk"));
        assert_eq!(p.node.as_deref(), Some("node-desk"));
        let bare = placement_of(&id, None, Some("node-me"));
        assert_eq!(bare.host, Some(id.short()));
        assert_eq!(bare.node, None);
        let withheld = crate::p2p::cluster::NodeAdvert {
            withheld: true,
            ..advert
        };
        assert_eq!(placement_of(&id, Some(&withheld), Some("node-me")), bare);
    }

    /// An advert relayed or forged for another peer id names no node: only
    /// the authenticated peer's own advert counts.
    #[test]
    fn a_spoofed_peer_id_names_no_node() {
        let id = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let other = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let spoofed = crate::p2p::cluster::NodeAdvert {
            node: "node-desk".into(),
            host: "desk".into(),
            peer_id: other.to_string(),
            ..Default::default()
        };
        let p = placement_of(&id, Some(&spoofed), Some("node-me"));
        assert_eq!(p.node, None, "{p:?}");
        assert_eq!(
            p.host,
            Some(id.short()),
            "the advert's host is not trusted either"
        );
    }

    /// A peer naming this machine's own identity names no node: its runs
    /// never count as this machine's.
    #[test]
    fn a_peer_cannot_claim_this_machines_node() {
        let id = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let me = crate::p2p::cluster::NodeAdvert {
            node: "node-me".into(),
            host: "desk".into(),
            peer_id: id.to_string(),
            ..Default::default()
        };
        let p = placement_of(&id, Some(&me), Some("node-me"));
        assert_eq!(p.node, None, "{p:?}");
        assert_eq!(p.host, Some(id.short()));
    }

    /// A node identity bound to one peer is refused from a second: the
    /// placement names no node and only the peer's short id.
    #[test]
    fn a_node_claimed_by_a_second_peer_is_refused() {
        let first = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let second = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let book = std::sync::Mutex::new(std::collections::HashMap::<String, String>::new());
        let bind = |node: &str, peer: &str| {
            let mut book = book.lock().unwrap();
            book.entry(node.to_string())
                .or_insert_with(|| peer.to_string())
                == peer
        };
        let claim = |id: &PeerId| {
            let advert = crate::p2p::cluster::NodeAdvert {
                node: "node-desk".into(),
                host: "desk".into(),
                peer_id: id.to_string(),
                ..Default::default()
            };
            bound(placement_of(id, Some(&advert), Some("node-me")), id, bind)
        };
        assert_eq!(claim(&first).node.as_deref(), Some("node-desk"));
        let p = claim(&second);
        assert_eq!(p.node, None, "{p:?}");
        assert_eq!(p.host, Some(second.short()));
        assert_eq!(claim(&first).node.as_deref(), Some("node-desk"));
        // Without a node book (no binding possible) no node is named.
        let p = bound(claim(&first), &first, |_, _| false);
        assert_eq!(p.node, None);
    }

    /// A binder that saw the peer trusted (its registry snapshot from
    /// startup) cannot bind after the peer is lowered on disk: the registry
    /// is read again under the history lock.
    #[test]
    fn a_stale_trust_snapshot_cannot_bind_after_the_peer_is_lowered() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("peers.json");
        let key = KeyPair::generate();
        let peer = PeerId::from_pubkey(&key.verifying).to_string();
        let mut registry = PeerRegistry::load(&path).unwrap();
        registry.upsert(PeerInfo::new(
            key.verifying,
            key.x25519_public,
            TrustLevel::Registered,
            PeerCapabilities::default(),
        ));
        registry.save().unwrap();
        let book = HistoryNodeBook {
            local_id: None,
            history: Some(dir.path().to_path_buf()),
            registry: Some(path.clone()),
        };
        assert!(book.bind("node-desk", &peer, true));
        // The owner lowers the peer and drops its bindings.
        let mut registry = PeerRegistry::load(&path).unwrap();
        registry.set_trust(&PeerId::from_pubkey(&key.verifying), TrustLevel::Anonymous);
        registry.save().unwrap();
        crate::broker::history::unbind_peer_in(dir.path(), &peer).unwrap();
        assert!(
            !book.bind("node-desk", &peer, true),
            "the snapshot said trusted, the registry on disk does not"
        );
    }

    /// A remote submitter's `interactive` never runs as interactive, on any
    /// worker, including one its owner configured as `interactive`.
    #[test]
    fn a_remote_interactive_class_never_runs_interactive() {
        for worker in [QueueClass::Interactive, QueueClass::Ci, QueueClass::Batch] {
            let got = admission_as(worker).class_for(&classed(Some(QueueClass::Interactive)));
            assert_ne!(got, QueueClass::Interactive, "worker {worker}");
            assert!(got.rank() >= worker.rank(), "worker {worker}: {got}");
        }
    }

    /// A remote class more privileged than the worker's own is capped to
    /// the worker's (P4: a cluster cannot raise a node's participation).
    #[test]
    fn a_remote_class_above_the_workers_is_capped() {
        let batch = admission_as(QueueClass::Batch);
        assert_eq!(
            batch.class_for(&classed(Some(QueueClass::Ci))),
            QueueClass::Batch
        );
        assert_eq!(
            batch.class_for(&classed(Some(QueueClass::Interactive))),
            QueueClass::Batch
        );
        let ci = admission_as(QueueClass::Ci);
        assert_eq!(
            ci.class_for(&classed(Some(QueueClass::Interactive))),
            QueueClass::Ci
        );
    }

    /// A remote class equal to or below the worker's is honoured.
    #[test]
    fn a_remote_class_at_or_below_the_workers_is_honoured() {
        let ci = admission_as(QueueClass::Ci);
        assert_eq!(ci.class_for(&classed(Some(QueueClass::Ci))), QueueClass::Ci);
        assert_eq!(
            ci.class_for(&classed(Some(QueueClass::Batch))),
            QueueClass::Batch
        );
        let batch = admission_as(QueueClass::Batch);
        assert_eq!(
            batch.class_for(&classed(Some(QueueClass::Batch))),
            QueueClass::Batch
        );
    }

    /// A manifest with no class runs as the worker's class.
    #[test]
    fn a_manifest_without_a_class_uses_the_workers() {
        for worker in [QueueClass::Ci, QueueClass::Batch] {
            assert_eq!(admission_as(worker).class_for(&classed(None)), worker);
        }
        assert_eq!(
            WorkerAdmission::new().class_for(&classed(None)),
            QueueClass::Batch
        );
    }

    fn refusal(reply: StageReply) -> StageRefusal {
        match reply {
            StageReply::Refused(refusal) => refusal,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// The worker refuses a stage from a submitter running other code, even
    /// when the submitter skips its own check: computing it with different
    /// code under the same cache key would be computing something else.
    #[tokio::test]
    async fn a_worker_refuses_a_submitter_whose_code_identity_differs() {
        let sub_key = Arc::new(KeyPair::generate());
        let w = worker(&identity("1"), &sub_key).await;
        let s = submitter(sub_key.clone(), &[&w]).await;
        let other = identity("2");
        let dispatch = sign_dispatch(
            &sub_key,
            &other,
            manifest(&s, SMOKE_STAGE, serde_json::json!({})),
        );
        let refused = refusal(raw_run(&s, &w, &dispatch).await);
        assert_eq!(
            refused.code,
            RefusalCode::CodeIdentityMismatch,
            "{refused:?}"
        );
        assert!(
            refused.message.contains("mesh-exec-test-cookbook 2"),
            "{}",
            refused.message
        );
        // The same request under the worker's own identity gets past that
        // check (and fails later, on the input it does not have).
        let same = sign_dispatch(
            &sub_key,
            &identity("1"),
            manifest(&s, SMOKE_STAGE, serde_json::json!({})),
        );
        assert!(!matches!(
            raw_run(&s, &w, &same).await,
            StageReply::Refused(StageRefusal {
                code: RefusalCode::CodeIdentityMismatch,
                ..
            })
        ));
    }

    /// Unknown stages, stages that declare they stay home, submitters the
    /// worker was not told to accept, and forged dispatches are refused
    /// before anything is fetched or run.
    #[tokio::test]
    async fn a_worker_refuses_unknown_local_only_unaccepted_and_forged_work() {
        let code = identity("1");
        let sub_key = Arc::new(KeyPair::generate());
        let w = worker(&code, &sub_key).await;
        let s = submitter(sub_key.clone(), &[&w]).await;
        let unknown = sign_dispatch(
            &sub_key,
            &code,
            manifest(&s, "no_such_stage", serde_json::json!({})),
        );
        assert_eq!(
            refusal(raw_run(&s, &w, &unknown).await).code,
            RefusalCode::UnknownStage
        );
        let home = sign_dispatch(
            &sub_key,
            &code,
            manifest(&s, StaysHome::NAME, serde_json::json!({})),
        );
        assert_eq!(
            refusal(raw_run(&s, &w, &home).await).code,
            RefusalCode::StaysLocal
        );
        let mut forged = sign_dispatch(
            &sub_key,
            &code,
            manifest(&s, SMOKE_STAGE, serde_json::json!({})),
        );
        forged.manifest.args = serde_json::json!({ "swapped": true });
        assert_eq!(
            refusal(raw_run(&s, &w, &forged).await).code,
            RefusalCode::BadRequest
        );

        let stranger_key = Arc::new(KeyPair::generate());
        let stranger = submitter(stranger_key.clone(), &[&w]).await;
        let theirs = sign_dispatch(
            &stranger_key,
            &code,
            manifest(&stranger, SMOKE_STAGE, serde_json::json!({})),
        );
        assert_eq!(
            refusal(raw_run(&stranger, &w, &theirs).await).code,
            RefusalCode::NotAccepted
        );
    }

    /// With no peer able to take an eligible stage, the attempt fails as
    /// unavailable within the configured wait, not retryable, naming why
    /// each peer was passed over.
    #[tokio::test]
    async fn no_capable_peer_fails_the_attempt_and_says_why() {
        let sub_key = Arc::new(KeyPair::generate());
        let w = worker(&identity("1"), &sub_key).await;
        let s = submitter(sub_key, &[&w]).await;
        let stage: Arc<dyn StageDyn> = Arc::new(SmokeEcho);
        let cases = [
            (identity("2"), DataClassification::Public, "runs"),
            (identity("1"), DataClassification::Internal, "registered"),
        ];
        for (code, class, why) in cases {
            let adapter = s.adapter(&code, Duration::from_secs(1));
            let request = s.request(stage.as_ref(), "x", serde_json::json!({}), class);
            let started = Instant::now();
            let out = tempfile::tempdir().unwrap();
            let result = drive_execution(
                &adapter,
                request,
                &CancellationToken::new(),
                stage.clone(),
                &out.path().join("a"),
                Duration::from_millis(20),
            )
            .await;
            let ExecutionResult::Failed(failure) = result else {
                panic!("{why}: must fail");
            };
            assert_eq!(failure.kind, ExecutionFailureKind::Unavailable, "{failure}");
            assert!(!failure.retryable, "{failure}");
            assert!(failure.message.contains(why), "{why}: {failure}");
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "bounded by the wait"
            );
        }
    }

    async fn start_hold(
        s: &Submitter,
        code: &CodeIdentity,
        markers: &std::path::Path,
        cancel: CancellationToken,
    ) -> tokio::task::JoinHandle<ExecutionResult> {
        let adapter = s.adapter(code, Duration::from_secs(10));
        let stage: Arc<dyn StageDyn> = Arc::new(Hold);
        let request = s.request(
            stage.as_ref(),
            "hold",
            serde_json::json!({ "markers": markers }),
            DataClassification::Public,
        );
        let out = s.dir.path().join(format!("out-{}", uuid::Uuid::new_v4()));
        tokio::spawn(async move {
            drive_execution(
                &adapter,
                request,
                &cancel,
                stage,
                &out,
                Duration::from_millis(20),
            )
            .await
        })
    }

    /// Cancelling the run reaches the stage running on the worker.
    #[tokio::test]
    async fn cancelling_the_run_stops_the_remote_stage() {
        let code = identity("1");
        let sub_key = Arc::new(KeyPair::generate());
        let w = worker(&code, &sub_key).await;
        let s = submitter(sub_key, &[&w]).await;
        let markers = tempfile::tempdir().unwrap();
        let cancel = CancellationToken::new();
        let run = start_hold(&s, &code, markers.path(), cancel.clone()).await;
        assert!(wait_for(&markers.path().join("started"), Duration::from_secs(30)).await);
        cancel.cancel();
        let result = tokio::time::timeout(crate::TEST_HANG_GUARD, run)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(result, ExecutionResult::Cancelled));
        assert!(
            wait_for(&markers.path().join("cancelled"), Duration::from_secs(10)).await,
            "the worker's stage saw the cancel"
        );
    }

    /// A worker lost mid-stage fails the stage as a lost peer, retryable by
    /// the stage's own policy. Nothing falls back to this machine.
    #[tokio::test]
    async fn losing_the_worker_fails_the_stage() {
        let code = identity("1");
        let sub_key = Arc::new(KeyPair::generate());
        let w = worker(&code, &sub_key).await;
        let s = submitter(sub_key, &[&w]).await;
        let markers = tempfile::tempdir().unwrap();
        let run = start_hold(&s, &code, markers.path(), CancellationToken::new()).await;
        assert!(wait_for(&markers.path().join("started"), Duration::from_secs(30)).await);
        w.node.shutdown(Duration::from_secs(2)).await;
        let result = tokio::time::timeout(crate::TEST_HANG_GUARD, run)
            .await
            .unwrap()
            .unwrap();
        let ExecutionResult::Failed(failure) = result else {
            panic!("a lost worker must fail the stage");
        };
        assert_eq!(
            failure.kind,
            ExecutionFailureKind::Disconnected,
            "{failure}"
        );
        assert!(failure.message.contains("lost peer"), "{failure}");
    }

    /// A worker whose submitter goes away stops the stage it was running.
    #[tokio::test]
    async fn a_worker_that_loses_its_submitter_stops_the_stage() {
        let code = identity("1");
        let sub_key = Arc::new(KeyPair::generate());
        let w = worker(&code, &sub_key).await;
        let s = submitter(sub_key, &[&w]).await;
        let markers = tempfile::tempdir().unwrap();
        let run = start_hold(&s, &code, markers.path(), CancellationToken::new()).await;
        assert!(wait_for(&markers.path().join("started"), Duration::from_secs(30)).await);
        s.node.shutdown(Duration::from_secs(2)).await;
        assert!(
            wait_for(&markers.path().join("cancelled"), Duration::from_secs(10)).await,
            "the worker's stage stopped when its submitter closed"
        );
        run.abort();
    }
}
