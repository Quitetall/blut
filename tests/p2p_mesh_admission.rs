// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Mesh workers obey their own host's admission (#144, P144-mesh).
//!
//! In one process, on 127.0.0.1: a submitting `MeshNode` with the
//! `MeshExecutionAdapter` (what `recipe run --launcher p2p` installs), and
//! worker nodes whose `MeshStageWorker` (or `SharedCacheRunner`) asks a host
//! admission layer before it runs anything. The layer is a scripted fake, or,
//! in the last test, the rules and ledger a scratch `broker.toml` configures.
//!
//! What must hold:
//! - a held stage comes back as a refusal carrying the hold reasons, each
//!   naming the worker's host; it runs nowhere and nothing stays filed;
//! - the submitter places a held stage on another peer, or asks the held one
//!   again after its poll interval;
//! - an admitted stage runs while it holds its lease, on the GPU devices the
//!   lease granted, and the lease ends with the stage.

#![cfg(feature = "p2p")]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut::framework::StageError;
use blut::framework::artifact::{ContentHash, InvocationKey};
use blut::framework::artifact_store::{ArtifactRole, capture};
use blut::framework::code_identity::{BuildIdentity, CodeIdentity};
use blut::framework::cookbook::{Catalog, Cookbook};
use blut::framework::execution::{
    DataClassification, EXECUTION_PROTOCOL_VERSION, ExecutionDeadline, ExecutionFailureKind,
    ExecutionRequest, ExecutionResources, ExecutionResult, drive_execution,
};
use blut::framework::object_store::ObjectStore;
use blut::framework::resource::Resource;
use blut::framework::stage::{
    ErasedArtifact, ErasedStageCtor, Stage, StageContext, StageDyn, StagePlacement,
};
use blut::p2p::crypto::KeyPair;
use blut::p2p::dispatch::{DefaultDispatchPolicy, DispatchPolicy};
use blut::p2p::mesh_exec::{MeshExecutionAdapter, MeshStageWorker};
use blut::p2p::mesh_runner::{SharedCacheRunner, dispatch_stage};
use blut::p2p::node::{MeshNode, MeshTaskRunner, NodeCapabilities};
use blut::p2p::objects::MeshObjects;
use blut::p2p::peer::PeerId;
use blut::p2p::registry::PeerRegistry;
use blut::p2p::smoke::SmokeText;
use blut::p2p::trust::DispatchMatrix;
use blut::recipes::recipe::RecipeDef;
use blut_types::admission::{HoldKind, HoldReason, NodeResources, QueueClass};
use blut_types::envelope::ResourceEnvelope;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

mod support;

/// Bound on anything a test waits for.
const HANG_GUARD: Duration = Duration::from_secs(120);

/// A dispatch whose input may always leave: these tests judge their inputs
/// by nothing (the worker judges the work by its own stores).
#[derive(Debug)]
struct MayLeave;
impl blut::custody::gate::LeaveCheck for MayLeave {
    fn may_leave(&self) -> bool {
        true
    }
}

// ── one environment per test binary ────────────────────────────────────────

/// Every test holds this for its whole run: the environment is the process's,
/// and the last test changes it.
static ENV: Mutex<()> = Mutex::new(());

/// The scratch root every path a run could touch points into.
fn scratch() -> &'static Path {
    static ROOT: OnceLock<tempfile::TempDir> = OnceLock::new();
    ROOT.get_or_init(|| tempfile::tempdir().unwrap()).path()
}

/// The folder the probe stage's paths lie in. A worker judges a stage's
/// args by its own stores (docs/EXPORT_BOUNDARY.md §4.3), and a path
/// outside an open root keeps the stage off it, so [`env`] declares this
/// folder an open root of the scratch stores (§3.4). The scratch root
/// itself holds the jobs and data directories and cannot be one.
fn io() -> &'static Path {
    static IO: OnceLock<PathBuf> = OnceLock::new();
    IO.get_or_init(|| {
        let io = scratch().join("io");
        std::fs::create_dir_all(&io).unwrap();
        io
    })
}

/// Take the environment lock, pointing blut's state, config, data and jobs
/// at scratch directories and `broker.toml` at a file that does not exist,
/// with [`io`] an open root of those stores.
fn env() -> MutexGuard<'static, ()> {
    let guard = ENV.lock().unwrap_or_else(|p| p.into_inner());
    let root = scratch();
    let vars: [(&str, PathBuf); 11] = [
        ("HOME", root.join("home")),
        ("XDG_CONFIG_HOME", root.join("xdg-config")),
        ("XDG_DATA_HOME", root.join("xdg-data")),
        ("XDG_CACHE_HOME", root.join("xdg-cache")),
        ("XDG_STATE_HOME", root.join("xdg-state")),
        ("XDG_RUNTIME_DIR", root.join("xdg-runtime")),
        ("LAMU_TRAIN_JOBS_DIR", root.join("jobs")),
        ("LAMU_TRAIN_DATA_DIR", root.join("data")),
        ("BLUT_PARTITIONS_DIR", root.join("partitions")),
        ("BLUT_ADMISSION_DIR", root.join("admission")),
        ("BLUT_BROKER_CONFIG", root.join("no-broker.toml")),
    ];
    for (name, path) in vars {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        // SAFETY: every test in this binary holds ENV while it runs, so no
        // other thread of this binary reads the environment meanwhile.
        unsafe { std::env::set_var(name, path) };
    }
    // SAFETY: as above.
    unsafe { std::env::remove_var("BLUT_ADMISSION_READINGS") };
    static OPEN: std::sync::Once = std::sync::Once::new();
    OPEN.call_once(|| support::custody::declare_open_roots(scratch(), &[io()]));
    guard
}

/// Run `test` on a fresh runtime, holding the environment lock.
fn run<F: std::future::Future<Output = ()>>(test: F) {
    let _env = env();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap()
        .block_on(async { tokio::time::timeout(HANG_GUARD, test).await.unwrap() });
}

// ── the test stage ─────────────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct ProbeArgs {
    /// Present while the worker holds the stage's host lease.
    lease_marker: String,
    /// Where the stage writes what it saw.
    report: String,
}

/// What the stage saw while it ran on the worker.
#[derive(Debug, Deserialize, Serialize)]
struct Report {
    lease_held: bool,
    gpu_devices: Vec<usize>,
    class: String,
}

/// Uppercases its text input and reports whether the lease was held while it
/// ran, its GPU devices and its queue class.
struct Probe;

#[async_trait]
impl Stage for Probe {
    const NAME: &'static str = "mesh_admission.probe";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = SmokeText;
    type Output = SmokeText;
    type Args = ProbeArgs;

    fn resource_envelope(&self, _: &ProbeArgs) -> ResourceEnvelope {
        ResourceEnvelope {
            ram_bytes: 64 << 20,
            ..Default::default()
        }
    }

    async fn run(
        &self,
        ctx: &StageContext,
        input: SmokeText,
        args: &ProbeArgs,
    ) -> Result<SmokeText, StageError> {
        let report = Report {
            lease_held: Path::new(&args.lease_marker).exists(),
            gpu_devices: ctx.gpu_devices.clone(),
            class: ctx.class.to_string(),
        };
        std::fs::write(&args.report, serde_json::to_vec(&report).unwrap()).unwrap();
        let body = std::fs::read_to_string(&input.path).unwrap();
        let out = ctx.stage_dir.join("probe-out.txt");
        std::fs::write(&out, body.to_uppercase()).unwrap();
        Ok(SmokeText {
            content_hash: ContentHash::hash_file(&out).unwrap(),
            path: out,
        })
    }

    fn placement(&self, _: &ProbeArgs) -> StagePlacement {
        StagePlacement::remote(DataClassification::Public)
    }
}

struct ProbeCookbook;

impl Cookbook for ProbeCookbook {
    fn name(&self) -> &'static str {
        "mesh_admission"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }
    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static S: &[(&str, ErasedStageCtor)] = &[(Probe::NAME, || Arc::new(Probe))];
        S
    }
}

fn registry() -> Arc<Catalog> {
    let mut registry = Catalog::new();
    registry.register(Box::new(ProbeCookbook));
    Arc::new(registry)
}

fn code() -> CodeIdentity {
    CodeIdentity::with_engine(BuildIdentity::engine())
        .with_cookbook(BuildIdentity::new("mesh-admission-test-cookbook", "1"))
}

// ── the scripted host admission ────────────────────────────────────────────

/// The hold a GPU rule gives while a trainer holds the GPU.
fn gpu_hold() -> HoldReason {
    HoldReason::new("gpu_trainer_resident", HoldKind::Ambient)
        .with_resource("gpu_largest_proc_mib")
        .with_current(9800.0)
        .with_limit("<=", 6144.0)
        .with_unit("MiB")
        .with_reason("a training process holds the GPU")
}

/// The hold as the submitter sees it: the worker adds its host.
fn gpu_hold_text() -> String {
    gpu_hold()
        .with_host(blut::host_identity::hostname())
        .to_string()
}

/// Holds the first `holds_first` asks with [`gpu_hold`], then admits with a
/// lease that grants GPU device 1 and keeps `lease_marker` while it lives.
#[derive(Debug)]
struct Fake {
    holds_first: u32,
    asks: AtomicU32,
    calls: Mutex<Vec<&'static str>>,
    queries: Mutex<Vec<AdmissionQuery>>,
    lease_marker: PathBuf,
}

impl Fake {
    fn new(holds_first: u32, dir: &Path) -> Arc<Self> {
        Arc::new(Self {
            holds_first,
            asks: AtomicU32::new(0),
            calls: Mutex::new(Vec::new()),
            queries: Mutex::new(Vec::new()),
            lease_marker: dir.join(format!("lease-{}", uuid::Uuid::new_v4())),
        })
    }

    fn calls(&self) -> Vec<&'static str> {
        self.calls.lock().unwrap().clone()
    }

    fn queries(&self) -> Vec<AdmissionQuery> {
        self.queries.lock().unwrap().clone()
    }
}

/// Removes the lease marker when the lease drops.
struct Marker(PathBuf);

impl Drop for Marker {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl HostAdmission for Fake {
    fn name(&self) -> &str {
        "fake"
    }

    fn enqueue(&self, q: &AdmissionQuery) {
        self.calls.lock().unwrap().push("enqueue");
        self.queries.lock().unwrap().push(q.clone());
    }

    fn try_admit(&self, _q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        self.calls.lock().unwrap().push("try");
        if self.asks.fetch_add(1, Ordering::SeqCst) < self.holds_first {
            return HostVerdict::Hold(vec![gpu_hold()]);
        }
        std::fs::write(&self.lease_marker, b"held").unwrap();
        HostVerdict::Admit(
            HostLease::new("fake")
                .with_grant(NodeResources::new().with_gpu_devices(vec![1]))
                .with_guard(Marker(self.lease_marker.clone())),
        )
    }

    fn withdraw(&self, _q: &AdmissionQuery) {
        self.calls.lock().unwrap().push("withdraw");
    }

    fn poll_interval(&self) -> Duration {
        Duration::from_millis(100)
    }
}

/// Each `enqueue` is followed by a `try`, and every ask that did not admit
/// by a `withdraw`: nothing stays filed with the host.
fn assert_nothing_left_filed(calls: &[&str]) {
    let mut asks = calls.chunks(3).peekable();
    while let Some(ask) = asks.next() {
        if asks.peek().is_none() && ask == ["enqueue", "try"] {
            return; // the last ask admitted
        }
        assert_eq!(ask, ["enqueue", "try", "withdraw"], "calls: {calls:?}");
    }
}

// ── nodes ──────────────────────────────────────────────────────────────────

fn objects(dir: &Path) -> Arc<MeshObjects> {
    Arc::new(MeshObjects::new(
        ObjectStore::filesystem(dir.join("store")),
        dir.join("chunks"),
    ))
}

struct Worker {
    _node: Arc<MeshNode>,
    key: Arc<KeyPair>,
    addr: SocketAddr,
    _dir: tempfile::TempDir,
}

/// A worker node keyed `key` that runs stages for `submitter`: on the stage
/// plane with `stage_worker`'s configuration applied, and as the task runner
/// with `runner`'s.
async fn worker(
    key: Arc<KeyPair>,
    submitter: &KeyPair,
    stage_worker: impl FnOnce(MeshStageWorker) -> MeshStageWorker,
    runner: impl FnOnce(SharedCacheRunner) -> SharedCacheRunner,
) -> Worker {
    let dir = tempfile::tempdir_in(scratch()).unwrap();
    let registry = registry();
    let objects = objects(dir.path());
    let policy: Arc<dyn DispatchPolicy> =
        Arc::new(DefaultDispatchPolicy::new(DispatchMatrix::default()));
    let task_runner: Arc<dyn MeshTaskRunner> = Arc::new(runner(
        SharedCacheRunner::new(
            registry.clone(),
            objects.store().clone(),
            dir.path().join("task-work"),
            key.clone(),
            policy,
            submitter.verifying,
        )
        .with_mesh_objects(objects.clone()),
    ));
    let node = MeshNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        key.clone(),
        PeerRegistry::load(&dir.path().join("peers.json")).unwrap(),
        NodeCapabilities {
            worker: true,
            scheduler: false,
        },
        Some(task_runner),
        false,
    )
    .await
    .unwrap();
    node.set_objects(objects.clone());
    node.set_stage_worker(Arc::new(stage_worker(
        MeshStageWorker::new(
            registry,
            objects,
            key.clone(),
            dir.path().join("stage-work"),
        )
        .accept_from(submitter.verifying)
        .with_code_identity(code()),
    )));
    let addr = node.local_addr().unwrap();
    Worker {
        _node: node,
        key,
        addr,
        _dir: dir,
    }
}

/// A worker whose stage plane admits through `fake`.
async fn stage_worker(key: Arc<KeyPair>, submitter: &KeyPair, fake: &Arc<Fake>) -> Worker {
    let layer: Arc<dyn HostAdmission> = fake.clone();
    worker(
        key,
        submitter,
        |w| w.with_host_admission(Some(layer)),
        |r| r,
    )
    .await
}

struct Submitter {
    node: Arc<MeshNode>,
    key: Arc<KeyPair>,
    objects: Arc<MeshObjects>,
    dir: tempfile::TempDir,
}

async fn submitter(key: Arc<KeyPair>, workers: &[&Worker]) -> Submitter {
    let dir = tempfile::tempdir_in(scratch()).unwrap();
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
        node.connect_to(w.addr, w.key.verifying.to_bytes())
            .await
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
    fn adapter(&self, peer_wait: Duration) -> MeshExecutionAdapter {
        MeshExecutionAdapter::new(
            self.node.clone(),
            self.objects.clone(),
            self.key.clone(),
            Arc::new(DefaultDispatchPolicy::new(DispatchMatrix::default())),
        )
        .with_code_identity(code())
        .with_peer_wait(peer_wait)
    }

    /// The probe's text input under a fresh source dir.
    fn input(&self, text: &str) -> (SmokeText, PathBuf) {
        let src = self
            .dir
            .path()
            .join(format!("src-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&src).unwrap();
        let path = src.join("in.txt");
        std::fs::write(&path, text).unwrap();
        (
            SmokeText {
                content_hash: ContentHash::hash_file(&path).unwrap(),
                path,
            },
            src,
        )
    }

    fn request(&self, text: &str, args: &ProbeArgs) -> ExecutionRequest {
        let (input, src) = self.input(text);
        let args = serde_json::to_value(args).unwrap();
        let stored = capture(
            &Probe as &dyn StageDyn,
            ErasedArtifact::from_typed(&input).unwrap(),
            &src,
            ArtifactRole::Input,
            None,
        )
        .unwrap();
        ExecutionRequest {
            protocol_version: EXECUTION_PROTOCOL_VERSION,
            execution_id: format!("exec-0-1-{}", uuid::Uuid::new_v4()),
            tenant: blut::tenant::Tenant::default(),
            stage_name: Probe::NAME.to_string(),
            stage_schema: Probe::SCHEMA,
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
            data_class: DataClassification::Public,
            deadline: ExecutionDeadline::from_now(None, Duration::from_secs(90)),
            queue_class: None,
            leave_check: None,
        }
    }

    /// Run the probe on the mesh with `adapter`.
    async fn run(&self, adapter: &MeshExecutionAdapter, args: &ProbeArgs) -> ExecutionResult {
        self.run_request(adapter, self.request("held or not", args))
            .await
    }

    async fn run_request(
        &self,
        adapter: &MeshExecutionAdapter,
        request: ExecutionRequest,
    ) -> ExecutionResult {
        let out = self
            .dir
            .path()
            .join(format!("out-{}", uuid::Uuid::new_v4()));
        drive_execution(
            adapter,
            request,
            &CancellationToken::new(),
            Arc::new(Probe),
            &out,
            Duration::from_millis(20),
        )
        .await
    }
}

/// Probe args whose lease marker is `fake`'s, with a fresh report path.
fn probe_args(fake: &Fake) -> ProbeArgs {
    ProbeArgs {
        lease_marker: fake.lease_marker.display().to_string(),
        report: io()
            .join(format!("report-{}.json", uuid::Uuid::new_v4()))
            .display()
            .to_string(),
    }
}

fn report(args: &ProbeArgs) -> Option<Report> {
    let bytes = std::fs::read(&args.report).ok()?;
    Some(serde_json::from_slice(&bytes).unwrap())
}

fn succeeded(result: ExecutionResult) -> String {
    match result {
        ExecutionResult::Succeeded { artifact, .. } => {
            let text: SmokeText = artifact.into_typed().unwrap();
            std::fs::read_to_string(&text.path).unwrap()
        }
        ExecutionResult::Failed(failure) => panic!("the stage failed: {failure}"),
        ExecutionResult::Cancelled => panic!("the stage was cancelled"),
        ExecutionResult::TimedOut { phase, .. } => panic!("the stage timed out in {phase:?}"),
    }
}

/// Two worker keys, the first with the lower peer id: with equal counts and
/// reputation the submitter offers a stage to the lower peer id first.
fn ordered_keys() -> (Arc<KeyPair>, Arc<KeyPair>) {
    let a = KeyPair::generate();
    let b = KeyPair::generate();
    let (first, second) =
        if PeerId::from_pubkey(&a.verifying).0 < PeerId::from_pubkey(&b.verifying).0 {
            (a, b)
        } else {
            (b, a)
        };
    (Arc::new(first), Arc::new(second))
}

// ── the stage plane ────────────────────────────────────────────────────────

/// A worker whose host holds comes back with the hold reasons, naming its
/// host; the stage runs nowhere; the submitter asked again after the worker's
/// poll interval until its peer wait ran out; every ask was withdrawn.
#[test]
fn a_held_stage_comes_back_with_its_reasons_and_runs_nowhere() {
    run(async {
        let sub_key = Arc::new(KeyPair::generate());
        let fake = Fake::new(u32::MAX, io());
        let w = stage_worker(Arc::new(KeyPair::generate()), &sub_key, &fake).await;
        let s = submitter(sub_key, &[&w]).await;
        let args = probe_args(&fake);

        let result = s.run(&s.adapter(Duration::from_secs(2)), &args).await;

        let ExecutionResult::Failed(failure) = result else {
            panic!("a held stage must fail its attempt once the peer wait runs out");
        };
        assert_eq!(failure.kind, ExecutionFailureKind::Unavailable, "{failure}");
        assert!(
            failure.message.contains("its host holds the stage")
                && failure.message.contains(&gpu_hold_text()),
            "the failure names the hold and the worker's host: {}",
            failure.message
        );
        assert!(report(&args).is_none(), "the stage ran nowhere");
        let calls = fake.calls();
        assert!(
            calls.iter().filter(|c| **c == "enqueue").count() >= 2,
            "the submitter asked the held worker again: {calls:?}"
        );
        assert_nothing_left_filed(&calls);
        assert!(!calls.ends_with(&["enqueue", "try"]), "never admitted");
    });
}

/// An admitted stage runs holding its lease, on the device the lease granted,
/// as the worker's class (default batch); the lease ends with the stage. The
/// query carries the stage's own needs and a job id of its own.
#[test]
fn an_admitted_stage_runs_holding_its_lease_on_the_granted_gpu() {
    run(async {
        let sub_key = Arc::new(KeyPair::generate());
        let fake = Fake::new(0, io());
        let w = stage_worker(Arc::new(KeyPair::generate()), &sub_key, &fake).await;
        let s = submitter(sub_key.clone(), &[&w]).await;
        let args = probe_args(&fake);

        let out = succeeded(s.run(&s.adapter(Duration::from_secs(10)), &args).await);

        assert_eq!(out, "HELD OR NOT");
        let seen = report(&args).expect("the stage ran");
        assert!(seen.lease_held, "the lease was held while the stage ran");
        assert_eq!(seen.gpu_devices, vec![1], "the lease's device");
        assert_eq!(seen.class, "batch");
        assert!(
            !Path::new(&args.lease_marker).exists(),
            "the lease ended with the stage"
        );
        assert_eq!(fake.calls(), ["enqueue", "try"]);
        let queries = fake.queries();
        let q = &queries[0];
        assert!(q.job_id.starts_with("p2p-exec-0-1-"), "{}", q.job_id);
        assert_eq!(q.node_idx, 0);
        assert_eq!(q.stage_name, Probe::NAME);
        assert_eq!(q.class, QueueClass::Batch);
        assert_eq!(q.needs.cpu_millis, 1000);
        assert_eq!(q.needs.ram_bytes, 64 << 20);
        assert_eq!(q.needs.gpu.count, 0);
        assert_eq!(
            q.label.as_deref(),
            Some(
                format!(
                    "p2p task from {}",
                    PeerId::from_pubkey(&sub_key.verifying).short()
                )
                .as_str()
            )
        );
    });
}

/// The submitter's queue class travels signed with the stage
/// (PARTICIPATION.md P9), capped at the worker's own class and never
/// `interactive` (P4): a remote class at or below the worker's is honoured,
/// one above it, `interactive` included, runs as the worker's.
#[test]
fn the_submitters_class_travels_with_the_stage_capped_at_the_workers() {
    run(async {
        let cases = [
            (QueueClass::Batch, QueueClass::Ci, QueueClass::Batch),
            (
                QueueClass::Batch,
                QueueClass::Interactive,
                QueueClass::Batch,
            ),
            (QueueClass::Ci, QueueClass::Interactive, QueueClass::Ci),
            (QueueClass::Ci, QueueClass::Ci, QueueClass::Ci),
            (QueueClass::Ci, QueueClass::Batch, QueueClass::Batch),
        ];
        for (own, asked, runs_as) in cases {
            let sub_key = Arc::new(KeyPair::generate());
            let fake = Fake::new(0, io());
            let layer: Arc<dyn HostAdmission> = fake.clone();
            let w = worker(
                Arc::new(KeyPair::generate()),
                &sub_key,
                |w| w.with_host_admission(Some(layer)).with_queue_class(own),
                |r| r,
            )
            .await;
            let s = submitter(sub_key.clone(), &[&w]).await;
            let args = probe_args(&fake);
            let mut request = s.request("classed", &args);
            request.queue_class = Some(asked);

            let out = succeeded(
                s.run_request(&s.adapter(Duration::from_secs(10)), request)
                    .await,
            );

            assert_eq!(out, "CLASSED");
            let case = format!("worker {own}, submitter {asked}");
            assert_eq!(fake.queries()[0].class, runs_as, "admitted: {case}");
            let seen = report(&args).expect("the stage ran");
            assert_eq!(seen.class, runs_as.as_str(), "ran: {case}");
        }
    });
}

/// The submitter offers a stage the first worker's host holds to the next
/// worker, whose host admits it, as that worker's configured class.
#[test]
fn a_held_stage_is_placed_on_a_worker_that_admits_it() {
    run(async {
        let sub_key = Arc::new(KeyPair::generate());
        let (first, second) = ordered_keys();
        let holding = Fake::new(u32::MAX, io());
        let admitting = Fake::new(0, io());
        let held_worker = stage_worker(first, &sub_key, &holding).await;
        let layer: Arc<dyn HostAdmission> = admitting.clone();
        let free_worker = worker(
            second,
            &sub_key,
            |w| {
                w.with_host_admission(Some(layer))
                    .with_queue_class(QueueClass::Ci)
            },
            |r| r,
        )
        .await;
        let s = submitter(sub_key, &[&held_worker, &free_worker]).await;
        let args = probe_args(&admitting);
        // The dispatch asks for more RAM than the stage's envelope.
        let mut request = s.request("held or not", &args);
        request.resources.memory_gib = 1;

        let out = succeeded(
            s.run_request(&s.adapter(Duration::from_secs(10)), request)
                .await,
        );

        assert_eq!(out, "HELD OR NOT");
        assert_eq!(
            holding.calls(),
            ["enqueue", "try", "withdraw"],
            "offered to the lower peer id first, which held it"
        );
        assert_eq!(admitting.calls(), ["enqueue", "try"]);
        let query = &admitting.queries()[0];
        assert_eq!(query.class, QueueClass::Ci);
        assert_eq!(
            query.needs.ram_bytes,
            1 << 30,
            "raised to what the dispatch asks"
        );
        let seen = report(&args).expect("the stage ran on the admitting worker");
        assert!(seen.lease_held);
        assert_eq!(seen.class, "ci");
    });
}

/// With one worker, a stage held twice waits: the submitter asks again after
/// the worker's poll interval, and the third ask admits and runs it.
#[test]
fn a_held_stage_waits_for_its_worker_and_runs_when_admitted() {
    run(async {
        let sub_key = Arc::new(KeyPair::generate());
        let fake = Fake::new(2, io());
        let w = stage_worker(Arc::new(KeyPair::generate()), &sub_key, &fake).await;
        let s = submitter(sub_key, &[&w]).await;
        let args = probe_args(&fake);

        let out = succeeded(s.run(&s.adapter(Duration::from_secs(20)), &args).await);

        assert_eq!(out, "HELD OR NOT");
        assert_eq!(
            fake.calls(),
            [
                "enqueue", "try", "withdraw", "enqueue", "try", "withdraw", "enqueue", "try"
            ]
        );
        assert!(report(&args).expect("ran").lease_held);
    });
}

// ── the task runner (`p2p node --dispatch-stage`) ──────────────────────────

/// `SharedCacheRunner` asks the same way: a held task fails with an error
/// naming the hold and the host, and nothing ran; once admitted, the task
/// runs holding its lease on the granted device.
#[test]
fn the_task_runner_fails_a_held_task_and_runs_an_admitted_one() {
    run(async {
        let sub_key = Arc::new(KeyPair::generate());
        let fake = Fake::new(1, io());
        let layer: Arc<dyn HostAdmission> = fake.clone();
        let w = worker(
            Arc::new(KeyPair::generate()),
            &sub_key,
            |w| w,
            |r| r.with_host_admission(Some(layer)),
        )
        .await;
        let s = submitter(sub_key.clone(), &[&w]).await;
        let conn = s
            .node
            .connect_to(w.addr, w.key.verifying.to_bytes())
            .await
            .unwrap();
        let registry = registry();
        let dispatch = |args: ProbeArgs| {
            let (input, src) = s.input("held or not");
            let out = s.dir.path().join(format!("out-{}", uuid::Uuid::new_v4()));
            let (node, objects, registry, conn) = (&s.node, &s.objects, &registry, &conn);
            let (sub_key, worker_key) = (sub_key.clone(), w.key.verifying);
            async move {
                dispatch_stage(
                    node,
                    objects,
                    registry,
                    &sub_key,
                    conn,
                    &worker_key,
                    Probe::NAME,
                    ErasedArtifact::from_typed(&input).unwrap(),
                    &src,
                    serde_json::to_value(&args).unwrap(),
                    Duration::from_secs(60),
                    &out,
                    Arc::new(MayLeave),
                )
                .await
            }
        };

        let held_args = probe_args(&fake);
        let err = dispatch(held_args.clone())
            .await
            .expect_err("the first ask holds");
        let err = err.to_string();
        assert!(
            err.contains("host admission holds stage 'mesh_admission.probe'")
                && err.contains(&gpu_hold_text()),
            "{err}"
        );
        assert!(report(&held_args).is_none());

        let args = probe_args(&fake);
        let done = dispatch(args.clone()).await.unwrap();
        let text: SmokeText = done.output.into_typed().unwrap();
        assert_eq!(std::fs::read_to_string(&text.path).unwrap(), "HELD OR NOT");
        let seen = report(&args).expect("the admitted task ran");
        assert!(seen.lease_held);
        assert_eq!(seen.gpu_devices, vec![1]);
        assert!(!Path::new(&args.lease_marker).exists());
        assert_eq!(
            fake.calls(),
            ["enqueue", "try", "withdraw", "enqueue", "try"]
        );
    });
}

// ── the host's own broker.toml ─────────────────────────────────────────────

/// A worker given no layer asks the rules and ledger its host's
/// `broker.toml` configures: a GPU rule that trips holds the stage with the
/// rule's reason, and once the reading is back under the limit the stage is
/// admitted through the ledger, which records the admission and the release
/// and keeps no ticket or lease behind.
#[test]
fn a_worker_obeys_the_rules_and_ledger_of_its_hosts_broker_toml() {
    run(async {
        let dir = tempfile::tempdir_in(scratch()).unwrap();
        let broker = dir.path().join("broker.toml");
        std::fs::write(
            &broker,
            "[queue]\ncapacity = { cpu = 4, ram = \"16G\", gpu = 0 }\n\n\
             [[rules]]\nname = \"gpu_trainer_resident\"\nmetric = \"gpu_largest_proc_mib\"\n\
             cmp = \"<=\"\nlimit = 6144\nreason = \"a training process holds the GPU\"\n",
        )
        .unwrap();
        let readings = dir.path().join("readings.json");
        std::fs::write(&readings, r#"{"gpu_largest_proc_mib": 9800}"#).unwrap();
        let admission_dir = dir.path().join("admission");
        // SAFETY: this test holds ENV (see `run`).
        unsafe {
            std::env::set_var("BLUT_BROKER_CONFIG", &broker);
            std::env::set_var("BLUT_ADMISSION_READINGS", &readings);
            std::env::set_var("BLUT_ADMISSION_DIR", &admission_dir);
        }

        let sub_key = Arc::new(KeyPair::generate());
        let w = worker(Arc::new(KeyPair::generate()), &sub_key, |w| w, |r| r).await;
        let s = submitter(sub_key, &[&w]).await;
        let adapter = s.adapter(Duration::from_secs(2));
        let marker = io().join("no-lease-marker");
        let args = ProbeArgs {
            lease_marker: marker.display().to_string(),
            report: io().join("held.json").display().to_string(),
        };

        let ExecutionResult::Failed(failure) = s.run(&adapter, &args).await else {
            panic!("the GPU rule holds the stage");
        };
        let hold = format!(
            "held by gpu_trainer_resident: 9800MiB (limit <= 6144MiB) on {} - a training process holds the GPU",
            blut::host_identity::hostname()
        );
        assert!(failure.message.contains(&hold), "{}", failure.message);
        assert!(report(&args).is_none(), "the held stage ran nowhere");
        let tickets = admission_dir.join("tickets");
        let left = std::fs::read_dir(&tickets).map_or(0, |d| d.count());
        assert_eq!(left, 0, "every ticket was withdrawn");

        std::fs::write(&readings, r#"{"gpu_largest_proc_mib": 1000}"#).unwrap();
        let args = ProbeArgs {
            lease_marker: marker.display().to_string(),
            report: io().join("admitted.json").display().to_string(),
        };
        let out = succeeded(s.run(&adapter, &args).await);
        assert_eq!(out, "HELD OR NOT");
        assert!(report(&args).is_some(), "the admitted stage ran");
        let leases = std::fs::read_dir(admission_dir.join("leases")).map_or(0, |d| d.count());
        assert_eq!(leases, 0, "the lease ended with the stage");
        let events = std::fs::read_to_string(admission_dir.join("events.jsonl")).unwrap();
        let events: Vec<serde_json::Value> = events
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let kinds: Vec<&str> = events
            .iter()
            .filter_map(|e| e["event"].as_str())
            .filter(|k| *k != "hold")
            .collect();
        // Each held ask filed a ticket and withdrew it; the admitted one
        // filed, was admitted and released.
        let (held, admitted) = kinds.split_at(kinds.len().saturating_sub(3));
        assert_eq!(admitted, ["file", "admit", "release"], "{events:?}");
        assert!(
            !held.is_empty() && held.chunks(2).all(|pair| pair == ["file", "withdraw"]),
            "{events:?}"
        );
        assert!(
            events[events.len() - 2]["job_id"]
                .as_str()
                .unwrap()
                .starts_with("p2p-exec-0-1-"),
            "{events:?}"
        );
        assert_eq!(events[events.len() - 2]["class"], "batch");
    });
}
