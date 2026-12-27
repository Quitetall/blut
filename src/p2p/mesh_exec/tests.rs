// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

use super::*;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use blut_types::admission::QueueClass;
use ed25519_dalek::Signature;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use super::placement::{NodeBook, bound, placement_of};
use super::run::sign_dispatch;
use super::wire::{
    RefusalCode, StageDispatch, StageRefusal, StageReply, StageRequest, open_stage_stream,
    read_msg, write_msg,
};
use crate::custody::gate::testing::RuleJudge;
use crate::error::TrainError;
use crate::framework::artifact::{Artifact, ArtifactContentId, ContentHash, InvocationKey};
use crate::framework::artifact_store::{ArtifactRole, capture};
use crate::framework::code_identity::{BuildIdentity, CodeIdentity};
use crate::framework::cookbook::{Catalog, Cookbook};
use crate::framework::error::StageError;
use crate::framework::execution::{
    DataClassification, EXECUTION_PROTOCOL_VERSION, ExecutionDeadline, ExecutionFailureKind,
    ExecutionRequest, ExecutionResources, ExecutionResult, drive_execution,
};
use crate::framework::object_store::ObjectStore;
use crate::framework::stage::{
    ErasedArtifact, ErasedStageCtor, Stage, StageContext, StageDyn, StagePlacement,
};
use crate::p2p::crypto::KeyPair;
use crate::p2p::dispatch::DefaultDispatchPolicy;
use crate::p2p::node::{MeshNode, MeshTaskRunner, NodeCapabilities};
use crate::p2p::objects::MeshObjects;
use crate::p2p::peer::{PeerCapabilities, PeerId, PeerInfo};
use crate::p2p::registry::PeerRegistry;
use crate::p2p::smoke::{SMOKE_STAGE, SmokeEcho, SmokeText};
use crate::p2p::task::{ResourceRequest, TASK_PROTOCOL_VERSION, TaskManifest, TaskResult};
use crate::p2p::trust::{DataClass, DispatchMatrix, TrustLevel};
use crate::recipes::recipe::RecipeDef;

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

/// Names a path in its args and echoes its input as `p2p-echo` does: work a
/// worker judges by what the path is in its own stores.
struct NamesPath;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct NamesPathArgs {
    data: String,
}

#[async_trait]
impl Stage for NamesPath {
    const NAME: &'static str = "mesh_exec_test.names_path";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [crate::framework::Resource] = &[];
    type Input = SmokeText;
    type Output = SmokeText;
    type Args = NamesPathArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        input: SmokeText,
        _: &NamesPathArgs,
    ) -> Result<SmokeText, StageError> {
        SmokeEcho
            .run(ctx, input, &crate::p2p::smoke::SmokeArgs::default())
            .await
    }
    fn placement(&self, _: &NamesPathArgs) -> StagePlacement {
        StagePlacement::remote(DataClassification::Public)
    }
}

/// Names its path, like [`NamesPath`], and fails with an error that quotes
/// it: a stage whose failure text carries what it read (L2).
struct FailsNaming;

#[async_trait]
impl Stage for FailsNaming {
    const NAME: &'static str = "mesh_exec_test.fails_naming";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [crate::framework::Resource] = &[];
    type Input = SmokeText;
    type Output = SmokeText;
    type Args = NamesPathArgs;
    async fn run(
        &self,
        _: &StageContext,
        _: SmokeText,
        args: &NamesPathArgs,
    ) -> Result<SmokeText, StageError> {
        Err(StageError::BadInput(format!("bad row in '{}'", args.data)))
    }
    fn placement(&self, _: &NamesPathArgs) -> StagePlacement {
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
            (NamesPath::NAME, || Arc::new(NamesPath)),
            (FailsNaming::NAME, || Arc::new(FailsNaming)),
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
async fn worker_with(code: &CodeIdentity, accept: &KeyPair, trust: Option<TrustLevel>) -> Worker {
    worker_judged_by(code, accept, trust, RuleJudge::new()).await
}

/// [`worker_with`], judging the work it gets by `judge`.
async fn worker_judged_by(
    code: &CodeIdentity,
    accept: &KeyPair,
    trust: Option<TrustLevel>,
    judge: Arc<RuleJudge>,
) -> Worker {
    worker_configured(code, accept, trust, |w| w.with_judge(judge)).await
}

/// [`worker_with`], with `configure` applied to its stage worker.
async fn worker_configured(
    code: &CodeIdentity,
    accept: &KeyPair,
    trust: Option<TrustLevel>,
    configure: impl FnOnce(MeshStageWorker) -> MeshStageWorker,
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
    node.set_stage_worker(Arc::new(configure(
        MeshStageWorker::new(
            Arc::new(registry),
            objects,
            key.clone(),
            dir.path().join("work"),
        )
        .accept_from(accept.verifying)
        .with_code_identity(code.clone())
        .with_judge(RuleJudge::new()),
    )));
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
            leave_check: None,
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
fn advertise(w: &Worker, name: &str, speed: f64, caps: crate::broker::cluster_place::ProfileCaps) {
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

/// PT-EST: a placement names the profile the peer's own advert says is in
/// force, so the history files the run under it. The advert is the peer's
/// text: only a profile name counts, and a spoofed advert names none.
#[test]
fn a_placement_names_the_peers_profile_only_as_a_profile_name() {
    let id = PeerId::from_pubkey(&KeyPair::generate().verifying);
    let advert = |profile: Option<&str>| crate::p2p::cluster::NodeAdvert {
        node: "node-desk".into(),
        host: "desk".into(),
        peer_id: id.to_string(),
        profile: profile.map(str::to_string),
        ..Default::default()
    };
    let p = placement_of(&id, Some(&advert(Some("away"))), Some("node-me"));
    assert_eq!(p.profile.as_deref(), Some("away"));
    assert_eq!(p.node.as_deref(), Some("node-desk"));
    assert_eq!(
        placement_of(&id, Some(&advert(None)), Some("node-me")).profile,
        None
    );
    for bad in ["", "Away", "away\u{1b}[31m", "a b", &"g".repeat(65)] {
        let p = placement_of(&id, Some(&advert(Some(bad))), Some("node-me"));
        assert_eq!(p.profile, None, "{bad:?}");
        assert_eq!(
            p.node.as_deref(),
            Some("node-desk"),
            "the node still counts"
        );
    }
    let other = PeerId::from_pubkey(&KeyPair::generate().verifying);
    let spoofed = crate::p2p::cluster::NodeAdvert {
        peer_id: other.to_string(),
        ..advert(Some("away"))
    };
    assert_eq!(
        placement_of(&id, Some(&spoofed), Some("node-me")).profile,
        None
    );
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

/// A second key advertising a node bound to another key, with no rotation
/// statement, is refused, and the refusal is recorded (PARTICIPATION.md
/// P11), informational whatever the key's trust: an advert carries no
/// statement the node's key signed, so not even a `registered` squatter is
/// offered the command that accepts it by hand. A merely untrusted peer
/// naming an unbound node, or a node identity that is not a node name, is
/// refused without a record.
#[test]
fn a_new_key_for_a_bound_node_is_refused_and_recorded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("peers.json");
    let (owner, squatter, stranger) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut registry = PeerRegistry::load(&path).unwrap();
    for (key, trust) in [
        (&owner, TrustLevel::Registered),
        (&squatter, TrustLevel::Registered),
        (&stranger, TrustLevel::Anonymous),
    ] {
        registry.upsert(PeerInfo::new(
            key.verifying,
            key.x25519_public,
            trust,
            PeerCapabilities::default(),
        ));
    }
    registry.save().unwrap();
    let book = HistoryNodeBook {
        local_id: None,
        history: Some(dir.path().to_path_buf()),
        registry: Some(path.clone()),
    };
    let (owner_id, squatter_id) = (
        PeerId::from_pubkey(&owner.verifying).to_string(),
        PeerId::from_pubkey(&squatter.verifying).to_string(),
    );
    let conflicts = crate::p2p::rotation::conflicts_path(&path);
    assert!(!book.bind("node-lab", &squatter_id, false));
    assert!(
        crate::p2p::rotation::read_conflicts(&conflicts, &registry)
            .unwrap()
            .is_empty(),
        "an untrusted peer naming an unbound node is no key conflict"
    );
    assert!(book.bind("node-desk", &owner_id, true));
    assert!(
        !book.bind("node-desk", &squatter_id, true),
        "a trusted squatter cannot take a bound node"
    );
    let recorded = crate::p2p::rotation::read_conflicts(&conflicts, &registry).unwrap();
    assert_eq!(recorded.len(), 1, "{recorded:?}");
    assert_eq!(recorded[0].node, "node-desk");
    assert_eq!(recorded[0].bound, owner_id);
    assert_eq!(recorded[0].claimed, squatter_id);
    // Review of K1: a registered squatter's advert was offered A's node.
    assert_eq!(recorded[0].pubkey, None, "{recorded:?}");
    assert_eq!(recorded[0].accept_command(), None, "{recorded:?}");
    assert!(recorded[0].how_to_accept().starts_with("informational"));
    // An anonymous key: recorded, informational, no command naming it.
    let stranger_id = PeerId::from_pubkey(&stranger.verifying).to_string();
    assert!(!book.bind("node-desk", &stranger_id, true));
    let recorded = crate::p2p::rotation::read_conflicts(&conflicts, &registry).unwrap();
    let informational = recorded
        .iter()
        .find(|c| c.claimed == stranger_id)
        .expect("the stranger's claim is recorded");
    assert_eq!(informational.accept_command(), None);
    assert!(informational.pubkey.is_none());
    // A node identity that is not a node name: not bound, not recorded.
    assert!(!book.bind("node-desk\u{1b}[2J", &owner_id, true));
    assert!(!book.bind("node-desk\u{1b}[2J", &squatter_id, true));
    assert!(
        !crate::broker::history::read_node_bindings_in(dir.path())
            .unwrap()
            .keys()
            .any(|node| node.contains('\u{1b}'))
    );
    assert_eq!(
        crate::p2p::rotation::read_conflicts(&conflicts, &registry)
            .unwrap()
            .len(),
        2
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

/// R1.2: a worker checked only the data class the coordinator declared;
/// nothing judged what the work names against this host's own stores, so
/// a path open on the coordinator that is restricted here was read and
/// its output sent back. The worker judges it, and refuses it unless Open.
#[tokio::test]
async fn a_worker_judges_the_work_against_its_own_stores() {
    let code = identity("1");
    let sub_key = Arc::new(KeyPair::generate());
    let judge = RuleJudge::new();
    judge.restrict("/r12-ward");
    let w = worker_judged_by(&code, &sub_key, None, judge.clone()).await;
    let s = submitter(sub_key.clone(), &[&w]).await;
    let restricted = sign_dispatch(
        &sub_key,
        &code,
        manifest(
            &s,
            SMOKE_STAGE,
            serde_json::json!({ "data": "/r12-ward/rec.edf" }),
        ),
    );
    let refused = refusal(raw_run(&s, &w, &restricted).await);
    assert_eq!(refused.code, RefusalCode::StaysLocal, "{refused:?}");
    assert!(
        refused.message.contains("this worker's own stores"),
        "{}",
        refused.message
    );
    // Work that names nothing restricted here gets past the judge (and
    // fails later, on the input it does not have).
    let open = sign_dispatch(
        &sub_key,
        &code,
        manifest(&s, SMOKE_STAGE, serde_json::json!({})),
    );
    assert!(!matches!(
        raw_run(&s, &w, &open).await,
        StageReply::Refused(StageRefusal {
            code: RefusalCode::StaysLocal,
            ..
        })
    ));
    assert!(
        judge
            .judged()
            .iter()
            .any(|(origin, _)| matches!(origin, crate::custody::Origin::Node { .. })),
        "the work was judged here"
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

/// A leave check a test turns off.
#[derive(Debug)]
struct Leaves(std::sync::atomic::AtomicBool);

impl crate::custody::gate::LeaveCheck for Leaves {
    fn may_leave(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// LAUNCH-1, LAUNCH-5: a stage waiting for a busy peer (up to its
/// deadline) asked nothing again before it was sent: a job no longer Open
/// by then was granted and offered all the same. Each turn of the wait,
/// and right before each grant and offer, the request's custody is asked
/// again; once it says no, nothing is granted or sent and the attempt fails
/// as a custody refusal, which the executor places again. The input is
/// granted only to the peer it is offered to, and never after the dispatch
/// ends.
#[tokio::test]
async fn a_stage_waiting_for_a_busy_peer_is_not_sent_once_its_custody_says_no() {
    use std::sync::atomic::Ordering;
    let code = identity("1");
    let sub_key = Arc::new(KeyPair::generate());
    let w = worker_configured(&code, &sub_key, None, |w| w.with_max_tasks(1)).await;
    let s = submitter(sub_key, &[&w]).await;
    let worker_id = PeerId::from_pubkey(&w.key.verifying);

    // The worker's one slot is taken.
    let first = tempfile::tempdir().unwrap();
    let busy = CancellationToken::new();
    let held = start_hold(&s, &code, first.path(), busy.clone()).await;
    assert!(wait_for(&first.path().join("started"), Duration::from_secs(30)).await);

    // A second stage waits for it, its custody Open.
    let second = tempfile::tempdir().unwrap();
    let leaves = Arc::new(Leaves(std::sync::atomic::AtomicBool::new(true)));
    let stage: Arc<dyn StageDyn> = Arc::new(Hold);
    let mut request = s.request(
        stage.as_ref(),
        "waits",
        serde_json::json!({ "markers": second.path() }),
        DataClassification::Public,
    );
    request.leave_check = Some(leaves.clone());
    let input_id = request.input.as_ref().unwrap().manifest.content_id;
    let adapter = s.adapter(&code, Duration::from_secs(10));
    let out = s.dir.path().join("out-waits");
    let waiting = tokio::spawn(async move {
        drive_execution(
            &adapter,
            request,
            &CancellationToken::new(),
            stage,
            &out,
            Duration::from_millis(20),
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(1500)).await;
    assert!(!waiting.is_finished(), "it waits for the busy peer");

    // Its job is restricted while it waits; then the slot frees.
    leaves.0.store(false, Ordering::SeqCst);
    busy.cancel();
    let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, held).await;
    let result = tokio::time::timeout(Duration::from_secs(30), waiting)
        .await
        .expect("the waiting stage ends")
        .unwrap();
    let ExecutionResult::Failed(failure) = result else {
        panic!("a stage whose custody says no is not sent");
    };
    assert!(failure.is_custody(), "{failure}");
    assert!(!failure.retryable, "{failure}");
    assert!(
        !second.path().join("started").exists(),
        "the stage never ran on the peer"
    );
    assert!(
        !s.objects.is_granted(&worker_id, input_id),
        "the input is not granted to the peer"
    );
}

/// LAUNCH-5: a dispatch granted its input to every peer it offered it to,
/// for six hours, and never revoked the grant. The peer that ran it reads
/// it no longer once the dispatch ends.
#[tokio::test]
async fn a_dispatch_revokes_its_input_grant_when_it_ends() {
    let code = identity("1");
    let sub_key = Arc::new(KeyPair::generate());
    let w = worker(&code, &sub_key).await;
    let s = submitter(sub_key, &[&w]).await;
    let adapter = s.adapter(&code, Duration::from_secs(10));
    let stage: Arc<dyn StageDyn> = Arc::new(SmokeEcho);
    let request = s.request(
        stage.as_ref(),
        "granted while it runs",
        serde_json::json!({}),
        DataClassification::Public,
    );
    let input_id = request.input.as_ref().unwrap().manifest.content_id;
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
    assert!(
        matches!(result, ExecutionResult::Succeeded { .. }),
        "the stage ran"
    );
    assert!(
        !s.objects
            .is_granted(&PeerId::from_pubkey(&w.key.verifying), input_id),
        "the grant ended with the dispatch"
    );
}

/// LAUNCH-2: a worker judged the work by its own stores once, as it took
/// it, then stored, granted and announced the output with no judgement
/// again: a restriction that committed while the stage ran sent its output
/// all the same. The worker asks again right before the output leaves.
#[tokio::test]
async fn a_worker_keeps_an_output_its_stores_restricted_while_it_ran() {
    let code = identity("1");
    let sub_key = Arc::new(KeyPair::generate());
    let judge = RuleJudge::new();
    // Committed as the worker's judgement of the work ends: it took the
    // work Open, and the registry moved before the output left.
    judge.restrict_while_judging("/r-late");
    let w = worker_judged_by(&code, &sub_key, None, judge.clone()).await;
    let s = submitter(sub_key, &[&w]).await;
    let adapter = s.adapter(&code, Duration::from_secs(10));
    let stage: Arc<dyn StageDyn> = Arc::new(NamesPath);
    let request = s.request(
        stage.as_ref(),
        "restricted while it ran",
        serde_json::json!({ "data": "/r-late/rec.edf" }),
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
    let ExecutionResult::Failed(failure) = result else {
        panic!("the output must stay on the worker");
    };
    assert!(
        failure.message.contains("this worker's own stores"),
        "{failure}"
    );
    assert!(!failure.retryable, "{failure}");
    assert!(
        judge
            .judged()
            .iter()
            .filter(|(origin, _)| matches!(origin, crate::custody::Origin::Node { .. }))
            .count()
            >= 2,
        "judged as it was taken and again before the output left: {:?}",
        judge.judged()
    );
}

/// L2: a worker that took the work Open re-checked its output before it
/// left, but a stage's failure went back with no check: its text (here the
/// row it read) left this host after the registry restricted what the work
/// names. A failure is asked about too, and one no longer Open goes back
/// as the withheld refusal, with none of the stage's text.
#[tokio::test]
async fn a_worker_keeps_the_failure_text_of_work_its_stores_restricted() {
    let code = identity("1");
    let sub_key = Arc::new(KeyPair::generate());
    let judge = RuleJudge::new();
    judge.restrict_while_judging("/r-fails");
    let w = worker_judged_by(&code, &sub_key, None, judge.clone()).await;
    let s = submitter(sub_key, &[&w]).await;
    let adapter = s.adapter(&code, Duration::from_secs(10));
    let stage: Arc<dyn StageDyn> = Arc::new(FailsNaming);
    let request = s.request(
        stage.as_ref(),
        "fails after a restriction",
        serde_json::json!({ "data": "/r-fails/rec.edf" }),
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
    let ExecutionResult::Failed(failure) = result else {
        panic!("the stage failed");
    };
    assert!(
        failure.message.contains("this worker's own stores"),
        "{failure}"
    );
    assert!(!failure.message.contains("bad row"), "{failure}");
}
