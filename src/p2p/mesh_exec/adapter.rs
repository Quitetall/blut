// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! [`MeshExecutionAdapter`]: the submitter side, which places eligible stages on peers.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use ed25519_dalek::VerifyingKey;
use tokio_util::sync::CancellationToken;

use crate::broker::cluster_place::{self, NodeView, RunEstimator, Work};
use crate::error::TrainError;
use crate::framework::artifact::ArtifactContentId;
use crate::framework::code_identity::CodeIdentity;
use crate::framework::execution::{
    EXECUTION_PROTOCOL_VERSION, ExecutionAdapter, ExecutionFailure, ExecutionHandle,
    ExecutionLifecycle, ExecutionMode, ExecutionPlacement, ExecutionRequest, ExecutionSnapshot,
    ExecutionTerminal,
};
use crate::p2p::crypto::KeyPair;
use crate::p2p::dispatch::DispatchPolicy;
use crate::p2p::node::MeshNode;
use crate::p2p::objects::MeshObjects;
use crate::p2p::peer::{PeerCapabilities, PeerId, PeerInfo};
use crate::p2p::task::{ResourceRequest, TaskManifest};
use crate::p2p::trust::{DataClass, DispatchMatrix, TrustLevel};

use super::placement::{NodeBook, placement_of, trust_hint};
use super::run::{run_dispatch, sign_dispatch};
use super::wire::{
    StageDispatch, StageReply, StageRequest, WorkerHello, open_stage_stream, read_msg, write_msg,
};
use super::{ADVERT_TTL, CANCEL_GRACE, CONTROL_TIMEOUT, DEFAULT_PEER_WAIT, HELLO_TTL, HOLDS_CAP};

// ── submitter ─────────────────────────────────────────────────────────────

/// The execution adapter that places eligible stages on mesh peers
/// ([module docs](super)). Mode [`ExecutionMode::P2p`].
#[derive(Clone)]
pub struct MeshExecutionAdapter {
    inner: Arc<AdapterInner>,
}

pub(super) struct AdapterInner {
    node: Arc<MeshNode>,
    pub(super) objects: Arc<MeshObjects>,
    pub(super) keypair: Arc<KeyPair>,
    policy: Arc<dyn DispatchPolicy>,
    identity: CodeIdentity,
    identity_digest: [u8; 32],
    pub(super) peer_wait: Duration,
    pub(super) generation: AtomicU64,
    pub(super) peers: parking_lot::Mutex<HashMap<PeerId, PeerState>>,
    /// Each node's duration estimate of a stage (PT-PLACE); `None` leaves
    /// only speeds and adverts to the placement.
    estimator: Option<Arc<dyn RunEstimator>>,
    /// This machine's node identity and the node-to-peer bindings, for
    /// attributing a peer's runs to its node; without it no run names one.
    pub(super) node_book: Option<Arc<dyn NodeBook>>,
    place_policy: cluster_place::Policy,
}

#[derive(Default)]
pub(super) struct PeerState {
    /// The last hello (or why there was none), when, and on which connection.
    hello: Option<(Result<WorkerHello, String>, Instant, usize)>,
    in_flight: u32,
    dispatched: u64,
    pub(super) busy_until: Option<Instant>,
    /// Until when the peer's host holds this submitter's stages (#144), and
    /// its reasons. A held peer is asked again after that, and is not waited
    /// for past the peer wait.
    pub(super) held: Option<(Instant, String)>,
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
pub(super) struct Candidate {
    pub(super) id: PeerId,
    pub(super) conn: quinn::Connection,
    pub(super) key: VerifyingKey,
    hello: WorkerHello,
    rank: (u32, u64, i64),
    /// The peer as cluster placement sees it, without this submitter's
    /// counts, which [`AdapterInner::reserve_best`] fills in.
    pub(super) view: NodeView,
    /// Where the stage runs when this peer takes it: the host and node
    /// identity its advert names, for the submitter's history (PT-EST).
    pub(super) placement: ExecutionPlacement,
    /// This machine's registry trusts the peer at `ADVERT_TRUST` or more,
    /// so it may bind a node identity.
    pub(super) trusted: bool,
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
                // The adverts it relays are for `blut cluster status`,
                // not placement: placement uses only a peer's own answer.
                Ok(Ok(mut advert)) if !advert.withheld => {
                    advert.relayed.clear();
                    Some(advert)
                }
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
    pub(super) async fn candidates(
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
            // Each peer's estimate is under the profile its advert says is
            // in force there (PT-EST).
            let asks: Vec<(String, Option<String>)> = out
                .iter()
                .map(|c| (c.view.id.clone(), c.view.profile.clone()))
                .collect();
            let workload = work.workload.clone();
            let runs = tokio::task::spawn_blocking(move || {
                asks.iter()
                    .map(|(node, profile)| estimator.run_ms(&workload, node, profile.as_deref()))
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

    pub(super) fn sign(&self, manifest: TaskManifest) -> StageDispatch {
        sign_dispatch(&self.keypair, &self.identity, manifest)
    }
}
impl AdapterInner {
    /// Take the best of `candidates` for `work` with the current counts,
    /// skipping full or busy peers, and count it as in flight and used before
    /// the lock is released. Best is the earliest estimated finish
    /// (`cluster_place::choose`: the peer's run estimate, speed, profile
    /// headroom and load, and whether it holds the input); among ties the
    /// fewest in flight, then the least used, then reputation. Returns why
    /// it was chosen.
    pub(super) fn reserve_best(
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
    pub(super) fn note_holds(&self, id: &PeerId, content: ArtifactContentId) {
        let mut peers = self.peers.lock();
        let holds = &mut peers.entry(id.clone()).or_default().holds;
        if holds.len() >= HOLDS_CAP {
            holds.clear();
        }
        holds.insert(content);
    }

    /// Undo [`reserve_best`](Self::reserve_best) for a peer that did not
    /// take the stage.
    pub(super) fn release(&self, id: &PeerId, unused: bool) {
        if let Some(state) = self.peers.lock().get_mut(id) {
            state.in_flight = state.in_flight.saturating_sub(1);
            if unused {
                state.dispatched = state.dispatched.saturating_sub(1);
            }
        }
    }

    pub(super) async fn record(&self, candidate: &Candidate, success: bool) {
        self.node
            .record_peer_outcome(&candidate.key, Some(candidate.hello.x25519_pub), success)
            .await;
    }
}

pub(super) struct InFlight {
    pub(super) inner: Arc<AdapterInner>,
    pub(super) id: PeerId,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.inner.release(&self.id, false);
    }
}
