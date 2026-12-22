// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `MeshNode` — one process that is a QUIC server + worker + optional scheduler
//! (ADR 0079 A3).
//!
//! The legacy split — `blut p2p serve` (coordinator) vs `blut p2p connect`
//! (worker) — hard-codes the role at the CLI. A symmetric mesh makes the NODE
//! the unit: every node listens, can accept + run work (the `worker`
//! capability), and can dispatch work (the `scheduler` capability). "Coordinator"
//! becomes the scheduler capability; the existing dispatch machinery is reused,
//! only connection ownership moves into the node.
//!
//! A node serves the symmetric bi-stream protocol (A2) on EVERY connection it
//! holds, inbound (mutual-TLS-authenticated, A1) or dialed by it: `Ping`→`Pong`,
//! `Hello`→`HelloAck`, `PeerExchange`→`Ack` (A5), and — with the `worker`
//! capability — `Task`→run it and reply `Result`. Streams that start with
//! [`OBJECT_STREAM_TAG`] are the object
//! plane ([`crate::p2p::objects`]): a peer fetching stage data it was granted.
//! Each stream is served in its own task, so a long task does not block a
//! gossip exchange or an object fetch on the same connection.
//!
//! **Gossip (A5).** With [`MeshNode::start_gossip`], the node pushes a signed
//! [`PeerExchange`] to every connected peer on connect and every
//! [`GossipConfig::interval`], learns the peers its neighbours advertise, and
//! dials them (bounded, with backoff). Gossip never changes trust: learned
//! peers are not written to the peer registry, and every dial pins the
//! advertised key, so an address learned from gossip can only ever reach the
//! identity it was advertised with.
//!
//! **Gossip of adverts.** With gossip running, the node also signs its own
//! advert and pushes it, with the other nodes' adverts it has verified, to
//! every connected member (a peer its registry trusts at [`ADVERT_TRUST`] or
//! more), on connect and every interval. It takes pushed adverts only from
//! members, verifies each (signature, the signer's own identity, expiry,
//! generation) and keeps them in a bounded cache
//! ([`crate::p2p::advert_gossip`]), which its own advert's answer to a member
//! carries on. An advert grants nothing: it is never written to the registry
//! and never dialed.
//!
//! Task EXECUTION is pluggable via [`MeshTaskRunner`] so the node core is
//! testable without the full stage-execution stack; the production runner is
//! [`SharedCacheRunner`](crate::p2p::mesh_runner::SharedCacheRunner).
//!
//! [`OBJECT_STREAM_TAG`]: crate::p2p::objects::OBJECT_STREAM_TAG
//! [`PeerExchange`]: crate::p2p::gossip::PeerExchange

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use ed25519_dalek::VerifyingKey;
use tokio::sync::RwLock;

use crate::error::TrainError;
use crate::p2p::crypto::KeyPair;
use crate::p2p::mesh_exec::MeshStageWorker;
use crate::p2p::mesh_wire::{MeshFrame, mesh_request};
use crate::p2p::objects::MeshObjects;
use crate::p2p::peer::PeerId;
use crate::p2p::registry::PeerRegistry;
use crate::p2p::task::{TaskManifest, TaskResult};
use crate::p2p::transport::{P2pClient, P2pServer, tls_authenticated_pubkey};
use crate::p2p::trust::TrustLevel;

mod adverts;
mod gossip;
mod keys;
mod serve;

pub use gossip::GossipConfig;

/// What a node is willing to do. Both default on: a plain `blut p2p node` is a
/// full peer. `--no-worker` / `--no-scheduler` carve capabilities off (e.g. a
/// k8s worker pool runs `--no-scheduler` nodes).
#[derive(Clone, Copy, Debug)]
pub struct NodeCapabilities {
    /// Accept + execute dispatched tasks.
    pub worker: bool,
    /// Dispatch tasks to peers.
    pub scheduler: bool,
}

impl Default for NodeCapabilities {
    fn default() -> Self {
        Self {
            worker: true,
            scheduler: true,
        }
    }
}

/// Where a dispatched task came from: the authenticated peer and the
/// connection it arrived on. A runner that lacks the task's input fetches it
/// from this peer over this connection ([`crate::p2p::objects`]).
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct TaskOrigin {
    /// The TLS-authenticated peer that sent the task.
    pub peer: PeerId,
    /// The connection the task arrived on.
    pub conn: quinn::Connection,
}

impl TaskOrigin {
    pub fn new(peer: PeerId, conn: quinn::Connection) -> Self {
        Self { peer, conn }
    }
}

/// Executes a dispatched task and returns a signed result. Pluggable so the
/// node core is independent of the stage-execution stack.
///
/// RESOURCE OBLIGATION: the node serves `Task` frames without a built-in
/// concurrency cap or timeout — a production `MeshTaskRunner` MUST enforce
/// `task.timeout_secs` (e.g. `tokio::time::timeout`) and bound its own
/// concurrency (the broker admission gate / a semaphore), so a peer cannot
/// flood a worker. The node-level dispatch trust gate lands in A4.
#[async_trait]
pub trait MeshTaskRunner: Send + Sync {
    async fn run(&self, task: TaskManifest) -> Result<TaskResult, TrainError>;

    /// Run a task knowing where it came from. The node calls this; the default
    /// ignores the origin and calls [`run`](Self::run). A runner that can fetch
    /// missing inputs from the dispatching peer overrides it.
    async fn run_from(
        &self,
        task: TaskManifest,
        origin: &TaskOrigin,
    ) -> Result<TaskResult, TrainError> {
        let _ = origin;
        self.run(task).await
    }
}

/// Builds the advert a node answers `AdvertRequest` with: its capacity,
/// profiles, speed and load (PARTICIPATION.md P9). It may read files, so the
/// node calls it on a blocking thread. The node fills in the peers itself.
pub trait AdvertSource: Send + Sync {
    fn advert(&self) -> crate::p2p::cluster::NodeAdvert;

    /// Whether `peer` is this machine's own cluster client (the key `blut
    /// cluster status` dials with), which sees the full advert whatever the
    /// registry says. Default: no peer is.
    fn is_local_client(&self, peer: &PeerId) -> bool {
        let _ = peer;
        false
    }
}

/// The registry trust a peer needs for this node's full advert: the trust
/// `blut cluster join` gives a cluster's seed ([`crate::p2p::cluster::SEED_TRUST`]),
/// the first level an operator grants on purpose. A connecting peer is
/// registered `Anonymous` by the handshake alone, so `Anonymous` means only
/// "connected".
pub const ADVERT_TRUST: TrustLevel = TrustLevel::Registered;

/// Max distinct peers the gossip address book will hold — a memory bound
/// against a flood of distinct keys gossiped over many exchanges (A5).
const MAX_ADDR_BOOK: usize = 4096;

/// Concurrent bi-streams one connection may have in service at once. QUIC's
/// own stream limit bounds what is open; this bounds what is being worked on.
const MAX_STREAMS_IN_SERVICE: usize = 16;

/// How long a peer may take to send the first byte of a request once it has
/// opened a stream.
const REQUEST_HEADER_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a peer may take to send the rest of a request frame.
const REQUEST_BODY_TIMEOUT: Duration = Duration::from_secs(300);

/// Inbound handshakes completed concurrently.
const MAX_HANDSHAKES_IN_FLIGHT: usize = 64;

/// Bound on one gossip push (open stream, send, read the ack).
const GOSSIP_PUSH_TIMEOUT: Duration = Duration::from_secs(15);

/// Token bucket for inbound exchanges per peer: burst, then one per second.
const GOSSIP_BURST: f64 = 8.0;

/// How the node came to know a peer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PeerSource {
    /// Given on the command line (`--seed`).
    Seed,
    /// Dialed directly by this node's caller.
    Dialed,
    /// Learned from a neighbour's signed peer exchange.
    Gossip,
    /// Connected to us; known only from that connection.
    Inbound,
}

impl PeerSource {
    pub fn label(self) -> &'static str {
        match self {
            PeerSource::Seed => "seed",
            PeerSource::Dialed => "dialed",
            PeerSource::Gossip => "gossip",
            PeerSource::Inbound => "inbound",
        }
    }
}

/// One row of [`MeshNode::mesh_view`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct MeshPeerView {
    pub id: PeerId,
    /// The address the node would dial, if it knows one.
    pub addr: Option<SocketAddr>,
    pub source: PeerSource,
    /// Whether a live connection exists (either direction).
    pub connected: bool,
    /// Consecutive failed dials.
    pub failures: u32,
}

/// One address-book entry: who (the key every dial pins) and where.
#[derive(Clone, Debug)]
struct BookEntry {
    pubkey: VerifyingKey,
    addr: SocketAddr,
    source: PeerSource,
    /// This node has connected to `addr` and the pinned key answered.
    confirmed: bool,
    /// The address came from the peer's OWN signed record (not a third party).
    self_advertised: bool,
    failures: u32,
    next_dial: Option<Instant>,
}

/// Per-sender gossip receive state: replay order + rate limit.
#[derive(Clone, Debug)]
struct GossipRx {
    last_issued_at: i64,
    tokens: f64,
    refilled: Instant,
}

/// Whether `addr` is worth dialing: a concrete unicast address and port.
fn dialable(addr: &SocketAddr) -> bool {
    let ip = addr.ip();
    let broadcast = matches!(ip, std::net::IpAddr::V4(v4) if v4.is_broadcast());
    addr.port() != 0 && !ip.is_unspecified() && !ip.is_multicast() && !broadcast
}

/// A symmetric mesh node.
pub struct MeshNode {
    server: Arc<P2pServer>,
    keypair: Arc<KeyPair>,
    node_id: PeerId,
    caps: NodeCapabilities,
    /// Present iff `caps.worker` — how the node runs a dispatched task.
    runner: Option<Arc<dyn MeshTaskRunner>>,
    /// Live connections in either direction, keyed by the peer's
    /// TLS-authenticated id.
    connections: Arc<RwLock<HashMap<PeerId, quinn::Connection>>>,
    /// Peers this node can dial: id → pinned key + address (A5). Gossip
    /// teaches only WHERE a peer is; the key in each entry is what every dial
    /// pins, so a learned address can only reach the advertised identity.
    addr_book: Arc<RwLock<HashMap<PeerId, BookEntry>>>,
    /// Optional local status hub (D5). On an INITIATOR node, forwarded worker
    /// `Status` frames are ingested here so one status.jsonl tells the whole
    /// multi-host story. `None` on a plain worker.
    status_hub: std::sync::Mutex<Option<Arc<crate::framework::status::StatusHub>>>,
    /// Object plane: what this node serves to (and fetches from) peers.
    objects: std::sync::Mutex<Option<Arc<MeshObjects>>>,
    /// Stage plane: runs stages a submitter's `recipe run --launcher p2p`
    /// dispatches here ([`crate::p2p::mesh_exec`]).
    stage_worker: std::sync::Mutex<Option<Arc<MeshStageWorker>>>,
    /// The address advertised in this node's own gossip record.
    advertise: std::sync::Mutex<Option<SocketAddr>>,
    /// What this node says about itself when a peer asks (`AdvertRequest`,
    /// PARTICIPATION.md P9). `None`: it does not advertise.
    advert: std::sync::Mutex<Option<Arc<dyn AdvertSource>>>,
    /// Some once gossip runs.
    gossip: std::sync::Mutex<Option<GossipConfig>>,
    gossip_rx: std::sync::Mutex<HashMap<PeerId, GossipRx>>,
    /// Other nodes' signed adverts this node verified, to relay to members
    /// (gossip of adverts, [`crate::p2p::advert_gossip`]).
    adverts: std::sync::Mutex<crate::p2p::advert_gossip::AdvertCache>,
    /// The generation of the last advert this node signed.
    advert_generation: std::sync::atomic::AtomicU64,
    /// Per-member rate limit on pushed adverts: tokens and when refilled.
    advert_rx: std::sync::Mutex<HashMap<PeerId, (f64, Instant)>>,
    dialing: std::sync::Mutex<HashSet<PeerId>>,
    wake: tokio::sync::Notify,
    me: Weak<MeshNode>,
    /// Key rotation: the chain this node presents, and the node bindings
    /// an accepted rotation moves (PARTICIPATION.md P11).
    keys: keys::KeyState,
}

impl MeshNode {
    /// Bind the node's QUIC server and start its accept loop. A `worker` node
    /// MUST supply a `runner`; a scheduler-only node passes `None`. `allow_legacy`
    /// accepts pre-mutual-auth peers (the A1 escape hatch).
    pub async fn bind(
        addr: SocketAddr,
        keypair: Arc<KeyPair>,
        peers: PeerRegistry,
        caps: NodeCapabilities,
        runner: Option<Arc<dyn MeshTaskRunner>>,
        allow_legacy: bool,
    ) -> Result<Arc<Self>, TrainError> {
        if caps.worker && runner.is_none() {
            return Err(TrainError::other(
                "a worker-capable MeshNode requires a MeshTaskRunner",
            ));
        }
        if !caps.worker && !caps.scheduler {
            return Err(TrainError::other(
                "a MeshNode must have at least one of {worker, scheduler}",
            ));
        }
        let node_id = PeerId::from_pubkey(&keypair.verifying);
        let server = Arc::new(
            P2pServer::bind_with_options(addr, keypair.clone(), peers, allow_legacy).await?,
        );
        let node = Arc::new_cyclic(|me| Self {
            server,
            keypair,
            node_id,
            caps,
            runner,
            connections: Arc::new(RwLock::new(HashMap::new())),
            addr_book: Arc::new(RwLock::new(HashMap::new())),
            status_hub: std::sync::Mutex::new(None),
            objects: std::sync::Mutex::new(None),
            stage_worker: std::sync::Mutex::new(None),
            advertise: std::sync::Mutex::new(None),
            advert: std::sync::Mutex::new(None),
            gossip: std::sync::Mutex::new(None),
            gossip_rx: std::sync::Mutex::new(HashMap::new()),
            adverts: std::sync::Mutex::new(Default::default()),
            advert_generation: std::sync::atomic::AtomicU64::new(0),
            advert_rx: std::sync::Mutex::new(HashMap::new()),
            dialing: std::sync::Mutex::new(HashSet::new()),
            wake: tokio::sync::Notify::new(),
            me: me.clone(),
            keys: keys::KeyState::default(),
        });
        let accept = node.clone();
        tokio::spawn(async move { accept.accept_loop().await });
        Ok(node)
    }

    /// The node's own identity.
    pub fn node_id(&self) -> &PeerId {
        &self.node_id
    }

    /// The address the node is listening on.
    pub fn local_addr(&self) -> Result<SocketAddr, TrainError> {
        self.server.local_addr()
    }

    /// The node's capabilities.
    pub fn capabilities(&self) -> NodeCapabilities {
        self.caps
    }

    /// This node's LOCAL reputation for a peer (0.0–1.0), or `None` if unknown.
    /// Local-only (A6) — never shared over the wire.
    pub async fn peer_reputation(&self, id: &PeerId) -> Option<f64> {
        self.server.peers.read().await.get(id).map(|p| p.reputation)
    }

    /// This node's registry trust for a peer, or `None` if it is not in the
    /// registry. Gossip never writes the registry, so learning a peer by
    /// gossip, or dialing it, leaves this `None`; a peer that connects TO this
    /// node is registered by the handshake, as `Anonymous` unless the
    /// registry already trusts it.
    pub async fn peer_trust(&self, id: &PeerId) -> Option<TrustLevel> {
        self.server.peers.read().await.get(id).map(|p| p.trust)
    }

    /// The address known for a peer (from a seed, a dial, or gossip, A5).
    pub async fn learned_addr(&self, id: &PeerId) -> Option<SocketAddr> {
        self.addr_book.read().await.get(id).map(|e| e.addr)
    }

    /// The Ed25519 key this node pins for a peer: from its address book, or
    /// the TLS identity of a live connection.
    pub async fn peer_pubkey(&self, id: &PeerId) -> Option<VerifyingKey> {
        if let Some(e) = self.addr_book.read().await.get(id) {
            return Some(e.pubkey);
        }
        let conn = self.connections.read().await.get(id).cloned()?;
        let key = tls_authenticated_pubkey(&conn)?;
        VerifyingKey::from_bytes(&key).ok()
    }

    /// A live connection to `id`, if there is one (either direction).
    pub async fn connection_to(&self, id: &PeerId) -> Option<quinn::Connection> {
        self.connections
            .read()
            .await
            .get(id)
            .filter(|c| c.close_reason().is_none())
            .cloned()
    }

    /// Ids of every peer with a live connection.
    pub async fn connected_peers(&self) -> Vec<PeerId> {
        self.connections
            .read()
            .await
            .iter()
            .filter(|(_, c)| c.close_reason().is_none())
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Every peer this node knows: address-book entries plus live connections
    /// it has no address for. Sorted by id.
    pub async fn mesh_view(&self) -> Vec<MeshPeerView> {
        let connected: HashSet<PeerId> = self.connected_peers().await.into_iter().collect();
        let book = self.addr_book.read().await;
        let mut out: Vec<MeshPeerView> = book
            .iter()
            .map(|(id, e)| MeshPeerView {
                id: id.clone(),
                addr: Some(e.addr),
                source: e.source,
                connected: connected.contains(id),
                failures: e.failures,
            })
            .collect();
        for id in &connected {
            if !book.contains_key(id) {
                out.push(MeshPeerView {
                    id: id.clone(),
                    addr: None,
                    source: PeerSource::Inbound,
                    connected: true,
                    failures: 0,
                });
            }
        }
        out.sort_by_key(|p| p.id.0);
        out
    }

    /// Attach a status hub (D5): forwarded worker `Status` frames are ingested
    /// into it, so an initiator's status.jsonl carries every host's lifecycle.
    pub fn set_status_hub(&self, hub: Arc<crate::framework::status::StatusHub>) {
        *self.status_hub.lock().unwrap() = Some(hub);
    }

    /// Attach the object plane: the node then serves granted objects to peers
    /// and grants each task's output to the peer that dispatched it.
    pub fn set_objects(&self, objects: Arc<MeshObjects>) {
        *self.objects.lock().unwrap_or_else(|p| p.into_inner()) = Some(objects);
    }

    /// The attached object plane, if any.
    pub fn objects(&self) -> Option<Arc<MeshObjects>> {
        self.objects
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Attach the stage plane: the node then runs stages that submitters'
    /// `recipe run --launcher p2p` dispatch to it, as `worker` allows. Without
    /// one, a stage-plane request is refused.
    pub fn set_stage_worker(&self, worker: Arc<MeshStageWorker>) {
        *self.stage_worker.lock().unwrap_or_else(|p| p.into_inner()) = Some(worker);
    }

    fn stage_worker(&self) -> Option<Arc<MeshStageWorker>> {
        self.stage_worker
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// This node's registry trust and local reputation for a peer, or `None`
    /// if it is not in the registry.
    pub async fn peer_trust_and_reputation(&self, id: &PeerId) -> Option<(TrustLevel, f64)> {
        self.server
            .peers
            .read()
            .await
            .get(id)
            .map(|p| (p.trust, p.reputation))
    }

    /// Record the outcome of a stage this node dispatched to a peer: its
    /// completed or failed count and its local reputation (A6). With the
    /// peer's X25519 key known, a peer this node only dialed (or learned by
    /// gossip) is added to the registry first, as `Anonymous`, so `blut p2p
    /// peers list` shows every peer that ran work for it and an operator can
    /// raise its trust. The registry is saved off this task.
    pub async fn record_peer_outcome(
        &self,
        pubkey: &VerifyingKey,
        x25519: Option<[u8; 32]>,
        ok: bool,
    ) {
        let id = PeerId::from_pubkey(pubkey);
        {
            let mut peers = self.server.peers.write().await;
            if peers.get(&id).is_none() {
                let Some(x25519) = x25519 else {
                    return;
                };
                peers.upsert(crate::p2p::peer::PeerInfo::new(
                    *pubkey,
                    x25519_dalek::PublicKey::from(x25519),
                    TrustLevel::Anonymous,
                    crate::p2p::peer::PeerCapabilities::default(),
                ));
            }
            peers.update_reputation(&id, ok);
        }
        self.server.persist_peers();
    }

    /// Close every connection (peers see an orderly close, not a timeout) and
    /// wait at most `drain` for the closes to reach them. A worker running a
    /// stage for this node stops it when its connection closes.
    pub async fn shutdown(&self, drain: Duration) {
        // Connections this node dialed live on their own client endpoints,
        // which closing the server endpoint does not reach.
        let conns: Vec<quinn::Connection> =
            self.connections.read().await.values().cloned().collect();
        for conn in &conns {
            conn.close(0u32.into(), b"node shutting down");
        }
        self.server.shutdown();
        self.server.drain(drain).await;
        // Let the dialed connections' drivers put their close on the wire.
        tokio::time::sleep(drain.min(Duration::from_millis(250))).await;
        // Outcomes recorded moments ago may still be waiting for the
        // background save; the process may exit next.
        self.server.flush_peers().await;
    }

    /// Set the address this node advertises for itself in gossip. Without it
    /// the node advertises its listen address; a wildcard listen address
    /// (`0.0.0.0` / `::`) is sent as-is and each receiver substitutes the IP it
    /// observes on the connection. Behind NAT or a port forward whose public
    /// port differs from the listen port, set this to the public address.
    pub fn set_advertise_addr(&self, addr: SocketAddr) {
        *self.advertise.lock().unwrap_or_else(|p| p.into_inner()) = Some(addr);
    }

    /// Answer `AdvertRequest` with what `source` builds (PARTICIPATION.md
    /// P9). Without one the node refuses the request.
    pub fn set_advert_source(&self, source: Arc<dyn AdvertSource>) {
        *self.advert.lock().unwrap_or_else(|p| p.into_inner()) = Some(source);
    }

    /// Ask the peer at the other end of `conn` for its advert.
    pub async fn request_advert(
        &self,
        conn: &quinn::Connection,
    ) -> Result<crate::p2p::cluster::NodeAdvert, TrainError> {
        match mesh_request(conn, &MeshFrame::AdvertRequest).await? {
            MeshFrame::Advert(advert) => Ok(*advert),
            MeshFrame::Error { message } => Err(TrainError::other(message)),
            other => Err(TrainError::other(format!(
                "unexpected advert response: {}",
                other.kind()
            ))),
        }
    }

    /// This node's advert for `asker`: what the source builds, plus every
    /// other connected peer this node can name an address and key for, and
    /// the other nodes' signed adverts it verified (gossip of adverts), to
    /// be verified again by the asker.
    ///
    /// Only a member sees it: a peer this node's registry trusts at
    /// [`ADVERT_TRUST`] or more, or this machine's own cluster client
    /// ([`AdvertSource::is_local_client`]). Anyone else gets
    /// [`NodeAdvert::withheld`](crate::p2p::cluster::NodeAdvert::withheld):
    /// this node's peer id and public keys, which the asker pinned to dial it
    /// and which `blut cluster join` needs, and nothing about its host, capacity,
    /// profile, load or peers.
    async fn advert_for(&self, asker: &PeerId) -> Result<crate::p2p::cluster::NodeAdvert, String> {
        let source = self
            .advert
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
            .ok_or_else(|| "this node does not advertise (not a `blut p2p node`)".to_string())?;
        let member = self
            .peer_trust(asker)
            .await
            .is_some_and(|t| t.level() >= ADVERT_TRUST.level())
            || {
                let (source, asker) = (source.clone(), asker.clone());
                tokio::task::spawn_blocking(move || source.is_local_client(&asker))
                    .await
                    .unwrap_or(false)
            };
        if !member {
            return Ok(crate::p2p::cluster::NodeAdvert::withheld(&self.keypair));
        }
        let mut advert = tokio::task::spawn_blocking(move || source.advert())
            .await
            .map_err(|e| format!("build advert: {e}"))?;
        let mut peers = Vec::new();
        for view in self.mesh_view().await {
            if !view.connected || &view.id == asker {
                continue;
            }
            let (Some(addr), Some(key)) = (view.addr, self.peer_pubkey(&view.id).await) else {
                continue;
            };
            if dialable(&addr) {
                peers.push(crate::p2p::cluster::AdvertPeer::new(&key, addr));
            }
        }
        advert.peers = peers;
        advert.relayed = self.relayable(Some(asker));
        Ok(advert)
    }

    /// Remember a seed peer: it is dialed (and redialed after a drop) by the
    /// gossip loop, and advertised once connected.
    pub async fn add_seed(&self, addr: SocketAddr, pubkey: [u8; 32]) -> Result<PeerId, TrainError> {
        let key = VerifyingKey::from_bytes(&pubkey)
            .map_err(|e| TrainError::other(format!("seed pubkey: {e}")))?;
        let id = PeerId::from_pubkey(&key);
        if id == self.node_id {
            return Err(TrainError::other("a node cannot seed itself"));
        }
        let mut book = self.addr_book.write().await;
        let entry = book.entry(id.clone()).or_insert(BookEntry {
            pubkey: key,
            addr,
            source: PeerSource::Seed,
            confirmed: false,
            self_advertised: false,
            failures: 0,
            next_dial: None,
        });
        entry.source = PeerSource::Seed;
        entry.addr = addr;
        Ok(id)
    }

    /// Forward one lifecycle status event to a connected initiator (D5), tagged
    /// with this node's short id. The initiator ingests it into its status hub.
    pub async fn forward_status(
        &self,
        conn: &quinn::Connection,
        event: crate::framework::status::StageEvent,
    ) -> Result<(), TrainError> {
        let frame = MeshFrame::Status {
            host: self.node_id.short(),
            event: Box::new(event),
        };
        match mesh_request(conn, &frame).await? {
            MeshFrame::Ack => Ok(()),
            MeshFrame::Error { message } => Err(TrainError::other(message)),
            other => Err(TrainError::other(format!(
                "unexpected status response: {}",
                other.kind()
            ))),
        }
    }

    /// Dial a seed/peer node and return the connection to dispatch over. The
    /// mutual-TLS handshake (A1) binds the peer's identity; `server_pubkey`
    /// pins the peer we intend to reach. The node then serves the mesh
    /// protocol on the new connection too (so the peer can fetch objects and
    /// gossip back over it), and, if gossip runs, pushes its view.
    pub async fn connect_to(
        &self,
        addr: SocketAddr,
        server_pubkey: [u8; 32],
    ) -> Result<quinn::Connection, TrainError> {
        let key = VerifyingKey::from_bytes(&server_pubkey)
            .map_err(|e| TrainError::other(format!("peer pubkey: {e}")))?;
        let id = PeerId::from_pubkey(&key);
        if id == self.node_id {
            return Err(TrainError::other("refusing to dial this node's own key"));
        }
        // Mark the dial in flight so the gossip loop does not dial the same
        // peer in parallel (it skips ids in `dialing`). Only the call that
        // inserted the mark removes it.
        let marked = self
            .dialing
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id.clone());
        let dialed = self.dial(addr, id.clone(), key, server_pubkey).await;
        if marked {
            self.dialing
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .remove(&id);
        }
        dialed
    }

    async fn dial(
        &self,
        addr: SocketAddr,
        id: PeerId,
        key: VerifyingKey,
        server_pubkey: [u8; 32],
    ) -> Result<quinn::Connection, TrainError> {
        let client = P2pClient::with_coordinator_pin(self.keypair.clone(), server_pubkey);
        let (conn, _peer_id) = client.connect(addr).await?;
        {
            let mut book = self.addr_book.write().await;
            let entry = book.entry(id.clone()).or_insert(BookEntry {
                pubkey: key,
                addr,
                source: PeerSource::Dialed,
                confirmed: false,
                self_advertised: false,
                failures: 0,
                next_dial: None,
            });
            entry.addr = addr;
            entry.confirmed = true;
            entry.failures = 0;
            entry.next_dial = None;
        }
        self.adopt_connection(id, conn.clone()).await;
        Ok(conn)
    }

    /// Track a live connection, serve the mesh protocol on it, and push gossip
    /// to it if gossip runs.
    async fn adopt_connection(&self, peer: PeerId, conn: quinn::Connection) {
        self.connections
            .write()
            .await
            .insert(peer.clone(), conn.clone());
        let Some(node) = self.me.upgrade() else {
            return;
        };
        let serve = node.clone();
        let (p, c) = (peer.clone(), conn.clone());
        tokio::spawn(async move { serve.serve_connection(p, c).await });
        if self.keys.presents() {
            let (n, p, c) = (node.clone(), peer.clone(), conn.clone());
            tokio::spawn(async move { n.present_key_rotation_to(&p, &c).await });
        }
        if self.gossip_running() {
            tokio::spawn(async move {
                node.push_gossip(&peer, &conn).await;
                // Only a member is sent adverts; build this node's own
                // only for one.
                if node.is_member(&peer).await {
                    let own = node.signed_own_advert().await;
                    node.push_adverts(&peer, &conn, own).await;
                }
            });
        }
    }

    /// Dispatch a task to a connected peer and await its result (the `scheduler`
    /// capability). Refused if this node isn't a scheduler.
    pub async fn dispatch(
        &self,
        conn: &quinn::Connection,
        task: TaskManifest,
    ) -> Result<TaskResult, TrainError> {
        if !self.caps.scheduler {
            return Err(TrainError::other(
                "node lacks the scheduler capability (dispatch refused)",
            ));
        }
        match mesh_request(conn, &MeshFrame::Task(Box::new(task))).await? {
            MeshFrame::Result(r) => Ok(*r),
            MeshFrame::Error { message } => Err(TrainError::other(message)),
            other => Err(TrainError::other(format!(
                "unexpected dispatch response: {}",
                other.kind()
            ))),
        }
    }

    /// Liveness probe to a connected peer.
    pub async fn ping(&self, conn: &quinn::Connection, nonce: u64) -> Result<(), TrainError> {
        match mesh_request(conn, &MeshFrame::Ping { nonce }).await? {
            MeshFrame::Pong { nonce: got } if got == nonce => Ok(()),
            MeshFrame::Pong { nonce: got } => Err(TrainError::other(format!(
                "pong nonce mismatch: sent {nonce}, got {got}"
            ))),
            other => Err(TrainError::other(format!(
                "unexpected ping response: {}",
                other.kind()
            ))),
        }
    }
}

#[cfg(test)]
mod tests;
