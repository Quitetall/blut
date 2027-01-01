// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cluster membership over the `p2p node` mesh: `blut cluster join`, `blut cluster leave`
//! and `blut cluster status` (PARTICIPATION.md P9, ADR 0079).
//!
//! **A cluster** is the mesh reachable from one seed node. `blut cluster join` takes
//! that node's address and key fingerprint, `ADDR@PUBKEY`, where `PUBKEY` is
//! the `pubkey` line `blut p2p keys show` prints there (or its first 64 hex
//! characters, the Ed25519 key). The key pins the seed's TLS identity, so the
//! token names one node and nothing else can answer for it. It is not a
//! secret: it holds only public keys.
//!
//! **Membership** is one file, `<data_dir>/p2p/cluster.json`
//! ([`Membership`]): the seed, when this machine joined, and what joining
//! changed in the peer registry, so `blut cluster leave` can undo exactly that.
//! `blut p2p node --cluster` reads it, so nobody edits a peer list by hand.
//!
//! **Adverts.** Every `p2p node` answers an `AdvertRequest` with a
//! [`NodeAdvert`]: its node identity, capacity, participation profiles and
//! the one in force, calibrated speed, load, and the peers it is connected
//! to. Only a member sees it: a peer the node's registry trusts at
//! [`ADVERT_TRUST`](crate::p2p::node::ADVERT_TRUST) or more, or this
//! machine's own cluster client. Anyone else gets
//! [`NodeAdvert::withheld`]: the node's peer id and public keys only.
//! Adverts describe; they grant nothing. A node's profiles and caps are
//! set in its own `broker.toml` (P4), and no advert can change them.
//!
//! **Gossip of adverts** ([`crate::p2p::advert_gossip`]). Members also push
//! each other their signed adverts and relay the ones they verified, and a
//! member's advert carries them ([`NodeAdvert::relayed`]). [`status`]
//! verifies them again and lists the nodes it learns only that way as
//! `indirect` ([`merge_gossiped`]).

use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

use ed25519_dalek::VerifyingKey;
use serde::{Deserialize, Serialize};

use crate::broker::cluster_place::{NodeView, ProfileCaps};
use crate::error::TrainError;
use crate::p2p::peer::PeerId;

/// Schema of `cluster.json`.
pub const MEMBERSHIP_SCHEMA: &str = "blut.cluster/v1";

/// The file name of the membership record under `<data_dir>/p2p/`.
pub const MEMBERSHIP_FILE: &str = "cluster.json";

/// The key file `blut cluster join` and `blut cluster status` dial with, under
/// `<data_dir>/p2p/`. It is not the node's identity: a status query must not
/// take over the connection the node's own worker holds to the same peer.
pub const CLIENT_KEY_FILE: &str = "cluster-client.key";

/// What a node says about itself (PARTICIPATION.md P9). Every field has a
/// default, so a newer node's advert still reads here.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct NodeAdvert {
    /// The node identity history and estimates use (`blut node show`).
    pub node: String,
    /// The mesh peer id (hex).
    pub peer_id: String,
    /// The `pubkey` line: Ed25519 ‖ X25519, 128 hex.
    pub pubkey: String,
    /// Host name.
    pub host: String,
    /// The code identity the node runs (stages move only between equal ones).
    pub code: String,
    /// Whether it runs dispatched stages.
    pub worker: bool,
    pub capacity: NodeCapacity,
    /// The participation profiles its `broker.toml` configures.
    pub profiles: Vec<String>,
    /// The profile in force now, when `[presence]` is configured.
    pub profile: Option<String>,
    /// The caps of the profile in force, for placement (PT-PLACE): what
    /// that profile lets BLUT use there. Empty when nothing is capped, and
    /// from nodes that predate it.
    #[serde(skip_serializing_if = "ProfileCaps::is_empty")]
    pub caps: ProfileCaps,
    /// Calibrated relative CPU speed (`blut node calibrate`).
    pub speed: Option<f64>,
    pub load: NodeLoad,
    /// The peers it is connected to and can name an address for.
    pub peers: Vec<AdvertPeer>,
    /// The node withheld everything but its identity: the asker is not a
    /// peer it trusts ([`crate::p2p::node::ADVERT_TRUST`]).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub withheld: bool,
    /// Other nodes' signed adverts this node verified and relays (gossip of
    /// adverts, [`crate::p2p::advert_gossip`]). Only in a direct answer to a
    /// member; never inside a signed advert. The asker verifies each again.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub relayed: Vec<crate::p2p::advert_gossip::SignedAdvert>,
}

impl NodeAdvert {
    /// What a node tells a peer it does not trust: its peer id and its
    /// `pubkey` line (Ed25519 ‖ X25519 public keys; the asker pinned the first
    /// to dial it, and `blut cluster join` needs the second). No host, code,
    /// capacity, profile, speed, load or peers.
    pub fn withheld(keypair: &crate::p2p::crypto::KeyPair) -> Self {
        Self {
            peer_id: PeerId::from_pubkey(&keypair.verifying).to_string(),
            pubkey: pubkey_line(keypair),
            withheld: true,
            ..Self::default()
        }
    }
}

/// The `pubkey` line of `keypair`: Ed25519 ‖ X25519 public keys, 128 hex,
/// as `blut p2p keys show` prints it.
pub fn pubkey_line(keypair: &crate::p2p::crypto::KeyPair) -> String {
    let mut pubkey = [0u8; 64];
    pubkey[..32].copy_from_slice(keypair.verifying.as_bytes());
    pubkey[32..].copy_from_slice(keypair.x25519_public.as_bytes());
    faster_hex::hex_string(&pubkey)
}

impl NodeAdvert {
    /// This node as cluster placement sees it (`broker::cluster_place`):
    /// identity, capacity, the profile in force and its caps, speed and
    /// load. A node that runs no stages has no task slots.
    pub(crate) fn node_view(&self) -> NodeView {
        let id = if self.node.is_empty() {
            self.peer_id.clone()
        } else {
            self.node.clone()
        };
        let mut view = NodeView::new(id);
        let short: String = self.peer_id.chars().take(12).collect();
        view.label = match (self.host.is_empty(), short.is_empty()) {
            (false, false) => format!("{} ({short})", self.host),
            (false, true) => self.host.clone(),
            _ => view.id.clone(),
        };
        view.speed = self.speed;
        view.cpus = self.capacity.cpus;
        view.ram_bytes = self.capacity.ram_bytes;
        view.gpus = self.capacity.gpus;
        view.profile = self.profile.clone();
        view.caps = self.caps.clone();
        view.running = self.load.tasks_running;
        view.max_tasks = Some(if self.worker {
            self.capacity.max_tasks
        } else {
            0
        });
        view.load1 = Some(self.load.load1);
        view
    }
}

/// What a node has.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct NodeCapacity {
    pub cpus: u32,
    pub ram_bytes: u64,
    pub gpus: u32,
    /// Stages its worker runs at once.
    pub max_tasks: u32,
}

impl NodeCapacity {
    pub fn new(cpus: u32, ram_bytes: u64, gpus: u32, max_tasks: u32) -> Self {
        Self {
            cpus,
            ram_bytes,
            gpus,
            max_tasks,
        }
    }
}

/// How busy a node is now.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct NodeLoad {
    /// One-minute load average.
    pub load1: f64,
    pub ram_available_bytes: u64,
    /// Dispatched stages running now.
    pub tasks_running: u32,
}

impl NodeLoad {
    pub fn new(load1: f64, ram_available_bytes: u64, tasks_running: u32) -> Self {
        Self {
            load1,
            ram_available_bytes,
            tasks_running,
        }
    }
}

/// A peer named in an advert: where to dial it and the key to pin.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvertPeer {
    pub peer_id: String,
    pub addr: SocketAddr,
    /// Ed25519 key, 64 hex.
    pub key: String,
}

impl AdvertPeer {
    pub fn new(key: &VerifyingKey, addr: SocketAddr) -> Self {
        Self {
            peer_id: PeerId::from_pubkey(key).to_string(),
            addr,
            key: faster_hex::hex_string(key.as_bytes()),
        }
    }

    /// The key to pin when dialing it.
    pub fn key_bytes(&self) -> Result<[u8; 32], TrainError> {
        ed25519_hex(&self.key)
    }
}

/// `<cluster>` as `blut cluster join` takes it: the seed's address and key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterToken {
    /// `host:port` as given (a name or an IP literal).
    pub addr: String,
    /// The seed's Ed25519 key.
    pub key: [u8; 32],
    /// The X25519 half, when the whole `pubkey` line was given.
    pub x25519: Option<[u8; 32]>,
}

impl ClusterToken {
    /// Parse `ADDR@PUBKEY`; `PUBKEY` is 64 hex (Ed25519) or the 128-hex
    /// `pubkey` line.
    pub fn parse(spec: &str) -> Result<Self, TrainError> {
        let spec = spec.trim();
        let (addr, hex) = spec.rsplit_once('@').ok_or_else(|| {
            TrainError::other(format!(
                "cluster must be ADDR@PUBKEY (the seed's host:port and the `pubkey` line of \
                 `blut p2p keys show` there), got '{spec}'"
            ))
        })?;
        if addr.is_empty() || !addr.contains(':') {
            return Err(TrainError::other(format!(
                "cluster address '{addr}' needs a host and a port (host:port)"
            )));
        }
        let hex = hex.trim();
        if hex.len() != 64 && hex.len() != 128 {
            return Err(TrainError::other(format!(
                "cluster key must be 64 or 128 hex characters (the `pubkey` line of \
                 `blut p2p keys show` on the seed); got {}",
                hex.len()
            )));
        }
        let key = ed25519_hex(&hex[..64])?;
        let x25519 = if hex.len() == 128 {
            let mut x = [0u8; 32];
            faster_hex::hex_decode(&hex.as_bytes()[64..], &mut x)
                .map_err(|e| TrainError::other(format!("cluster key hex: {e}")))?;
            Some(x)
        } else {
            None
        };
        Ok(Self {
            addr: addr.to_string(),
            key,
            x25519,
        })
    }

    /// The seed's peer id.
    pub fn peer_id(&self) -> Result<PeerId, TrainError> {
        Ok(PeerId::from_pubkey(&verifying(&self.key)?))
    }

    /// `ADDR@KEY` with the Ed25519 key alone, the form `--seed` takes.
    pub fn seed_spec(&self, addr: SocketAddr) -> String {
        format!("{addr}@{}", faster_hex::hex_string(&self.key))
    }
}

/// What joining did to this machine's peer registry, so leaving undoes
/// exactly that.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "change")]
pub enum RegistryChange {
    /// The seed was not in the registry; joining added it.
    Added,
    /// The seed was there with lower trust; joining raised it from this.
    Raised { from: crate::p2p::trust::TrustLevel },
    /// The seed already had this trust or more.
    Unchanged,
}

/// `cluster.json`: this machine's membership.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Membership {
    pub schema: String,
    /// The seed as `--seed` takes it (resolved address @ Ed25519 key).
    pub seed: String,
    /// The seed's `pubkey` line, when known (128 hex).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_pubkey: Option<String>,
    pub seed_peer_id: String,
    /// The seed's node identity, from its advert.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_node: Option<String>,
    /// This machine's node identity when it joined.
    pub node: String,
    /// This machine's mesh peer id.
    pub peer_id: String,
    /// This machine's Ed25519 key (64 hex), so `blut cluster status` can ask
    /// its own worker. Absent in a record from before it was kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pubkey: Option<String>,
    /// The address its mesh worker listens on.
    pub listen: String,
    /// When it joined (RFC 3339).
    pub joined_at: String,
    pub registry: RegistryChange,
}

impl Membership {
    /// The seed's address and Ed25519 key.
    pub fn seed_parts(&self) -> Result<(SocketAddr, [u8; 32]), TrainError> {
        let (addr, key) = self
            .seed
            .rsplit_once('@')
            .ok_or_else(|| TrainError::other(format!("membership seed '{}'", self.seed)))?;
        let addr = addr
            .parse()
            .map_err(|e| TrainError::other(format!("membership seed address '{addr}': {e}")))?;
        Ok((addr, ed25519_hex(key)?))
    }

    /// Where to ask this machine's own mesh worker: its listen address (an
    /// unspecified one, such as `0.0.0.0`, as loopback) and Ed25519 key.
    /// `None` for a record without the key or a listen address that does
    /// not parse.
    pub fn local_parts(&self) -> Option<(SocketAddr, [u8; 32])> {
        let key = ed25519_hex(self.pubkey.as_deref()?).ok()?;
        let mut addr: SocketAddr = self.listen.parse().ok()?;
        if addr.ip().is_unspecified() {
            addr.set_ip(match addr {
                SocketAddr::V4(_) => std::net::Ipv4Addr::LOCALHOST.into(),
                SocketAddr::V6(_) => std::net::Ipv6Addr::LOCALHOST.into(),
            });
        }
        Some((addr, key))
    }

    /// The seed's Ed25519 key, 64 hex: the submitter a joined worker
    /// accepts stages from.
    pub fn seed_key_hex(&self) -> &str {
        self.seed.rsplit_once('@').map_or("", |(_, key)| key)
    }
}

/// Give the seed `level` trust in `reg` (registering it from `info` if it
/// is not there), never lowering a trust it already has. Returns what
/// changed, for [`untrust_seed`].
pub fn trust_seed(
    reg: &mut crate::p2p::registry::PeerRegistry,
    info: crate::p2p::peer::PeerInfo,
    level: crate::p2p::trust::TrustLevel,
) -> RegistryChange {
    let id = info.id.clone();
    match reg.get(&id).map(|p| p.trust) {
        None => {
            let mut info = info;
            info.trust = level;
            reg.upsert(info);
            RegistryChange::Added
        }
        Some(have) if have.level() < level.level() => {
            reg.set_trust(&id, level);
            RegistryChange::Raised { from: have }
        }
        Some(_) => RegistryChange::Unchanged,
    }
}

/// Undo [`trust_seed`]: remove a seed joining added, or put back the trust it
/// raised. A trust the operator changed since joining is left alone.
pub fn untrust_seed(
    reg: &mut crate::p2p::registry::PeerRegistry,
    id: &PeerId,
    change: &RegistryChange,
    joined_with: crate::p2p::trust::TrustLevel,
) -> bool {
    let now = reg.get(id).map(|p| p.trust);
    match change {
        RegistryChange::Added if now == Some(joined_with) => reg.remove(id),
        RegistryChange::Raised { from } if now == Some(joined_with) => reg.set_trust(id, *from),
        _ => false,
    }
}

/// The trust `blut cluster join` gives the seed: registered, so this machine may
/// send it public and internal data (never restricted, ADR 0079).
pub const SEED_TRUST: crate::p2p::trust::TrustLevel = crate::p2p::trust::TrustLevel::Registered;

/// `<data_dir>/p2p/cluster.json`.
pub fn membership_path(data_dir: &Path) -> PathBuf {
    data_dir.join("p2p").join(MEMBERSHIP_FILE)
}

/// The membership recorded under `data_dir`, if this machine joined a
/// cluster.
pub fn read_membership(data_dir: &Path) -> Result<Option<Membership>, TrainError> {
    let path = membership_path(data_dir);
    let body = match std::fs::read(&path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(TrainError::Io { path, source }),
    };
    let m: Membership = serde_json::from_slice(&body)
        .map_err(|e| TrainError::other(format!("corrupt {}: {e}", path.display())))?;
    if m.schema != MEMBERSHIP_SCHEMA {
        return Err(TrainError::other(format!(
            "{} has schema '{}', this build reads '{MEMBERSHIP_SCHEMA}'",
            path.display(),
            m.schema
        )));
    }
    Ok(Some(m))
}

/// Write the membership atomically (temp file, then rename).
pub fn write_membership(data_dir: &Path, m: &Membership) -> Result<(), TrainError> {
    let path = membership_path(data_dir);
    let dir = path.parent().expect("membership path has a parent");
    std::fs::create_dir_all(dir).map_err(|source| TrainError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let body = serde_json::to_vec_pretty(m)
        .map_err(|e| TrainError::other(format!("encode membership: {e}")))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, body).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    std::fs::rename(&tmp, &path).map_err(|source| TrainError::Io { path, source })
}

/// Remove the membership; `false` when there was none.
pub fn remove_membership(data_dir: &Path) -> Result<bool, TrainError> {
    let path = membership_path(data_dir);
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// The participation profiles `cfg` configures: `present`, `away`,
/// `background` (P16) and the named profiles its triggers and modes select
/// (PT-GAME) with `[presence]`, none without.
pub fn profile_names(cfg: &crate::config::broker::BrokerConfig) -> Vec<String> {
    if cfg.presence.is_enabled() {
        cfg.presence
            .profiles()
            .map(|(name, _)| name.to_string())
            .collect()
    } else {
        Vec::new()
    }
}

/// Builds this machine's advert for a running `p2p node`. Capacity is
/// probed once at start; profile, speed and load are read at each request.
pub struct LocalAdvert {
    peer_id: String,
    pubkey: String,
    capacity: NodeCapacity,
    worker: Option<std::sync::Arc<crate::p2p::mesh_exec::MeshStageWorker>>,
    runs_stages: bool,
    client_key: Option<PathBuf>,
}

impl LocalAdvert {
    /// Treat the key at `path` (this machine's [`CLIENT_KEY_FILE`]) as this
    /// machine's own cluster client: it sees the full advert. The file is
    /// read at each request, so a key `blut cluster join` creates later counts.
    pub fn with_client_key(mut self, path: PathBuf) -> Self {
        self.client_key = Some(path);
        self
    }

    /// Probe this machine. `worker` is the node's stage worker, if any;
    /// `runs_stages` says whether it accepts any submitter.
    pub fn probe(
        keypair: &crate::p2p::crypto::KeyPair,
        worker: Option<std::sync::Arc<crate::p2p::mesh_exec::MeshStageWorker>>,
        runs_stages: bool,
    ) -> Self {
        let snapshot = crate::broker::probe::ResourceSnapshot::probe();
        let cpus = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
        let max_tasks = worker.as_ref().map_or(0, |w| w.task_load().1);
        Self {
            peer_id: PeerId::from_pubkey(&keypair.verifying).to_string(),
            pubkey: pubkey_line(keypair),
            capacity: NodeCapacity::new(
                cpus,
                gib_to_bytes(snapshot.mem_total_gb),
                snapshot.gpu_count(),
                max_tasks,
            ),
            worker,
            runs_stages,
            client_key: None,
        }
    }
}

impl crate::p2p::node::AdvertSource for LocalAdvert {
    fn advert(&self) -> NodeAdvert {
        let node = crate::broker::node_identity::local_id().unwrap_or_default();
        let speed = crate::broker::history::read_speeds()
            .ok()
            .and_then(|speeds| speeds.get(&node).map(|s| s.speed));
        let (profiles, profile, caps) = match crate::config::broker::load() {
            Ok(cfg) => {
                let (profile, caps) = crate::paths::locate_admission_state_dir()
                    .ok()
                    .map(|dir| {
                        crate::broker::cluster_place::local_profile_caps(
                            &cfg,
                            &dir,
                            self.capacity.cpus,
                        )
                    })
                    .unwrap_or_default();
                (profile_names(&cfg), profile, caps)
            }
            Err(e) => {
                tracing::warn!("advert: broker.toml: {e}");
                (Vec::new(), None, ProfileCaps::default())
            }
        };
        let running = self.worker.as_ref().map_or(0, |w| w.task_load().0);
        NodeAdvert {
            node,
            peer_id: self.peer_id.clone(),
            pubkey: self.pubkey.clone(),
            host: crate::host_identity::hostname(),
            code: crate::framework::code_identity::current().to_string(),
            worker: self.runs_stages,
            capacity: self.capacity.clone(),
            profiles,
            profile,
            caps,
            speed,
            load: NodeLoad::new(load1(), mem_available_bytes(), running),
            peers: Vec::new(),
            withheld: false,
            relayed: Vec::new(),
        }
    }

    fn is_local_client(&self, peer: &PeerId) -> bool {
        let Some(path) = &self.client_key else {
            return false;
        };
        let Ok(bytes) = std::fs::read(path) else {
            return false;
        };
        let Ok(bytes) = <[u8; 64]>::try_from(bytes.as_slice()) else {
            return false;
        };
        let key = crate::p2p::crypto::KeyPair::from_bytes(&bytes);
        PeerId::from_pubkey(&key.verifying) == *peer
    }
}

fn gib_to_bytes(gib: f64) -> u64 {
    (gib * (1u64 << 30) as f64) as u64
}

/// `MemAvailable`, through the broker's probe (the one place BLUT reads
/// host state, ADR 0046); 0 where it cannot be read. Not the full snapshot,
/// which also asks the GPU tools, too slow for every request.
fn mem_available_bytes() -> u64 {
    match crate::broker::probe::mem_available_gib() {
        crate::broker::rules::Reading::Value(gib) => gib_to_bytes(gib),
        _ => 0,
    }
}

/// The one-minute load average, through the broker's probe; 0 where it
/// cannot be read.
fn load1() -> f64 {
    match crate::broker::probe::load1() {
        crate::broker::rules::Reading::Value(load) => load,
        _ => 0.0,
    }
}

/// One row of `blut cluster status`.
#[derive(Clone, Debug, Serialize)]
pub struct StatusRow {
    pub peer_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub addr: Option<SocketAddr>,
    /// Whether this is the seed the membership names.
    pub seed: bool,
    /// Whether it is this machine's own node.
    pub local: bool,
    /// Its advert, or `None` with `error` when it did not answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub advert: Option<NodeAdvert>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// The advert came by gossip, relayed by `via`, not from the node
    /// itself: it was not asked directly, or did not answer, or withheld
    /// its details from this machine.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub indirect: bool,
    /// The node that relayed an indirect advert (short peer id).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub via: Option<String>,
    /// Seconds since the node signed an indirect advert.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub age_secs: Option<u64>,
}

impl StatusRow {
    fn direct(peer_id: String, addr: SocketAddr, seed: bool, local: bool) -> Self {
        Self {
            peer_id,
            addr: Some(addr),
            seed,
            local,
            advert: None,
            error: None,
            indirect: false,
            via: None,
            age_secs: None,
        }
    }

    /// Whether the node answered with its full advert itself.
    fn answered_in_full(&self) -> bool {
        !self.indirect && self.advert.as_ref().is_some_and(|a| !a.withheld)
    }
}

/// Ask the seed, then every peer it names, for their adverts, through
/// `client` (a node dialing with the cluster client key). `me` is this
/// machine's own mesh peer id (hex), marked `local`; `local`, when given, is
/// where this machine's own mesh worker listens and its Ed25519 key, asked
/// too, because a seed that does not trust this machine names no peers
/// ([`NodeAdvert::withheld`]). Each dial and request is bounded by `timeout`.
///
/// The adverts each node relays (gossip, [`crate::p2p::advert_gossip`]) are
/// verified here again, their keys checked with `check_key` (this machine's
/// [`rotation::check_key`](crate::p2p::rotation::check_key)), and fill in the
/// rest ([`merge_gossiped`]): a node no one asked becomes an `indirect` row,
/// and so does one that did not answer or withheld its details. Rows are the
/// seed first, then by peer id.
pub async fn status(
    client: &crate::p2p::node::MeshNode,
    seed_addr: SocketAddr,
    seed_key: [u8; 32],
    me: &str,
    local: Option<(SocketAddr, [u8; 32])>,
    timeout: std::time::Duration,
    check_key: &KeyChecker<'_>,
) -> Result<Vec<StatusRow>, TrainError> {
    let seed_id = PeerId::from_pubkey(&verifying(&seed_key)?);
    let mut seed_advert = ask(client, seed_addr, seed_key, timeout)
        .await
        .map_err(|e| TrainError::other(format!("seed {seed_addr}: {e}")))?;
    let mut others: Vec<AdvertPeer> = seed_advert
        .peers
        .iter()
        .filter(|p| p.peer_id != seed_id.to_string() && p.peer_id != client.node_id().to_string())
        .cloned()
        .collect();
    if let Some((addr, key)) = local {
        let mine = AdvertPeer::new(&verifying(&key)?, addr);
        if mine.peer_id != seed_id.to_string() && others.iter().all(|p| p.peer_id != mine.peer_id) {
            others.push(mine);
        }
    }
    others.sort_by(|a, b| a.peer_id.cmp(&b.peer_id));
    others.dedup_by(|a, b| a.peer_id == b.peer_id);
    let mut pinned: HashMap<String, [u8; 32]> = HashMap::new();
    pinned.insert(seed_id.to_string(), seed_key);
    let mut relayed = vec![(
        seed_id.to_string(),
        std::mem::take(&mut seed_advert.relayed),
    )];
    let mut seed_row = StatusRow::direct(
        seed_id.to_string(),
        seed_addr,
        true,
        seed_id.to_string() == me,
    );
    seed_row.advert = Some(seed_advert);
    let mut rows = vec![seed_row];
    let asks = others.iter().map(|peer| async move {
        let answer = match peer.key_bytes() {
            Ok(key) => ask(client, peer.addr, key, timeout).await,
            Err(e) => Err(e.to_string()),
        };
        (peer, answer)
    });
    for (peer, answer) in futures::future::join_all(asks).await {
        if let Ok(key) = peer.key_bytes() {
            pinned.entry(peer.peer_id.clone()).or_insert(key);
        }
        let mut row = StatusRow::direct(peer.peer_id.clone(), peer.addr, false, peer.peer_id == me);
        match answer {
            Ok(mut advert) => {
                // `ask` checked that it answered as the key dialed: its
                // peer id names the relayer, not the seed's word for it.
                relayed.push((advert.peer_id.clone(), std::mem::take(&mut advert.relayed)));
                row.advert = Some(advert);
            }
            Err(e) => row.error = Some(e),
        }
        rows.push(row);
    }
    merge_gossiped(
        &mut rows,
        relayed,
        &pinned,
        &client.node_id().to_string(),
        me,
        jiff::Timestamp::now().as_second(),
        check_key,
    );
    Ok(rows)
}

/// What this machine makes of node identity `node` claimed by key `peer` (as
/// adverts name them): [`rotation::check_key`](crate::p2p::rotation::check_key)
/// over this machine's peer registry and node bindings. [`merge_gossiped`]
/// drops a gossiped advert whose claim it refuses.
pub type KeyChecker<'a> = dyn Fn(&str, &str) -> crate::p2p::rotation::KeyCheck + Sync + 'a;

/// Add to `rows` what the nodes relayed, at `now`: `relayed` pairs each
/// relaying node (short peer id) with the signed adverts it sent.
///
/// Every advert is verified again here ([`SignedAdvert::verify`]); one that
/// fails is dropped. Of several adverts of one node, the newest generation
/// counts. A node that answered with its full advert keeps its own answer.
/// Otherwise the gossiped advert fills its row (if it has one, only when the
/// advert is signed by the key this machine dialed it with) or adds an
/// `indirect` row. `skip` (the cluster client's own id) gets no row.
///
/// A gossiped advert can never take another node's identity: one whose key
/// `check_key` refuses for the node it names (a retired key, or one the
/// node is not bound to here), or whose node identity is claimed by a node
/// that answered itself or by another gossiped advert, is dropped.
///
/// [`SignedAdvert::verify`]: crate::p2p::advert_gossip::SignedAdvert::verify
pub fn merge_gossiped(
    rows: &mut Vec<StatusRow>,
    relayed: Vec<(String, Vec<crate::p2p::advert_gossip::SignedAdvert>)>,
    pinned: &HashMap<String, [u8; 32]>,
    skip: &str,
    me: &str,
    now: i64,
    check_key: &KeyChecker<'_>,
) {
    use crate::p2p::advert_gossip::VerifiedAdvert;
    let mut best: HashMap<String, (VerifiedAdvert, String)> = HashMap::new();
    for (via, adverts) in relayed {
        for signed in adverts
            .into_iter()
            .take(crate::p2p::advert_gossip::MAX_ADVERTS_PER_MESSAGE)
        {
            let verified = match signed.verify(now) {
                Ok(v) => v,
                Err(e) => {
                    tracing::debug!("cluster status: an advert relayed by {via}: {e}");
                    continue;
                }
            };
            let id = verified.peer.to_string();
            if id == skip || id == via {
                continue;
            }
            if check_key(&verified.advert.node, &id).refused() {
                tracing::warn!(
                    "cluster status: dropped the gossiped advert of {id}: this machine refuses \
                     its key for node '{}'",
                    crate::p2p::peer_text::escape(&verified.advert.node)
                );
                continue;
            }
            match best.get(&id) {
                Some((held, _)) if held.generation >= verified.generation => {}
                _ => {
                    best.insert(id, (verified, via.clone()));
                }
            }
        }
    }
    // Who answered in full, and the node identity each claims.
    let answered: HashMap<&str, &str> = rows
        .iter()
        .filter(|r| r.answered_in_full())
        .filter_map(|r| {
            let node = r.advert.as_ref()?.node.as_str();
            (!node.is_empty()).then_some((node, r.peer_id.as_str()))
        })
        .collect();
    best.retain(|id, (v, _)| {
        let row = rows.iter().find(|r| &r.peer_id == id);
        if row.is_some_and(StatusRow::answered_in_full) {
            return false;
        }
        if row.is_some() && pinned.get(id) != Some(&v.key.to_bytes()) {
            tracing::warn!(
                "cluster status: dropped a gossiped advert for {id}: not the key dialed"
            );
            return false;
        }
        true
    });
    let mut claims: HashMap<String, usize> = HashMap::new();
    for (v, _) in best.values() {
        if !v.advert.node.is_empty() {
            *claims.entry(v.advert.node.clone()).or_default() += 1;
        }
    }
    let mut gossiped: Vec<(String, VerifiedAdvert, String)> = best
        .into_iter()
        .filter(|(id, (v, _))| {
            let node = v.advert.node.as_str();
            let taken = !node.is_empty()
                && (answered
                    .get(node)
                    .is_some_and(|holder| *holder != id.as_str())
                    || claims.get(node).copied().unwrap_or(0) > 1);
            if taken {
                tracing::warn!(
                    "cluster status: dropped the gossiped advert of {id}: node identity \
                     '{node}' is claimed by another peer"
                );
            }
            !taken
        })
        .map(|(id, (v, via))| (id, v, via))
        .collect();
    gossiped.sort_by(|a, b| a.0.cmp(&b.0));
    for (id, verified, via) in gossiped {
        let age = verified.age_secs(now);
        let fill = |row: &mut StatusRow| {
            row.advert = Some(verified.advert.clone());
            row.indirect = true;
            row.via = Some(via.clone());
            row.age_secs = Some(age);
        };
        match rows.iter_mut().find(|r| r.peer_id == id) {
            Some(row) => fill(row),
            None => {
                let mut row = StatusRow {
                    peer_id: id.clone(),
                    addr: None,
                    seed: false,
                    local: id == me,
                    advert: None,
                    error: None,
                    indirect: false,
                    via: None,
                    age_secs: None,
                };
                fill(&mut row);
                rows.push(row);
            }
        }
    }
    let tail = rows.iter().position(|r| !r.seed).unwrap_or(rows.len());
    rows[tail..].sort_by(|a, b| a.peer_id.cmp(&b.peer_id));
}
/// Dial `addr` pinning `key` and ask for its advert, within `timeout`.
pub async fn ask(
    client: &crate::p2p::node::MeshNode,
    addr: SocketAddr,
    key: [u8; 32],
    timeout: std::time::Duration,
) -> Result<NodeAdvert, String> {
    let asked = async {
        let conn = client.connect_to(addr, key).await?;
        let advert = client.request_advert(&conn).await;
        conn.close(0u32.into(), b"advert read");
        advert
    };
    match tokio::time::timeout(timeout, asked).await {
        Ok(Ok(advert)) => {
            let want = PeerId::from_pubkey(&verifying(&key).map_err(|e| e.to_string())?);
            if advert.peer_id != want.to_string() {
                return Err(format!(
                    "answered as {}, not the pinned {want}",
                    advert.peer_id
                ));
            }
            Ok(advert)
        }
        Ok(Err(e)) => Err(e.to_string()),
        Err(_) => Err(format!("no answer within {}s", timeout.as_secs())),
    }
}

/// The `blut cluster status` table.
///
/// Every string a node told about itself (node, host, profile) and every
/// error it answered with is escaped ([`crate::p2p::peer_text::escape`]).
pub fn status_text(rows: &[StatusRow]) -> String {
    use crate::p2p::peer_text::escape;
    let mut out = format!(
        "{:<12} {:<22} {:<22} {:<9} {:>6} {:>6} {:>5} {:>10} {:>6}  {}\n",
        "PEER", "NODE", "HOST", "PROFILE", "SPEED", "LOAD1", "CPUS", "RAM FREE", "TASKS", "ROLE"
    );
    for row in rows {
        let short: String = escape(&row.peer_id).chars().take(12).collect();
        let mut role = Vec::new();
        if row.seed {
            role.push("seed");
        }
        if row.local {
            role.push("this machine");
        }
        match (&row.advert, &row.error) {
            (Some(a), _) if a.withheld => {
                role.push("details withheld: it does not trust this machine's cluster client");
                out.push_str(&format!(
                    "{short:<12} {}  {}\n",
                    row.addr.map_or_else(|| "?".to_string(), |a| a.to_string()),
                    role.join(", "),
                ));
            }
            (Some(a), _) => {
                if !a.worker {
                    role.push("no stages");
                }
                let gossiped;
                if row.indirect {
                    gossiped = format!(
                        "indirect via {}, advert {} old",
                        row.via.as_deref().map_or_else(
                            || "?".to_string(),
                            |v| escape(v).chars().take(12).collect()
                        ),
                        age_text(row.age_secs.unwrap_or(0)),
                    );
                    role.push(&gossiped);
                }
                out.push_str(&format!(
                    "{:<12} {:<22} {:<22} {:<9} {:>6} {:>6.2} {:>5} {:>10} {:>6}  {}\n",
                    short,
                    trunc(&escape(&a.node), 22),
                    trunc(&escape(&a.host), 22),
                    escape(a.profile.as_deref().unwrap_or("-")),
                    a.speed
                        .map_or_else(|| "-".to_string(), |s| format!("{s:.2}")),
                    a.load.load1,
                    a.capacity.cpus,
                    gib(a.load.ram_available_bytes),
                    format!("{}/{}", a.load.tasks_running, a.capacity.max_tasks),
                    role.join(", "),
                ));
            }
            (None, error) => {
                role.push("unreachable");
                out.push_str(&format!(
                    "{short:<12} {}  {}: {}\n",
                    row.addr.map_or_else(|| "?".to_string(), |a| a.to_string()),
                    role.join(", "),
                    escape(error.as_deref().unwrap_or("no answer")),
                ));
            }
        }
    }
    out
}

/// An advert's age: seconds under two minutes, minutes under two hours,
/// then hours.
fn age_text(secs: u64) -> String {
    match secs {
        0..120 => format!("{secs}s"),
        120..7200 => format!("{}m", secs / 60),
        _ => format!("{}h", secs / 3600),
    }
}

fn trunc(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(n - 1).collect();
        t.push('~');
        t
    }
}

fn gib(bytes: u64) -> String {
    format!("{:.1}G", bytes as f64 / (1u64 << 30) as f64)
}

fn verifying(key: &[u8; 32]) -> Result<VerifyingKey, TrainError> {
    VerifyingKey::from_bytes(key)
        .map_err(|e| TrainError::other(format!("invalid Ed25519 key: {e}")))
}

fn ed25519_hex(hex: &str) -> Result<[u8; 32], TrainError> {
    let hex = hex.trim();
    if hex.len() != 64 {
        return Err(TrainError::other(format!(
            "an Ed25519 key is 64 hex characters, got {}",
            hex.len()
        )));
    }
    let mut key = [0u8; 32];
    faster_hex::hex_decode(hex.as_bytes(), &mut key)
        .map_err(|e| TrainError::other(format!("key hex: {e}")))?;
    verifying(&key)?;
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p::crypto::KeyPair;

    fn line(kp: &KeyPair) -> String {
        let mut b = [0u8; 64];
        b[..32].copy_from_slice(kp.verifying.as_bytes());
        b[32..].copy_from_slice(kp.x25519_public.as_bytes());
        faster_hex::hex_string(&b)
    }

    /// With `background` (P16), which `mode = "background"` runs and BLUT
    /// defines when the config does not.
    #[test]
    fn the_advert_names_every_profile_a_trigger_selects() {
        let cfg =
            |text: &str| -> crate::config::broker::BrokerConfig { toml::from_str(text).unwrap() };
        assert!(profile_names(&cfg("")).is_empty());
        assert_eq!(
            profile_names(&cfg("[presence]\ntick_secs = 10\n")),
            ["present", "away", "background"]
        );
        let game = cfg(
            "[presence.profiles.game]\nclasses = [\"batch\"]\ngpu = false\n\
             [[presence.triggers]]\nsource = \"gamemode\"\nprofile = \"game\"\n",
        );
        assert_eq!(
            profile_names(&game),
            ["present", "away", "background", "game"]
        );
    }

    #[test]
    fn a_token_is_an_address_and_a_key() {
        let kp = KeyPair::generate();
        let full = ClusterToken::parse(&format!("10.0.0.2:9320@{}", line(&kp))).unwrap();
        assert_eq!(full.addr, "10.0.0.2:9320");
        assert_eq!(full.key, kp.verifying.to_bytes());
        assert_eq!(full.x25519, Some(kp.x25519_public.to_bytes()));
        let ed = faster_hex::hex_string(kp.verifying.as_bytes());
        let short = ClusterToken::parse(&format!(" box.lan:9320@{ed} ")).unwrap();
        assert_eq!(short.addr, "box.lan:9320");
        assert_eq!(short.x25519, None);
        assert_eq!(short.peer_id().unwrap(), PeerId::from_pubkey(&kp.verifying));
        assert_eq!(
            short.seed_spec("10.0.0.2:9320".parse().unwrap()),
            format!("10.0.0.2:9320@{ed}")
        );
    }

    #[test]
    fn a_bad_token_says_what_is_wrong() {
        let ed = faster_hex::hex_string(KeyPair::generate().verifying.as_bytes());
        for (spec, why) in [
            ("10.0.0.2:9320".to_string(), "ADDR@PUBKEY"),
            (format!("10.0.0.2@{ed}"), "host and a port"),
            ("10.0.0.2:9320@abcd".to_string(), "64 or 128 hex"),
            (format!("10.0.0.2:9320@{}", "zz".repeat(32)), "hex"),
        ] {
            let err = ClusterToken::parse(&spec).unwrap_err().to_string();
            assert!(err.contains(why), "{spec}: {err}");
        }
    }

    #[test]
    fn membership_round_trips_and_is_removed() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_membership(dir.path()).unwrap(), None);
        let kp = KeyPair::generate();
        let m = Membership {
            schema: MEMBERSHIP_SCHEMA.into(),
            seed: format!(
                "127.0.0.1:9320@{}",
                faster_hex::hex_string(kp.verifying.as_bytes())
            ),
            seed_pubkey: Some(line(&kp)),
            seed_peer_id: PeerId::from_pubkey(&kp.verifying).to_string(),
            seed_node: Some("host-00".into()),
            node: "peer-11".into(),
            peer_id: "11".into(),
            pubkey: None,
            listen: "0.0.0.0:9320".into(),
            joined_at: "2026-12-19T00:00:00Z".into(),
            registry: RegistryChange::Raised {
                from: crate::p2p::trust::TrustLevel::Anonymous,
            },
        };
        write_membership(dir.path(), &m).unwrap();
        assert_eq!(read_membership(dir.path()).unwrap(), Some(m.clone()));
        let (addr, key) = m.seed_parts().unwrap();
        assert_eq!(addr, "127.0.0.1:9320".parse().unwrap());
        assert_eq!(key, kp.verifying.to_bytes());
        assert!(remove_membership(dir.path()).unwrap());
        assert!(!remove_membership(dir.path()).unwrap());
        assert_eq!(read_membership(dir.path()).unwrap(), None);
    }

    #[test]
    fn joining_trusts_the_seed_and_leaving_undoes_exactly_that() {
        use crate::p2p::peer::{PeerCapabilities, PeerInfo};
        use crate::p2p::registry::PeerRegistry;
        use crate::p2p::trust::TrustLevel;
        let dir = tempfile::tempdir().unwrap();
        let info = |kp: &KeyPair, trust| {
            PeerInfo::new(
                kp.verifying,
                kp.x25519_public,
                trust,
                PeerCapabilities::default(),
            )
        };
        let (a, b, c) = (
            KeyPair::generate(),
            KeyPair::generate(),
            KeyPair::generate(),
        );
        let id = |kp: &KeyPair| PeerId::from_pubkey(&kp.verifying);
        let mut reg = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
        reg.upsert(info(&b, TrustLevel::Anonymous));
        reg.upsert(info(&c, TrustLevel::Trusted));

        let added = trust_seed(&mut reg, info(&a, TrustLevel::Anonymous), SEED_TRUST);
        let raised = trust_seed(&mut reg, info(&b, TrustLevel::Anonymous), SEED_TRUST);
        let kept = trust_seed(&mut reg, info(&c, TrustLevel::Anonymous), SEED_TRUST);
        assert_eq!(added, RegistryChange::Added);
        assert_eq!(
            raised,
            RegistryChange::Raised {
                from: TrustLevel::Anonymous
            }
        );
        assert_eq!(kept, RegistryChange::Unchanged);
        assert_eq!(reg.get(&id(&a)).unwrap().trust, TrustLevel::Registered);
        assert_eq!(reg.get(&id(&b)).unwrap().trust, TrustLevel::Registered);
        assert_eq!(reg.get(&id(&c)).unwrap().trust, TrustLevel::Trusted);

        assert!(untrust_seed(&mut reg, &id(&a), &added, SEED_TRUST));
        assert!(untrust_seed(&mut reg, &id(&b), &raised, SEED_TRUST));
        assert!(!untrust_seed(&mut reg, &id(&c), &kept, SEED_TRUST));
        assert!(
            reg.get(&id(&a)).is_none(),
            "added by join, removed by leave"
        );
        assert_eq!(reg.get(&id(&b)).unwrap().trust, TrustLevel::Anonymous);
        assert_eq!(reg.get(&id(&c)).unwrap().trust, TrustLevel::Trusted);

        // A trust the operator set after joining is theirs: leave keeps it.
        let again = trust_seed(&mut reg, info(&a, TrustLevel::Anonymous), SEED_TRUST);
        reg.set_trust(&id(&a), TrustLevel::Trusted);
        assert!(!untrust_seed(&mut reg, &id(&a), &again, SEED_TRUST));
        assert_eq!(reg.get(&id(&a)).unwrap().trust, TrustLevel::Trusted);
    }

    #[test]
    fn an_advert_from_a_newer_node_still_reads() {
        let json = serde_json::json!({
            "node": "peer-aa", "peer_id": "aa", "speed": 1.5,
            "load": {"load1": 0.5, "tasks_running": 2, "gpu_busy": true},
            "a_field_from_later": [1, 2],
        });
        let advert: NodeAdvert = serde_json::from_value(json).unwrap();
        assert_eq!(advert.node, "peer-aa");
        assert_eq!(advert.speed, Some(1.5));
        assert_eq!(advert.load.tasks_running, 2);
        assert!(advert.peers.is_empty());
        assert!(advert.caps.is_empty(), "an older node sends no caps");
    }

    #[test]
    fn an_advert_is_a_placement_view_with_its_profile_caps() {
        let json = serde_json::json!({
            "node": "peer-aa", "peer_id": "aabbccddeeff0011", "host": "desk",
            "worker": true,
            "capacity": {"cpus": 16, "ram_bytes": 1u64 << 36, "gpus": 1, "max_tasks": 4},
            "profile": "present",
            "caps": {"classes": ["ci", "batch"], "cpu_cores": 4.0, "gpu": false},
            "speed": 1.5,
            "load": {"load1": 2.0, "tasks_running": 1},
        });
        let advert: NodeAdvert = serde_json::from_value(json).unwrap();
        let view = advert.node_view();
        assert_eq!(view.id, "peer-aa");
        assert_eq!(view.label, "desk (aabbccddeeff)");
        assert_eq!(view.caps.cpu_cores, Some(4.0));
        assert_eq!(view.caps.gpu, Some(false));
        assert_eq!((view.cpus, view.gpus, view.max_tasks), (16, 1, Some(4)));
        assert_eq!((view.running, view.load1), (1, Some(2.0)));
        // Round trip: the caps travel, and an uncapped advert sends none.
        let back: NodeAdvert =
            serde_json::from_str(&serde_json::to_string(&advert).unwrap()).unwrap();
        assert_eq!(back.caps, advert.caps);
        let plain = serde_json::to_value(NodeAdvert::default()).unwrap();
        assert!(plain.get("caps").is_none());
        // A node that runs no stages has no slots.
        let mut idle = advert;
        idle.worker = false;
        assert_eq!(idle.node_view().max_tasks, Some(0));
    }

    #[test]
    fn the_status_table_names_profile_speed_and_load() {
        let advert = NodeAdvert {
            node: "peer-0123456789ab".into(),
            peer_id: "0123456789abcdef".into(),
            host: "desk".into(),
            worker: true,
            capacity: NodeCapacity::new(32, 64 << 30, 1, 16),
            profiles: vec!["present".into(), "away".into()],
            profile: Some("present".into()),
            speed: Some(1.25),
            load: NodeLoad::new(3.5, 8 << 30, 2),
            ..NodeAdvert::default()
        };
        let rows = [
            StatusRow {
                peer_id: advert.peer_id.clone(),
                addr: Some("127.0.0.1:9320".parse().unwrap()),
                seed: true,
                local: false,
                advert: Some(advert),
                error: None,
                indirect: false,
                via: None,
                age_secs: None,
            },
            StatusRow {
                peer_id: "fedcba9876543210".into(),
                addr: Some("127.0.0.1:9321".parse().unwrap()),
                seed: false,
                local: true,
                advert: None,
                error: Some("no answer within 5s".into()),
                indirect: false,
                via: None,
                age_secs: None,
            },
        ];
        let text = status_text(&rows);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        for want in [
            "0123456789ab",
            "peer-0123456789ab",
            "desk",
            "present",
            "1.25",
            "3.50",
            "32",
            "8.0G",
            "2/16",
            "seed",
        ] {
            assert!(lines[1].contains(want), "{want} in {}", lines[1]);
        }
        assert!(
            lines[2].contains("this machine, unreachable: no answer within 5s"),
            "{}",
            lines[2]
        );
    }

    /// A status row for `kp` at `port` answering with `advert`, or `error`.
    fn direct_row(kp: &KeyPair, port: u16, seed: bool, advert: Option<NodeAdvert>) -> StatusRow {
        let mut row = StatusRow::direct(
            PeerId::from_pubkey(&kp.verifying).to_string(),
            SocketAddr::from(([127, 0, 0, 1], port)),
            seed,
            false,
        );
        match advert {
            Some(a) => row.advert = Some(a),
            None => row.error = Some("no answer within 5s".into()),
        }
        row
    }

    fn named(name: &str) -> NodeAdvert {
        NodeAdvert {
            node: name.into(),
            host: format!("{name}-host"),
            worker: true,
            ..NodeAdvert::default()
        }
    }

    fn gossip(
        kp: &KeyPair,
        name: &str,
        generation: u64,
        issued_at: i64,
    ) -> crate::p2p::advert_gossip::SignedAdvert {
        crate::p2p::advert_gossip::SignedAdvert::sign(kp, named(name), generation, issued_at, 300)
            .unwrap()
    }

    /// What `blut cluster status` makes of relayed adverts: verified again,
    /// newest generation, direct answers first, only the dialed key fills a
    /// row, and no gossiped advert takes a node identity another peer holds.
    #[test]
    fn gossiped_adverts_fill_the_status_without_taking_an_identity() {
        let now = 1_800_000_000;
        let id = |kp: &KeyPair| PeerId::from_pubkey(&kp.verifying).to_string();
        let [s, p, q, r, t, u1, u2, me, client] = std::array::from_fn(|_| KeyPair::generate());
        let mut rows = vec![
            direct_row(&s, 9320, true, Some(named("node-s"))),
            direct_row(&p, 9321, false, Some(NodeAdvert::withheld(&p))),
            direct_row(&q, 9322, false, None),
        ];
        let mut pinned = HashMap::new();
        pinned.insert(id(&s), s.verifying.to_bytes());
        pinned.insert(id(&p), p.verifying.to_bytes());
        // The client dialed Q with another key than the one Q's advert has.
        pinned.insert(id(&q), KeyPair::generate().verifying.to_bytes());
        let mut forged = gossip(&r, "node-r", 9, now);
        forged.body = forged.body.replace("node-r-host", "evil-host");
        let relayed = vec![(
            id(&s),
            vec![
                gossip(&p, "node-p", 1, now - 50),
                gossip(&p, "node-p", 2, now - 20),
                gossip(&q, "node-q", 1, now - 5),
                gossip(&r, "node-r", 1, now - 42),
                forged,
                gossip(&s, "node-s-forged-by-relay", 1, now),
                gossip(&t, "node-s", 1, now),
                gossip(&u1, "twin", 1, now),
                gossip(&u2, "twin", 1, now),
                gossip(&client, "client", 1, now),
                gossip(&me, "node-me", 1, now - 1),
            ],
        )];
        let unbound = |_: &str, _: &str| crate::p2p::rotation::KeyCheck::Unbound;
        merge_gossiped(
            &mut rows,
            relayed,
            &pinned,
            &id(&client),
            &id(&me),
            now,
            &unbound,
        );
        let find = |kp: &KeyPair| rows.iter().find(|r| r.peer_id == id(kp));
        // The seed answered itself: its own advert stands.
        let seed = find(&s).unwrap();
        assert!(!seed.indirect);
        assert_eq!(seed.advert.as_ref().unwrap().node, "node-s");
        // P withheld: its newest gossiped advert, signed by the key dialed.
        let p_row = find(&p).unwrap();
        assert!(p_row.indirect);
        assert_eq!(p_row.advert.as_ref().unwrap().node, "node-p");
        assert_eq!(p_row.age_secs, Some(20));
        assert_eq!(p_row.via.as_deref(), Some(id(&s).as_str()));
        assert!(p_row.addr.is_some());
        // Q's advert is not signed by the key the client dialed Q with.
        let q_row = find(&q).unwrap();
        assert!(!q_row.indirect && q_row.advert.is_none());
        // R was asked by no one: an indirect row, no address; not the forgery.
        let r_row = find(&r).unwrap();
        assert!(r_row.indirect && r_row.addr.is_none() && !r_row.seed);
        assert_eq!(r_row.advert.as_ref().unwrap().host, "node-r-host");
        assert_eq!(r_row.age_secs, Some(42));
        // T claims the seed's node identity; U1 and U2 claim one between them.
        assert!(find(&t).is_none());
        assert!(find(&u1).is_none() && find(&u2).is_none());
        // The client gets no row; this machine's node is marked local.
        assert!(find(&client).is_none());
        assert!(find(&me).unwrap().local);
        // Seed first, then by peer id.
        assert!(rows[0].seed);
        let rest: Vec<&str> = rows[1..].iter().map(|r| r.peer_id.as_str()).collect();
        let mut sorted = rest.clone();
        sorted.sort();
        assert_eq!(rest, sorted);
        assert_eq!(rows.len(), 5, "{rest:?}");
        // The JSON names the indirect rows; a direct row carries none of it.
        let json = serde_json::to_value(&rows).unwrap();
        assert_eq!(json[0].get("indirect"), None);
        let r_json = json
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["peer_id"] == id(&r))
            .unwrap();
        assert_eq!(r_json["indirect"], true);
        assert_eq!(r_json["age_secs"], 42);
        assert_eq!(r_json["via"], id(&s));
    }

    /// A gossiped advert whose key this machine refuses for the node it
    /// names (a retired key, or a key the node is not bound to here) is
    /// dropped: it neither fills a row nor adds one, and so cannot crowd out
    /// the node's own key. One carrying a terminal escape never verifies.
    #[test]
    fn a_gossiped_advert_whose_key_is_refused_here_is_dropped() {
        use crate::p2p::advert_gossip::{AdvertClaim, SignedAdvert};
        use crate::p2p::rotation::KeyCheck;
        let now = 1_800_000_000;
        let id = |kp: &KeyPair| PeerId::from_pubkey(&kp.verifying).to_string();
        let [s, holder, squatter, retired, hostile, far] =
            std::array::from_fn(|_| KeyPair::generate());
        let mut rows = vec![direct_row(&s, 9320, true, Some(named("node-s")))];
        let pinned = HashMap::from([(id(&s), s.verifying.to_bytes())]);
        let holder_peer = PeerId::from_pubkey(&holder.verifying);
        let (holder_id, retired_id) = (holder_peer.to_string(), id(&retired));
        let check = |node: &str, peer: &str| {
            if peer == retired_id {
                KeyCheck::Retired {
                    successor: holder_peer.clone(),
                    seq: 1,
                }
            } else if node == "node-desk" && peer != holder_id {
                KeyCheck::Conflict {
                    bound: holder_id.clone(),
                }
            } else {
                KeyCheck::Unbound
            }
        };
        let mut claim: AdvertClaim =
            serde_json::from_str(&gossip(&hostile, "node-evil", 1, now).body).unwrap();
        claim.advert.host = "evil\u{1b}[2J\nfedcba98 forged row".into();
        let evil = SignedAdvert::sign_body(&hostile, serde_json::to_string(&claim).unwrap());
        let relayed = vec![(
            id(&s),
            vec![
                gossip(&holder, "node-desk", 1, now),
                gossip(&squatter, "node-desk", 1, now),
                gossip(&retired, "node-old", 1, now),
                evil,
                gossip(&far, "node-far", 1, now),
            ],
        )];
        merge_gossiped(&mut rows, relayed, &pinned, "client", "me", now, &check);
        let ids: Vec<&str> = rows.iter().map(|r| r.peer_id.as_str()).collect();
        assert!(ids.contains(&holder_id.as_str()), "{ids:?}");
        assert!(ids.contains(&id(&far).as_str()), "{ids:?}");
        assert!(!ids.contains(&id(&squatter).as_str()), "the squatter");
        assert!(!ids.contains(&retired_id.as_str()), "the retired key");
        assert!(!ids.contains(&id(&hostile).as_str()), "the escape");
        assert_eq!(rows.len(), 3, "{ids:?}");
        let desk = rows.iter().find(|r| r.peer_id == holder_id).unwrap();
        assert_eq!(desk.advert.as_ref().unwrap().node, "node-desk");
    }

    /// Nothing on an indirect row reaches the terminal raw: what the node
    /// said, its peer id, and the relayer named.
    #[test]
    fn an_indirect_row_never_prints_a_raw_control_character() {
        let row = StatusRow {
            peer_id: "ab\u{1b}[2J".into(),
            addr: None,
            seed: false,
            local: false,
            advert: Some(NodeAdvert {
                host: "h\nfedcba98 forged row".into(),
                profile: Some("p\u{9b}31m".into()),
                ..named("far\u{1b}]0;title\u{7}")
            }),
            error: None,
            indirect: true,
            via: Some("\u{1b}[31mvia\r".into()),
            age_secs: Some(5),
        };
        let text = status_text(&[row]);
        assert_eq!(text.lines().count(), 2, "{text:?}");
        assert!(
            !text
                .chars()
                .any(|c| c != '\n' && crate::p2p::peer_text::is_unsafe(c)),
            "{text:?}"
        );
        assert!(text.contains("indirect via \\u{1b}[31mv"), "{text:?}");
    }

    #[test]
    fn the_status_table_marks_an_indirect_node_and_its_age() {
        let row = StatusRow {
            peer_id: "0123456789abcdef".into(),
            addr: None,
            seed: false,
            local: false,
            advert: Some(named("node-far")),
            error: None,
            indirect: true,
            via: Some("fedcba9876543210".into()),
            age_secs: Some(150),
        };
        let text = status_text(&[row]);
        assert!(
            text.contains("indirect via fedcba987654, advert 2m old"),
            "{text}"
        );
        assert!(text.contains("node-far"), "{text}");
        assert_eq!(age_text(5), "5s");
        assert_eq!(age_text(7300), "2h");
    }

    #[test]
    fn a_relayed_list_travels_in_the_advert_and_reads_without_it() {
        let kp = KeyPair::generate();
        let advert = NodeAdvert {
            relayed: vec![gossip(&kp, "far", 1, 1_800_000_000)],
            ..named("near")
        };
        let back: NodeAdvert =
            serde_json::from_str(&serde_json::to_string(&advert).unwrap()).unwrap();
        assert_eq!(back.relayed, advert.relayed);
        let plain = serde_json::to_value(named("near")).unwrap();
        assert!(plain.get("relayed").is_none(), "{plain}");
    }

    /// What a node says about itself never reaches the terminal raw: an
    /// ANSI escape or a newline in its node, host, profile or error is
    /// shown escaped, one row a node.
    #[test]
    fn the_status_table_escapes_what_a_node_says() {
        let advert = NodeAdvert {
            node: "peer\u{1b}[2J".into(),
            peer_id: "0123456789abcdef".into(),
            host: "desk\nfedcba98 forged row".into(),
            profile: Some("pres\u{9b}31m".into()),
            ..NodeAdvert::default()
        };
        let rows = [
            StatusRow {
                peer_id: advert.peer_id.clone(),
                addr: Some("127.0.0.1:9320".parse().unwrap()),
                seed: true,
                local: false,
                advert: Some(advert),
                error: None,
                indirect: false,
                via: None,
                age_secs: None,
            },
            StatusRow {
                peer_id: "fedcba9876543210".into(),
                addr: Some("127.0.0.1:9321".parse().unwrap()),
                seed: false,
                local: false,
                advert: None,
                error: Some("refused\r\u{1b}]0;title\u{7}".into()),
                indirect: false,
                via: None,
                age_secs: None,
            },
        ];
        let text = status_text(&rows);
        assert_eq!(text.lines().count(), 3, "{text:?}");
        assert!(
            !text
                .chars()
                .any(|c| c != '\n' && crate::p2p::peer_text::is_unsafe(c)),
            "{text:?}"
        );
        assert!(text.contains("peer\\u{1b}[2J"), "{text:?}");
    }
}
