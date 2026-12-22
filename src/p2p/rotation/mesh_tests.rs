// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Key rotation on the loopback mesh (PARTICIPATION.md P11): real
//! `MeshNode`s on 127.0.0.1, mutual TLS, the chain presented on connect.
//!
//! The seed `S` knows node `node-desk` under key A: A is `registered` in
//! its registry and holds the node in its run history's bindings.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::*;
use crate::p2p::node::{MeshNode, NodeCapabilities};
use crate::p2p::peer::PeerCapabilities;

const NODE: &str = "node-desk";

struct Seed {
    node: Arc<MeshNode>,
    key: [u8; 32],
    dir: tempfile::TempDir,
}

impl Seed {
    /// A seed that trusts `known` at `registered`, with `NODE` bound to the
    /// first of them.
    async fn knowing(known: &[&KeyPair]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut reg = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
        for kp in known {
            reg.upsert(PeerInfo::new(
                kp.verifying,
                kp.x25519_public,
                TrustLevel::Registered,
                PeerCapabilities::default(),
            ));
        }
        reg.save().unwrap();
        if let Some(first) = known.first() {
            let holder = PeerId::from_pubkey(&first.verifying).to_string();
            assert!(
                crate::broker::history::bind_node_peer_in(dir.path(), NODE, &holder, &|| true)
                    .unwrap()
            );
        }
        let keypair = Arc::new(KeyPair::generate());
        let key = keypair.verifying.to_bytes();
        let node = bind(keypair, &reg).await;
        node.set_node_bindings(Arc::new(HistoryBindings::at(dir.path().to_path_buf())));
        Self { node, key, dir }
    }

    fn holder(&self) -> Option<String> {
        crate::broker::history::read_node_bindings_in(self.dir.path())
            .unwrap()
            .get(NODE)
            .cloned()
    }

    fn on_disk(&self) -> PeerRegistry {
        PeerRegistry::load(&self.dir.path().join("peers.json")).unwrap()
    }

    fn conflicts(&self) -> Vec<KeyConflict> {
        let registry = self.on_disk();
        read_conflicts(&conflicts_path(registry.path()), &registry).unwrap()
    }

    async fn trust(&self, kp: &KeyPair) -> Option<TrustLevel> {
        self.node.peer_trust(&id(kp)).await
    }

    /// A node with key `kp` presenting `chain`, connected to the seed.
    async fn connect(&self, kp: &KeyPair, chain: Vec<KeyRotation>) -> Connected {
        let dir = tempfile::tempdir().unwrap();
        let reg = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
        let node = bind(Arc::new(KeyPair::from_bytes(&kp.to_bytes())), &reg).await;
        node.set_key_rotations(chain);
        let addr = self.node.local_addr().unwrap();
        let conn = node.connect_to(addr, self.key).await.unwrap();
        Connected {
            node,
            conn,
            _dir: dir,
        }
    }
}

struct Connected {
    node: Arc<MeshNode>,
    conn: quinn::Connection,
    _dir: tempfile::TempDir,
}

impl Connected {
    async fn present(&self) -> Result<(), TrainError> {
        self.node.present_key_rotation(&self.conn).await
    }
}

async fn bind(keypair: Arc<KeyPair>, reg: &PeerRegistry) -> Arc<MeshNode> {
    MeshNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        keypair,
        reg.clone(),
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
        false,
    )
    .await
    .unwrap()
}

fn id(kp: &KeyPair) -> PeerId {
    PeerId::from_pubkey(&kp.verifying)
}

fn rotate(old: &KeyPair, new: &KeyPair, seq: u64) -> KeyRotation {
    KeyRotation::create(old, new, NODE, seq, Timestamp::now())
}

/// A valid rotation is accepted on connect, with no call by anyone: the
/// new key takes A's trust and node, A is retired, and the registry on disk
/// says so before the presenter hears back.
#[tokio::test]
async fn a_valid_rotation_is_accepted_on_connect() {
    let (a, b) = (KeyPair::generate(), KeyPair::generate());
    let seed = Seed::knowing(&[&a]).await;
    let _b = seed.connect(&b, vec![rotate(&a, &b, 1)]).await;
    let deadline = Instant::now() + Duration::from_secs(10);
    while seed.trust(&b).await != Some(TrustLevel::Registered) {
        assert!(Instant::now() < deadline, "the seed did not accept B");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(seed.trust(&a).await, None, "A is retired");
    assert_eq!(seed.holder(), Some(id(&b).to_string()));
    assert_eq!(
        seed.node.check_node_key(NODE, &id(&b).to_string()).await,
        KeyCheck::Current
    );
    assert_eq!(
        seed.node.check_node_key(NODE, &id(&a).to_string()).await,
        KeyCheck::Retired {
            successor: id(&b),
            seq: 1
        }
    );
    // Presented again (a reconnect): nothing changes, and it is no error.
    _b.present().await.unwrap();
    let disk = seed.on_disk();
    assert_eq!(disk.get(&id(&b)).unwrap().trust, TrustLevel::Registered);
    assert_eq!(disk.retired(&id(&a)).unwrap().successor, id(&b));
    assert!(seed.conflicts().is_empty());
}

/// A rotation not signed by the old key is refused: B stays a stranger, A
/// keeps its trust and node, and the refusal is recorded, informational
/// only: B is anonymous here, so no command that names it is offered, and
/// presenting again does not add a record.
#[tokio::test]
async fn a_forged_rotation_is_refused() {
    let (a, b, mallory) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let seed = Seed::knowing(&[&a]).await;
    // Mallory's signature in place of A's.
    let mut forged = rotate(&mallory, &b, 1);
    forged.old_key = a.verifying.to_bytes();
    let b_node = seed.connect(&b, vec![forged]).await;
    let err = b_node.present().await.unwrap_err().to_string();
    assert!(err.contains("not signed by the old key"), "{err}");
    assert_eq!(seed.trust(&b).await, Some(TrustLevel::Anonymous));
    assert_eq!(seed.trust(&a).await, Some(TrustLevel::Registered));
    assert_eq!(seed.holder(), Some(id(&a).to_string()));
    assert_eq!(
        seed.node.check_node_key(NODE, &id(&b).to_string()).await,
        KeyCheck::Conflict {
            bound: id(&a).to_string()
        }
    );
    let conflicts = seed.conflicts();
    assert_eq!(conflicts.len(), 1, "{conflicts:?}");
    assert_eq!(conflicts[0].claimed, id(&b).to_string());
    assert_eq!(conflicts[0].accept_command(), None, "{conflicts:?}");
    assert_eq!(conflicts[0].pubkey, None);
    // Presented again: still one record for the node and B.
    assert!(b_node.present().await.is_err());
    assert_eq!(seed.conflicts().len(), 1);
}

/// A forged rotation from a key the owner already registered here is
/// refused all the same, and informational: a chain whose signatures do not
/// verify is no hand-over by the node's key, whoever presents it, so no
/// command naming B is offered.
#[tokio::test]
async fn a_forged_rotation_from_a_registered_key_is_informational() {
    let (a, b, mallory) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let seed = Seed::knowing(&[&a, &b]).await;
    let mut forged = rotate(&mallory, &b, 1);
    forged.old_key = a.verifying.to_bytes();
    let b_node = seed.connect(&b, vec![forged]).await;
    assert!(b_node.present().await.is_err());
    assert_eq!(seed.holder(), Some(id(&a).to_string()));
    let conflicts = seed.conflicts();
    assert_eq!(conflicts.len(), 1, "{conflicts:?}");
    assert_eq!(conflicts[0].claimed, id(&b).to_string());
    assert_eq!(conflicts[0].pubkey, None, "{conflicts:?}");
    assert_eq!(conflicts[0].accept_command(), None, "{conflicts:?}");
    assert!(conflicts[0].how_to_accept().starts_with("informational"));
}

/// The owner's own chain refused as a fork: a stolen A was rotated here to
/// M first, so the owner's A→B is refused (A was already rotated). It is a
/// valid hand-over signed by A, a key retired here into M, the key the node
/// is bound to now, so once the owner trusts B here it is offered, naming M
/// as the key to replace and B's line from the registry.
#[tokio::test]
async fn the_owners_chain_refused_as_a_fork_is_offered_by_hand() {
    let (a, b, m) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    // B is registered here: the owner trusted it.
    let seed = Seed::knowing(&[&a, &b]).await;
    seed.connect(&m, vec![rotate(&a, &m, 1)])
        .await
        .present()
        .await
        .unwrap();
    assert_eq!(seed.holder(), Some(id(&m).to_string()));
    let err = seed
        .connect(&b, vec![rotate(&a, &b, 1)])
        .await
        .present()
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("already rotated"), "{err}");
    assert_eq!(seed.holder(), Some(id(&m).to_string()));
    let conflicts = seed.conflicts();
    let fork = conflicts
        .iter()
        .find(|c| c.claimed == id(&b).to_string())
        .expect("the owner's refused chain is recorded");
    assert_eq!(fork.bound, id(&m).to_string());
    let line =
        faster_hex::hex_string(&[b.verifying.to_bytes(), b.x25519_public.to_bytes()].concat());
    assert_eq!(
        fork.accept_command(),
        Some(format!(
            "blut p2p peers rotate {} {line} --fingerprint {FINGERPRINT_PLACEHOLDER}",
            id(&m),
        ))
    );
}

/// Finding (review of K1): an offer was gated on whether one of the chain's
/// old keys was known here, which the presenter writes itself. A registered
/// member P put the bound key A, or its own key, in the old-key slot of a
/// chain with garbage signatures, or made a key X connect once (so the
/// handshake registered it) and presented a valid X→P: each was offered
/// node-desk, bound to A. None is a hand-over A signed, so each is
/// informational, and A keeps the node.
#[tokio::test]
async fn a_member_cannot_get_an_offer_for_a_node_its_key_never_signed() {
    let (a, p, x) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let seed = Seed::knowing(&[&a, &p]).await;
    let x_node = seed.connect(&x, Vec::new()).await;
    let deadline = Instant::now() + Duration::from_secs(10);
    while seed.trust(&x).await != Some(TrustLevel::Anonymous) {
        assert!(
            Instant::now() < deadline,
            "X's handshake did not register it"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    drop(x_node);
    // Garbage signatures, whatever keys the statement names.
    let garbage = |old: &KeyPair, new: &KeyPair| {
        let mut forged = rotate(&x, new, 1);
        forged.old_key = old.verifying.to_bytes();
        forged.old_signature = [7; 64];
        forged.new_signature = [7; 64];
        forged
    };
    for (chain, why) in [
        (garbage(&a, &p), "not signed by the old key"),
        (garbage(&p, &x), "not signed by the old key"),
        (rotate(&x, &p, 1), "bound here to"),
    ] {
        let err = seed
            .connect(&p, vec![chain])
            .await
            .present()
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains(why), "{err}");
        assert_eq!(seed.holder(), Some(id(&a).to_string()));
        let refused = seed
            .conflicts()
            .into_iter()
            .find(|c| c.claimed == id(&p).to_string())
            .expect("the member's refusal is recorded");
        assert_eq!(refused.bound, id(&a).to_string());
        assert!(refused.reason.contains(why), "{refused:?}");
        assert_eq!(refused.pubkey, None, "{why}: {refused:?}");
        assert_eq!(refused.accept_command(), None, "{why}: {refused:?}");
    }
    assert_eq!(seed.trust(&a).await, Some(TrustLevel::Registered));
}

/// Finding: whether a refusal named a key known here was taken from the
/// error (anything but `UnknownKeys`), so a member that broke its own chain
/// (a flipped signature bit, a generation of 0) was offered the node
/// though its chain named no key known here. Asked of the chain itself, it
/// is informational, as for a valid chain from unknown keys.
#[tokio::test]
async fn a_members_broken_chain_naming_no_known_key_is_informational() {
    let (a, p, x) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    // P is a registered member; X is known nowhere here.
    let seed = Seed::knowing(&[&a, &p]).await;
    let mut flipped = rotate(&x, &p, 1);
    flipped.old_signature[0] ^= 1;
    let zero = rotate(&x, &p, 0);
    for (chain, why) in [
        (flipped, "not signed by the old key"),
        (zero, "generation is 0"),
    ] {
        let err = seed
            .connect(&p, vec![chain])
            .await
            .present()
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains(why), "{err}");
        assert_eq!(seed.holder(), Some(id(&a).to_string()));
        let conflicts = seed.conflicts();
        let refused = conflicts
            .iter()
            .find(|c| c.claimed == id(&p).to_string())
            .expect("the member's refusal is recorded");
        assert!(refused.reason.contains(why), "{refused:?}");
        assert_eq!(refused.accept_command(), None, "{why}: {refused:?}");
        assert_eq!(refused.pubkey, None, "{why}: {refused:?}");
        assert!(
            refused.how_to_accept().starts_with("informational"),
            "{}",
            refused.how_to_accept()
        );
    }
}

/// After A→B→C, B's holder replaying A→B is refused: B is retired and is
/// not registered again, and C keeps the node.
#[tokio::test]
async fn a_replayed_old_rotation_is_refused() {
    let (a, b, c) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let seed = Seed::knowing(&[&a]).await;
    let ab = rotate(&a, &b, 1);
    let bc = rotate(&b, &c, 2);
    let c_node = seed.connect(&c, vec![ab.clone(), bc]).await;
    c_node.present().await.unwrap();
    assert_eq!(seed.trust(&c).await, Some(TrustLevel::Registered));

    let replay = seed.connect(&b, vec![ab]).await;
    let err = replay.present().await.unwrap_err().to_string();
    assert!(err.contains("retired"), "{err}");
    assert_eq!(
        seed.trust(&b).await,
        None,
        "a retired key is not registered again"
    );
    assert_eq!(seed.trust(&c).await, Some(TrustLevel::Registered));
    assert_eq!(seed.holder(), Some(id(&c).to_string()));
    // A, compromised, forking to a key of its own: refused too.
    let m = KeyPair::generate();
    let fork = seed.connect(&m, vec![rotate(&a, &m, 1)]).await;
    let err = fork.present().await.unwrap_err().to_string();
    assert!(err.contains("already rotated"), "{err}");
    assert_eq!(seed.holder(), Some(id(&c).to_string()));
    assert_eq!(seed.trust(&m).await, Some(TrustLevel::Anonymous));
}

/// A→B→C: a seed that saw A→B follows on to C, and a seed that knew only
/// A follows the whole chain at once.
#[tokio::test]
async fn a_rotation_chain_a_b_c_is_followed() {
    let (a, b, c) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let ab = rotate(&a, &b, 1);
    let bc = rotate(&b, &c, 2);

    let stepwise = Seed::knowing(&[&a]).await;
    stepwise
        .connect(&b, vec![ab.clone()])
        .await
        .present()
        .await
        .unwrap();
    assert_eq!(stepwise.holder(), Some(id(&b).to_string()));
    stepwise
        .connect(&c, vec![ab.clone(), bc.clone()])
        .await
        .present()
        .await
        .unwrap();
    assert_eq!(stepwise.trust(&c).await, Some(TrustLevel::Registered));
    assert_eq!(stepwise.trust(&b).await, None);
    assert_eq!(stepwise.holder(), Some(id(&c).to_string()));

    let at_once = Seed::knowing(&[&a]).await;
    at_once
        .connect(&c, vec![ab, bc])
        .await
        .present()
        .await
        .unwrap();
    assert_eq!(at_once.trust(&c).await, Some(TrustLevel::Registered));
    let disk = at_once.on_disk();
    assert_eq!(disk.retired(&id(&a)).unwrap().successor, id(&b));
    assert_eq!(disk.retired(&id(&b)).unwrap().successor, id(&c));
    assert_eq!(at_once.holder(), Some(id(&c).to_string()));
}

/// Nobody takes a node bound to another key: not a trusted peer handing it
/// to a new key of its own, not a stranger with a chain of its own making,
/// and not a key that merely advertises it.
#[tokio::test]
async fn a_node_id_squatting_attempt_is_refused() {
    let (a, z, z2) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    // Z is a registered member with a node of its own.
    let seed = Seed::knowing(&[&a, &z]).await;
    let squat = seed.connect(&z2, vec![rotate(&z, &z2, 1)]).await;
    let err = squat.present().await.unwrap_err().to_string();
    assert!(err.contains("bound here to"), "{err}");
    assert_eq!(seed.trust(&z2).await, Some(TrustLevel::Anonymous));
    assert_eq!(seed.trust(&z).await, Some(TrustLevel::Registered));
    assert_eq!(seed.holder(), Some(id(&a).to_string()));

    // A stranger's own chain for the node.
    let (q, q2) = (KeyPair::generate(), KeyPair::generate());
    let stranger = seed.connect(&q2, vec![rotate(&q, &q2, 1)]).await;
    let err = stranger.present().await.unwrap_err().to_string();
    assert!(err.contains("no key in the chain is known"), "{err}");
    assert_eq!(seed.holder(), Some(id(&a).to_string()));
    // Recorded, but informational: a presenter whose chain names no key
    // known here is never offered a command (UnknownKeys).
    let unknown = seed
        .conflicts()
        .into_iter()
        .find(|c| c.claimed == id(&q2).to_string())
        .expect("the stranger's refusal is recorded");
    assert_eq!(unknown.accept_command(), None, "{unknown:?}");
    assert!(unknown.how_to_accept().starts_with("informational"));

    // A key advertising the node with no statement at all.
    assert_eq!(
        seed.node.check_node_key(NODE, &id(&z2).to_string()).await,
        KeyCheck::Conflict {
            bound: id(&a).to_string()
        }
    );
    let conflicts = seed.conflicts();
    let claimed: Vec<&str> = conflicts.iter().map(|c| c.claimed.as_str()).collect();
    assert!(
        claimed.contains(&id(&z2).to_string().as_str())
            && claimed.contains(&id(&q2).to_string().as_str()),
        "{conflicts:?}"
    );
    assert!(
        conflicts.iter().all(|c| c.bound == id(&a).to_string()),
        "{conflicts:?}"
    );
    assert!(
        conflicts.iter().all(|c| !c.offered()),
        "no anonymous presenter is offered a command: {conflicts:?}"
    );
}

/// A chain whose node identity carries an ANSI escape is refused at verify
/// and recorded nowhere; the seed's state does not change.
#[tokio::test]
async fn a_chain_naming_a_hostile_node_identity_is_refused() {
    let (a, b) = (KeyPair::generate(), KeyPair::generate());
    let seed = Seed::knowing(&[&a, &b]).await;
    let hostile = KeyRotation::create(&a, &b, "node-desk\u{1b}[2J", 1, Timestamp::now());
    let err = seed
        .connect(&b, vec![hostile])
        .await
        .present()
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("not a node name"), "{err}");
    assert!(
        !err.chars().any(crate::p2p::peer_text::is_unsafe),
        "{err:?}"
    );
    assert_eq!(seed.trust(&a).await, Some(TrustLevel::Registered));
    assert_eq!(seed.holder(), Some(id(&a).to_string()));
    assert!(seed.conflicts().is_empty(), "{:?}", seed.conflicts());
}

/// A chain from keys nobody here knows, for a node nobody here knows, is a
/// new peer's: answered without error, nothing changed or recorded.
#[tokio::test]
async fn a_strangers_chain_is_ignored() {
    let a = KeyPair::generate();
    let seed = Seed::knowing(&[&a]).await;
    let (x, y) = (KeyPair::generate(), KeyPair::generate());
    let chain = vec![KeyRotation::create(&x, &y, "node-far", 1, Timestamp::now())];
    seed.connect(&y, chain).await.present().await.unwrap();
    assert_eq!(seed.trust(&y).await, Some(TrustLevel::Anonymous));
    assert!(seed.conflicts().is_empty());
}
