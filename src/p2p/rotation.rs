// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Key rotation (PARTICIPATION.md P11): a node's old key hands its node
//! identity, trust and run history to a new key, and peers follow it without
//! the owner touching them.
//!
//! **The statement.** `blut p2p keys rotate` makes a new key pair and a
//! [`KeyRotation`]: node identity, generation (`seq`), old key, new key, the
//! new X25519 key and when, signed by the OLD key and countersigned by the
//! new one. Each rotation extends the node's chain, kept beside its key
//! ([`chain_path`]): A→B (seq 1), B→C (seq 2), and so on.
//!
//! **The only automatic path.** A `p2p node` presents its chain to each peer
//! it connects to (`MeshFrame::KeyRotation`). The peer accepts it only when
//! every link is signed by the key before it ([`verify_chain`]), the chain
//! ends at the key that presented it over mutual TLS, and it starts from a
//! key the peer's registry knows ([`plan`]). Nothing else moves trust or a
//! node binding to a new key.
//!
//! **What an accepted rotation does.** The new key takes the old one's trust,
//! reputation and node bindings (the run history's `node_peers.json`,
//! [`NodeBindings`]), and the old key is retired ([`RetiredKey`]): it is
//! never registered again, never binds a node, and a statement it signs later
//! is refused.
//!
//! **What is refused.** A statement not signed by the old key it names
//! (forged), one whose old key was already retired (replayed, or a fork of
//! the chain), one presented by a key other than its last, one that names a
//! node bound here to a key outside the chain (squatting), and any new key
//! advertising a known node with no statement at all. A refusal changes
//! nothing; it is recorded ([`KeyConflict`], `key_conflicts.json` beside the
//! registry), and `blut cluster status` and `blut doctor` print the command
//! that accepts the new key by hand ([`KeyConflict::accept_command`],
//! `blut p2p peers rotate`).
//!
//! **For other checks.** Anything else that sees a node identity with a key
//! (a gossiped advert, `blut cluster status`) asks [`check_key`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ed25519_dalek::{Signature, VerifyingKey};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};

use crate::error::TrainError;
use crate::p2p::crypto::{KeyPair, verify};
use crate::p2p::peer::{PeerId, PeerInfo};
use crate::p2p::registry::{PeerRegistry, RetiredKey};
use crate::p2p::trust::TrustLevel;

/// Schema of a node's own chain file ([`chain_path`]).
pub const CHAIN_SCHEMA: &str = "blut.key-rotations/v1";
/// Schema of [`CONFLICTS_FILE`].
pub const CONFLICTS_SCHEMA: &str = "blut.key-conflicts/v1";
/// Refused new keys, beside the peer registry.
pub const CONFLICTS_FILE: &str = "key_conflicts.json";
/// The longest chain a peer verifies.
pub const MAX_CHAIN: usize = 64;
/// The most refused keys [`CONFLICTS_FILE`] keeps (the oldest go first).
pub const MAX_CONFLICTS: usize = 64;
/// The longest node identity a statement may name.
const MAX_NODE_LEN: usize = 256;
/// What the old key signs: this tag, then [`KeyRotation::body`].
const OLD_KEY_DOMAIN: &[u8] = b"blut-key-rotation-v1/old-key\n";
/// What the new key countersigns: this tag, then [`KeyRotation::body`].
const NEW_KEY_DOMAIN: &[u8] = b"blut-key-rotation-v1/new-key\n";

/// One rotation: the old key hands node identity `node` to the new key.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyRotation {
    /// The node identity (`blut node show`) the keys speak for.
    pub node: String,
    /// The generation: 1 for the first rotation of a chain, then one more
    /// for each.
    pub seq: u64,
    /// The old Ed25519 key, which signs.
    #[serde(with = "hex_bytes")]
    pub old_key: [u8; 32],
    /// The new Ed25519 key, which countersigns.
    #[serde(with = "hex_bytes")]
    pub new_key: [u8; 32],
    /// The new X25519 key, so a peer can register the new key whole.
    #[serde(with = "hex_bytes")]
    pub new_x25519: [u8; 32],
    /// When it was made (whole seconds).
    pub issued_at: Timestamp,
    /// The old key's signature.
    #[serde(with = "hex_bytes")]
    pub old_signature: [u8; 64],
    /// The new key's signature.
    #[serde(with = "hex_bytes")]
    pub new_signature: [u8; 64],
}

impl KeyRotation {
    /// Make and sign the statement that `old` hands `node` to `new`, as
    /// generation `seq`.
    pub fn create(
        old: &KeyPair,
        new: &KeyPair,
        node: &str,
        seq: u64,
        issued_at: Timestamp,
    ) -> Self {
        let issued_at = Timestamp::from_second(issued_at.as_second()).unwrap_or(issued_at);
        let mut rotation = Self {
            node: node.to_string(),
            seq,
            old_key: old.verifying.to_bytes(),
            new_key: new.verifying.to_bytes(),
            new_x25519: new.x25519_public.to_bytes(),
            issued_at,
            old_signature: [0; 64],
            new_signature: [0; 64],
        };
        let body = rotation.body();
        rotation.old_signature = old.sign(&[OLD_KEY_DOMAIN, &body].concat()).to_bytes();
        rotation.new_signature = new.sign(&[NEW_KEY_DOMAIN, &body].concat()).to_bytes();
        rotation
    }

    /// The signed bytes: every field but the signatures, the node identity
    /// length-prefixed so the encoding is unambiguous.
    fn body(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(4 + self.node.len() + 8 + 96 + 8);
        buf.extend_from_slice(&(self.node.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.node.as_bytes());
        buf.extend_from_slice(&self.seq.to_le_bytes());
        buf.extend_from_slice(&self.old_key);
        buf.extend_from_slice(&self.new_key);
        buf.extend_from_slice(&self.new_x25519);
        buf.extend_from_slice(&self.issued_at.as_second().to_le_bytes());
        buf
    }

    /// The old key's peer id.
    pub fn old_id(&self) -> PeerId {
        peer_id_of(&self.old_key)
    }

    /// The new key's peer id.
    pub fn new_id(&self) -> PeerId {
        peer_id_of(&self.new_key)
    }

    /// The new key's `pubkey` line (Ed25519 ‖ X25519, 128 hex), as
    /// `blut p2p keys show` prints it.
    pub fn new_pubkey_line(&self) -> String {
        faster_hex::hex_string(&[self.new_key, self.new_x25519].concat())
    }

    /// Check this one statement: a node identity, a generation, two
    /// different valid keys, and both signatures.
    pub fn verify(&self) -> Result<(), RotationError> {
        let malformed = |why| RotationError::Malformed { seq: self.seq, why };
        if self.node.trim().is_empty() {
            return Err(malformed("it names no node identity"));
        }
        if self.node.len() > MAX_NODE_LEN {
            return Err(malformed("its node identity is too long"));
        }
        if self.seq == 0 {
            return Err(malformed("its generation is 0"));
        }
        if self.old_key == self.new_key {
            return Err(malformed("the old and new keys are the same"));
        }
        let old = VerifyingKey::from_bytes(&self.old_key)
            .map_err(|_| malformed("its old key is not an Ed25519 key"))?;
        let new = VerifyingKey::from_bytes(&self.new_key)
            .map_err(|_| malformed("its new key is not an Ed25519 key"))?;
        let body = self.body();
        let old_sig = Signature::from_bytes(&self.old_signature);
        if !verify(&old, &[OLD_KEY_DOMAIN, &body].concat(), &old_sig) {
            return Err(RotationError::NotSignedByOldKey { seq: self.seq });
        }
        let new_sig = Signature::from_bytes(&self.new_signature);
        if !verify(&new, &[NEW_KEY_DOMAIN, &body].concat(), &new_sig) {
            return Err(RotationError::NotSignedByNewKey { seq: self.seq });
        }
        Ok(())
    }
}

/// The peer id of an Ed25519 key's bytes (as [`PeerId::from_pubkey`]).
fn peer_id_of(key: &[u8; 32]) -> PeerId {
    PeerId(*blake3::hash(key).as_bytes())
}

/// Why a rotation was refused. A refusal changes nothing.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RotationError {
    /// No statement.
    Empty,
    /// More than [`MAX_CHAIN`] statements.
    TooLong(usize),
    /// A statement that cannot be valid.
    Malformed { seq: u64, why: &'static str },
    /// Not signed by the old key it names: forged.
    NotSignedByOldKey { seq: u64 },
    /// Not countersigned by the new key it names.
    NotSignedByNewKey { seq: u64 },
    /// The statements do not follow each other (key, generation or node).
    BrokenChain { seq: u64, why: &'static str },
    /// The chain ends at another key than the one that presented it.
    NotPresenter,
    /// No key in the chain is known here: the presenter is a new peer.
    UnknownKeys,
    /// The presenting key was retired by an accepted rotation: an old
    /// statement replayed.
    Retired {
        key: PeerId,
        successor: PeerId,
        seq: u64,
    },
    /// A statement's old key was already rotated to another key or at
    /// another generation: an old statement replayed, or a fork.
    Superseded {
        key: PeerId,
        seq: u64,
        successor: PeerId,
        recorded_seq: u64,
    },
    /// The node is bound here to a key outside the chain: someone else's
    /// node.
    NodeHeldByOther { node: String, holder: String },
    /// The chain's first known key speaks for another node here.
    OtherNode { node: String, bound: String },
    /// The node bindings could not be read or written.
    Bindings(String),
}

impl std::fmt::Display for RotationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "no rotation statement"),
            Self::TooLong(n) => write!(f, "{n} statements, more than {MAX_CHAIN}"),
            Self::Malformed { seq, why } => write!(f, "statement {seq}: {why}"),
            Self::NotSignedByOldKey { seq } => write!(
                f,
                "statement {seq} is not signed by the old key it names (forged)"
            ),
            Self::NotSignedByNewKey { seq } => {
                write!(f, "statement {seq} is not countersigned by its new key")
            }
            Self::BrokenChain { seq, why } => write!(f, "statement {seq}: {why}"),
            Self::NotPresenter => write!(
                f,
                "the chain ends at another key than the one that presented it"
            ),
            Self::UnknownKeys => write!(f, "no key in the chain is known here"),
            Self::Retired {
                key,
                successor,
                seq,
            } => write!(
                f,
                "key {key} was retired here by rotation {seq} to {successor} (an old \
                 statement replayed)"
            ),
            Self::Superseded {
                key,
                seq,
                successor,
                recorded_seq,
            } => write!(
                f,
                "statement {seq}: key {key} was already rotated here to {successor} \
                 (generation {recorded_seq}); this one is replayed or a fork"
            ),
            Self::NodeHeldByOther { node, holder } => write!(
                f,
                "node {node} is bound here to {holder}, which the chain does not start from"
            ),
            Self::OtherNode { node, bound } => {
                write!(
                    f,
                    "the chain names node {node}, its old key speaks for {bound}"
                )
            }
            Self::Bindings(e) => write!(f, "node bindings: {e}"),
        }
    }
}

impl std::error::Error for RotationError {}

/// Check a chain on its own: 1 to [`MAX_CHAIN`] statements, each valid,
/// each one's old key the previous one's new key, generations counting up
/// by one, one node identity throughout, and no key twice.
pub fn verify_chain(chain: &[KeyRotation]) -> Result<(), RotationError> {
    let first = chain.first().ok_or(RotationError::Empty)?;
    if chain.len() > MAX_CHAIN {
        return Err(RotationError::TooLong(chain.len()));
    }
    let mut seen = std::collections::HashSet::new();
    seen.insert(first.old_key);
    for (i, link) in chain.iter().enumerate() {
        link.verify()?;
        let broken = |why| RotationError::BrokenChain { seq: link.seq, why };
        if link.node != first.node {
            return Err(broken("it names another node"));
        }
        if i > 0 {
            let prev = &chain[i - 1];
            if link.old_key != prev.new_key {
                return Err(broken(
                    "its old key is not the previous statement's new key",
                ));
            }
            if prev.seq.checked_add(1) != Some(link.seq) {
                return Err(broken("its generation does not follow the previous one"));
            }
        }
        if !seen.insert(link.new_key) {
            return Err(broken("its new key already appears in the chain"));
        }
    }
    Ok(())
}

/// What accepting a chain changes, decided against a registry before
/// anything is written.
#[derive(Clone, Debug)]
pub struct RotationPlan {
    /// The node identity the chain names.
    pub node: String,
    /// The key this registry knew, which the chain is followed from.
    pub anchor: PeerId,
    /// The keys retired (each with its successor and generation), oldest
    /// first.
    retire: Vec<(PeerId, PeerId, u64)>,
    /// The new key's entry: the anchor's trust (or the new key's, if more),
    /// reputation and counts.
    current: PeerInfo,
    /// The chain's last generation.
    pub seq: u64,
}

impl RotationPlan {
    /// The keys the chain retires here, as node bindings name them.
    pub fn retired_shown(&self) -> Vec<String> {
        self.retire
            .iter()
            .map(|(id, _, _)| id.to_string())
            .collect()
    }

    /// The new key.
    pub fn current(&self) -> &PeerId {
        &self.current.id
    }

    /// Every key of the chain from the anchor on, as node bindings name
    /// them: the keys that may hold the node.
    fn chain_shown(&self) -> Vec<String> {
        let mut keys = self.retired_shown();
        keys.push(self.current.id.to_string());
        keys
    }
}

/// What [`plan`] decided.
#[derive(Clone, Debug)]
pub enum Decision {
    /// Accept it: apply the plan.
    Apply(Box<RotationPlan>),
    /// Already accepted here: the presenter is the node's current key.
    AlreadyCurrent,
}

/// Decide whether `chain`, presented over mutual TLS by `presenter`, is
/// accepted against `registry`.
///
/// The chain must verify ([`verify_chain`]) and end at `presenter`, which
/// must not be retired. Its statements are walked in order: one whose old
/// key was retired here must name the same successor and generation that
/// retired it (else it is replayed or a fork); the first whose old key is
/// in the registry is the anchor, from which the rest is accepted. A chain
/// with no known key is a new peer's ([`RotationError::UnknownKeys`]).
pub fn plan(
    registry: &PeerRegistry,
    chain: &[KeyRotation],
    presenter: &PeerId,
) -> Result<Decision, RotationError> {
    verify_chain(chain)?;
    let last = chain.last().ok_or(RotationError::Empty)?;
    if last.new_id() != *presenter {
        return Err(RotationError::NotPresenter);
    }
    if let Some(r) = registry.retired(presenter) {
        return Err(RotationError::Retired {
            key: presenter.clone(),
            successor: r.successor.clone(),
            seq: r.seq,
        });
    }
    let mut anchor = None;
    for (i, link) in chain.iter().enumerate() {
        let old = link.old_id();
        if let Some(r) = registry.retired(&old) {
            // A key retired by hand (generation 0) matches any generation.
            if r.successor != link.new_id() || (r.seq != 0 && r.seq != link.seq) {
                return Err(RotationError::Superseded {
                    key: old,
                    seq: link.seq,
                    successor: r.successor.clone(),
                    recorded_seq: r.seq,
                });
            }
            continue;
        }
        if registry.get(&old).is_some() {
            anchor = Some(i);
            break;
        }
    }
    let Some(start) = anchor else {
        return match registry.retired(&last.old_id()) {
            Some(r) if r.successor == *presenter => Ok(Decision::AlreadyCurrent),
            _ => Err(RotationError::UnknownKeys),
        };
    };
    let anchor_id = chain[start].old_id();
    let anchor_info = registry
        .get(&anchor_id)
        .cloned()
        .expect("anchor is registered");
    // The new key may already be registered (its handshake made it
    // `Anonymous`, or the owner trusted it): it keeps the higher trust.
    let mut trust = anchor_info.trust;
    for link in &chain[start..] {
        if let Some(p) = registry.get(&link.new_id())
            && p.trust.level() > trust.level()
        {
            trust = p.trust;
        }
    }
    let new_key =
        VerifyingKey::from_bytes(&last.new_key).map_err(|_| RotationError::Malformed {
            seq: last.seq,
            why: "its new key is not an Ed25519 key",
        })?;
    let mut current = PeerInfo::new(
        new_key,
        x25519_dalek::PublicKey::from(last.new_x25519),
        trust,
        anchor_info.capabilities.clone(),
    );
    current.reputation = anchor_info.reputation;
    current.tasks_completed = anchor_info.tasks_completed;
    current.tasks_failed = anchor_info.tasks_failed;
    let retire = chain[start..]
        .iter()
        .map(|link| (link.old_id(), link.new_id(), link.seq))
        .collect();
    Ok(Decision::Apply(Box::new(RotationPlan {
        node: last.node.clone(),
        anchor: anchor_id,
        retire,
        current,
        seq: last.seq,
    })))
}

/// Check a plan against this machine's node bindings (node identity →
/// peer, as [`PeerId`]'s `Display` names it): the node must be unbound or
/// bound to a key of the chain, and the anchor must speak for no other node.
pub fn check_bindings(
    plan: &RotationPlan,
    bindings: &BTreeMap<String, String>,
) -> Result<(), RotationError> {
    let keys = plan.chain_shown();
    if let Some(holder) = bindings.get(&plan.node)
        && !keys.contains(holder)
    {
        return Err(RotationError::NodeHeldByOther {
            node: plan.node.clone(),
            holder: holder.clone(),
        });
    }
    let anchor = plan.anchor.to_string();
    if let Some((bound, _)) = bindings
        .iter()
        .find(|(node, holder)| **holder == anchor && **node != plan.node)
    {
        return Err(RotationError::OtherNode {
            node: plan.node.clone(),
            bound: bound.clone(),
        });
    }
    Ok(())
}

/// What an accepted rotation did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepted {
    pub node: String,
    /// The node's key now.
    pub current: PeerId,
    /// The trust it holds.
    pub trust: TrustLevel,
    /// The keys retired, oldest first.
    pub retired: Vec<PeerId>,
    /// The generation (0 when accepted by hand).
    pub seq: u64,
}

/// Apply an accepted plan to `registry`: retire each old key and put the
/// new key in with the inherited trust. The node bindings move first
/// ([`NodeBindings::transfer`]).
pub fn apply(registry: &mut PeerRegistry, plan: RotationPlan, now: Timestamp) -> Accepted {
    let mut retired = Vec::with_capacity(plan.retire.len());
    for (old, successor, seq) in plan.retire {
        registry.retire(
            &old,
            RetiredKey {
                node: plan.node.clone(),
                successor,
                seq,
                retired_at: now,
            },
        );
        retired.push(old);
    }
    let accepted = Accepted {
        node: plan.node,
        current: plan.current.id.clone(),
        trust: plan.current.trust,
        retired,
        seq: plan.seq,
    };
    registry.replace(plan.current);
    accepted
}

/// The outcome of [`accept`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    Accepted(Accepted),
    /// Nothing to do: accepted before.
    AlreadyCurrent,
}

/// Decide and apply in one go, for a registry this process owns:
/// [`plan`], then the node bindings ([`check_bindings`], moved with
/// [`NodeBindings::transfer`]), then [`apply`].
pub fn accept(
    registry: &mut PeerRegistry,
    chain: &[KeyRotation],
    presenter: &PeerId,
    bindings: Option<&dyn NodeBindings>,
    now: Timestamp,
) -> Result<Outcome, RotationError> {
    let plan = match plan(registry, chain, presenter)? {
        Decision::AlreadyCurrent => return Ok(Outcome::AlreadyCurrent),
        Decision::Apply(plan) => *plan,
    };
    if let Some(bindings) = bindings {
        move_bindings(bindings, &plan)?;
    }
    Ok(Outcome::Accepted(apply(registry, plan, now)))
}

/// Check `plan` against `bindings` and move the old keys' bindings to the
/// new key. Blocking (file locks).
pub fn move_bindings(
    bindings: &dyn NodeBindings,
    plan: &RotationPlan,
) -> Result<(), RotationError> {
    let map = bindings
        .bindings()
        .map_err(|e| RotationError::Bindings(e.to_string()))?;
    check_bindings(plan, &map)?;
    let moved = bindings
        .transfer(
            &plan.node,
            &plan.retired_shown(),
            &plan.current.id.to_string(),
        )
        .map_err(|e| RotationError::Bindings(e.to_string()))?;
    if !moved {
        // Bound to another key between the read and the move.
        let holder = bindings
            .bindings()
            .ok()
            .and_then(|m| m.get(&plan.node).cloned())
            .unwrap_or_default();
        return Err(RotationError::NodeHeldByOther {
            node: plan.node.clone(),
            holder,
        });
    }
    Ok(())
}

/// Accept `new` in place of `old` by hand (`blut p2p peers rotate`): the
/// owner's decision for a key no valid statement names. The new key takes
/// the old one's trust (or keeps its own, if higher), reputation and node
/// bindings; the old key is retired as generation 0. A new key that was
/// retired is accepted again.
pub fn accept_by_hand(
    registry: &mut PeerRegistry,
    old: &PeerId,
    new: PeerInfo,
    bindings: Option<&dyn NodeBindings>,
    now: Timestamp,
) -> Result<Accepted, TrainError> {
    let old_info = registry
        .get(old)
        .cloned()
        .ok_or_else(|| TrainError::other(format!("peer {old} is not in the registry")))?;
    if new.id == *old {
        return Err(TrainError::other("the old and new keys are the same"));
    }
    let old_shown = old.to_string();
    let node = match bindings {
        Some(b) => {
            let map = b.bindings()?;
            let node = map
                .iter()
                .find(|(_, holder)| **holder == old_shown)
                .map(|(node, _)| node.clone())
                .unwrap_or_default();
            if !b.transfer(&node, std::slice::from_ref(&old_shown), &new.id.to_string())? {
                return Err(TrainError::other(format!(
                    "node {node} is bound to another key; nothing changed"
                )));
            }
            node
        }
        None => String::new(),
    };
    registry.unretire(&new.id);
    let mut current = registry.get(&new.id).cloned().unwrap_or(new);
    if old_info.trust.level() > current.trust.level() {
        current.trust = old_info.trust;
    }
    current.reputation = old_info.reputation;
    current.tasks_completed = old_info.tasks_completed;
    current.tasks_failed = old_info.tasks_failed;
    let plan = RotationPlan {
        node,
        anchor: old.clone(),
        retire: vec![(old.clone(), current.id.clone(), 0)],
        current,
        seq: 0,
    };
    Ok(apply(registry, plan, now))
}

// ── node bindings ──────────────────────────────────────────────────────────

/// Which peer holds each node identity on this machine: the run history's
/// bindings (`broker::history::bind_node_peer`) in production. Blocking.
pub trait NodeBindings: Send + Sync {
    /// Every binding: node identity → the peer holding it (as [`PeerId`]'s
    /// `Display` names it).
    fn bindings(&self) -> Result<BTreeMap<String, String>, TrainError>;
    /// Move every binding held by a peer in `from` to `to`; `false`, and
    /// nothing changed, when `node` is held by a peer outside both.
    fn transfer(&self, node: &str, from: &[String], to: &str) -> Result<bool, TrainError>;
}

/// [`NodeBindings`] over the run history's `node_peers.json`.
#[derive(Clone, Debug, Default)]
pub struct HistoryBindings {
    /// The history directory; `None` is this machine's.
    dir: Option<PathBuf>,
}

impl HistoryBindings {
    /// The bindings in the history directory `dir`.
    pub fn at(dir: PathBuf) -> Self {
        Self { dir: Some(dir) }
    }
}

impl NodeBindings for HistoryBindings {
    fn bindings(&self) -> Result<BTreeMap<String, String>, TrainError> {
        match &self.dir {
            Some(dir) => crate::broker::history::read_node_bindings_in(dir),
            None => crate::broker::history::read_node_bindings(),
        }
    }

    fn transfer(&self, node: &str, from: &[String], to: &str) -> Result<bool, TrainError> {
        match &self.dir {
            Some(dir) => crate::broker::history::transfer_node_bindings_in(dir, node, from, to),
            None => crate::broker::history::transfer_node_bindings(node, from, to),
        }
    }
}

// ── checking a key ─────────────────────────────────────────────────────────

/// What this machine makes of a node identity claimed by a key
/// ([`check_key`]).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeyCheck {
    /// The node is bound to no key here.
    Unbound,
    /// The node is bound to this key.
    Current,
    /// The key was retired by an accepted rotation: refuse it.
    Retired { successor: PeerId, seq: u64 },
    /// The node is bound to another key and no accepted rotation names
    /// this one: refuse it.
    Conflict { bound: String },
}

impl KeyCheck {
    /// Whether the claim is refused.
    pub fn refused(&self) -> bool {
        matches!(self, Self::Retired { .. } | Self::Conflict { .. })
    }
}

/// Whether node identity `node` may be taken as speaking through `peer` (as
/// [`PeerId`]'s `Display` names it, as an advert does), given this machine's
/// registry and node bindings. The one check for anything that sees a node
/// identity with a key: a gossiped advert, `blut cluster status`.
pub fn check_key(
    registry: &PeerRegistry,
    bindings: &BTreeMap<String, String>,
    node: &str,
    peer: &str,
) -> KeyCheck {
    if let Some((_, r)) = registry.retired_shown(peer) {
        return KeyCheck::Retired {
            successor: r.successor.clone(),
            seq: r.seq,
        };
    }
    match bindings.get(node) {
        None => KeyCheck::Unbound,
        Some(holder) if holder == peer => KeyCheck::Current,
        Some(holder) => KeyCheck::Conflict {
            bound: holder.clone(),
        },
    }
}

// ── refused keys ───────────────────────────────────────────────────────────

/// A new key seen claiming a node identity this machine knows under another
/// key, refused for want of a valid rotation statement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyConflict {
    /// The node identity.
    pub node: String,
    /// The key this machine holds for it (peer id as `Display` names it).
    pub bound: String,
    /// The refused key.
    pub claimed: String,
    /// The refused key's `pubkey` line (128 hex), when it was seen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pubkey: Option<String>,
    /// Why it was refused.
    pub reason: String,
    pub first_seen: Timestamp,
    pub last_seen: Timestamp,
}

impl KeyConflict {
    /// A conflict seen now.
    pub fn new(
        node: impl Into<String>,
        bound: impl Into<String>,
        claimed: impl Into<String>,
        pubkey: Option<String>,
        reason: impl Into<String>,
    ) -> Self {
        let now = Timestamp::now();
        Self {
            node: node.into(),
            bound: bound.into(),
            claimed: claimed.into(),
            pubkey,
            reason: reason.into(),
            first_seen: now,
            last_seen: now,
        }
    }

    /// The command that accepts the refused key by hand on this machine.
    pub fn accept_command(&self) -> String {
        format!(
            "blut p2p peers rotate {} {}",
            self.bound,
            self.pubkey.as_deref().unwrap_or(&self.claimed)
        )
    }
}

#[derive(Serialize, Deserialize)]
struct ConflictsFile {
    schema: String,
    conflicts: Vec<KeyConflict>,
}

/// [`CONFLICTS_FILE`] beside the peer registry at `registry_path`.
pub fn conflicts_path(registry_path: &Path) -> PathBuf {
    registry_path.with_file_name(CONFLICTS_FILE)
}

/// The conflicts recorded at `path`; none when it is absent. Writes nothing.
pub fn read_conflicts(path: &Path) -> Result<Vec<KeyConflict>, TrainError> {
    let body = match std::fs::read(path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(TrainError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let file: ConflictsFile = serde_json::from_slice(&body)
        .map_err(|e| TrainError::other(format!("{}: {e}", path.display())))?;
    if file.schema != CONFLICTS_SCHEMA {
        return Err(TrainError::other(format!(
            "{} has schema '{}', this build reads '{CONFLICTS_SCHEMA}'",
            path.display(),
            file.schema
        )));
    }
    Ok(file.conflicts)
}

/// Change the conflicts at `path` under its lock.
fn edit_conflicts<T>(
    path: &Path,
    edit: impl FnOnce(&mut Vec<KeyConflict>) -> T,
) -> Result<T, TrainError> {
    let mut lock_name = path.file_name().unwrap_or_default().to_os_string();
    lock_name.push(".lock");
    let lock_path = path.with_file_name(lock_name);
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|source| TrainError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
    }
    let _lock = crate::fslock::lock_path(&lock_path).map_err(|source| TrainError::Io {
        path: lock_path.clone(),
        source,
    })?;
    let mut conflicts = read_conflicts(path)?;
    let before = conflicts.clone();
    let out = edit(&mut conflicts);
    if conflicts != before {
        write_json_atomic(
            path,
            &ConflictsFile {
                schema: CONFLICTS_SCHEMA.to_string(),
                conflicts,
            },
        )?;
    }
    Ok(out)
}

/// Record `conflict` at `path`: one entry per node and refused key (seen
/// again, it keeps its first sighting and takes the new reason), at most
/// [`MAX_CONFLICTS`], the least recently seen dropped first.
pub fn record_conflict(path: &Path, conflict: KeyConflict) -> Result<(), TrainError> {
    edit_conflicts(path, |conflicts| {
        match conflicts
            .iter_mut()
            .find(|c| c.node == conflict.node && c.claimed == conflict.claimed)
        {
            Some(seen) => {
                let first_seen = seen.first_seen;
                let pubkey = conflict.pubkey.clone().or_else(|| seen.pubkey.clone());
                *seen = KeyConflict {
                    first_seen,
                    pubkey,
                    ..conflict
                };
            }
            None => conflicts.push(conflict),
        }
        if conflicts.len() > MAX_CONFLICTS {
            conflicts.sort_by_key(|c| std::cmp::Reverse(c.last_seen));
            conflicts.truncate(MAX_CONFLICTS);
        }
    })
}

/// Drop the conflicts at `path` that `resolved` matches; how many.
pub fn clear_conflicts(
    path: &Path,
    resolved: impl Fn(&KeyConflict) -> bool,
) -> Result<usize, TrainError> {
    if !path.exists() {
        return Ok(0);
    }
    edit_conflicts(path, |conflicts| {
        let before = conflicts.len();
        conflicts.retain(|c| !resolved(c));
        before - conflicts.len()
    })
}

// ── the rotating node's side ───────────────────────────────────────────────

#[derive(Serialize, Deserialize)]
struct ChainFile {
    schema: String,
    chain: Vec<KeyRotation>,
}

/// The chain of a key file: `identity.key` → `identity.rotations.json`.
pub fn chain_path(key_path: &Path) -> PathBuf {
    key_path.with_extension("rotations.json")
}

/// The chain at `path`, verified; empty when there is none.
pub fn read_chain(path: &Path) -> Result<Vec<KeyRotation>, TrainError> {
    let body = match std::fs::read(path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => {
            return Err(TrainError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let file: ChainFile = serde_json::from_slice(&body)
        .map_err(|e| TrainError::other(format!("{}: {e}", path.display())))?;
    if file.schema != CHAIN_SCHEMA {
        return Err(TrainError::other(format!(
            "{} has schema '{}', this build reads '{CHAIN_SCHEMA}'",
            path.display(),
            file.schema
        )));
    }
    if !file.chain.is_empty() {
        verify_chain(&file.chain)
            .map_err(|e| TrainError::other(format!("{}: {e}", path.display())))?;
    }
    Ok(file.chain)
}

/// The chain a node with `keypair` (from `key_path`) presents to its peers:
/// the chain beside the key when it ends at this key, else none (with the
/// reason, for a warning).
pub fn presented_chain(key_path: &Path, keypair: &KeyPair) -> Result<Vec<KeyRotation>, TrainError> {
    let path = chain_path(key_path);
    let chain = read_chain(&path)?;
    match chain.last() {
        None => Ok(Vec::new()),
        Some(last) if last.new_key == keypair.verifying.to_bytes() => Ok(chain),
        Some(_) => Err(TrainError::other(format!(
            "{} ends at another key than {}: the key was replaced without `blut p2p keys rotate`, \
             so no rotation is presented",
            path.display(),
            key_path.display()
        ))),
    }
}

/// What [`rotate_key_file`] did.
#[derive(Debug)]
pub struct RotatedKey {
    /// The key before.
    pub old: PeerId,
    /// The key now in the key file.
    pub new: PeerId,
    /// The new key's `pubkey` line.
    pub new_pubkey_line: String,
    /// The statement made, which ends the chain.
    pub statement: KeyRotation,
    /// The chain file.
    pub chain_path: PathBuf,
    /// The chain beside the key did not end at it (the key was replaced by
    /// other means), so a new chain was started from the key.
    pub restarted: bool,
    /// An interrupted rotation was finished instead of a new one made.
    pub resumed: bool,
}

/// Rotate the key at `key_path` for node identity `node`: make a new key
/// pair, sign the statement handing `node` to it with the old key, append
/// it to the chain beside the key, then put the new key in the key file.
///
/// The order makes a crash safe: the new secret is written to
/// `<key>.new` (0600, synced), then the chain, then `<key>.new` is renamed
/// over the key. Run again after a crash between the last two, it finishes
/// that rotation instead of making another.
pub fn rotate_key_file(
    key_path: &Path,
    node: &str,
    now: Timestamp,
) -> Result<RotatedKey, TrainError> {
    let chain_file = chain_path(key_path);
    let pending = pending_path(key_path);
    let old = read_key(key_path)?;
    let mut chain = read_chain(&chain_file)?;
    if let Some(last) = chain.last()
        && pending.exists()
    {
        let new = read_key(&pending)?;
        if last.new_key == new.verifying.to_bytes() && last.old_key == old.verifying.to_bytes() {
            rename(&pending, key_path)?;
            return Ok(RotatedKey {
                old: PeerId::from_pubkey(&old.verifying),
                new: PeerId::from_pubkey(&new.verifying),
                new_pubkey_line: last.new_pubkey_line(),
                statement: last.clone(),
                chain_path: chain_file,
                restarted: false,
                resumed: true,
            });
        }
    }
    let restarted = match chain.last() {
        Some(last) if last.new_key != old.verifying.to_bytes() => {
            chain.clear();
            true
        }
        _ => false,
    };
    if let Some(first) = chain.first()
        && first.node != node
    {
        return Err(TrainError::other(format!(
            "{} hands node {} on, but this machine's node identity is {node}",
            chain_file.display(),
            first.node
        )));
    }
    let new = KeyPair::generate();
    let seq = chain.last().map_or(1, |last| last.seq + 1);
    let statement = KeyRotation::create(&old, &new, node, seq, now);
    chain.push(statement.clone());
    verify_chain(&chain).map_err(|e| TrainError::other(format!("new chain: {e}")))?;
    write_secret(&pending, &new.to_bytes())?;
    write_json_atomic(
        &chain_file,
        &ChainFile {
            schema: CHAIN_SCHEMA.to_string(),
            chain,
        },
    )?;
    rename(&pending, key_path)?;
    Ok(RotatedKey {
        old: PeerId::from_pubkey(&old.verifying),
        new: PeerId::from_pubkey(&new.verifying),
        new_pubkey_line: statement.new_pubkey_line(),
        statement,
        chain_path: chain_file,
        restarted,
        resumed: false,
    })
}

/// `<key>.new`: the new secret while a rotation is in progress.
fn pending_path(key_path: &Path) -> PathBuf {
    let mut name = key_path.file_name().unwrap_or_default().to_os_string();
    name.push(".new");
    key_path.with_file_name(name)
}

fn read_key(path: &Path) -> Result<KeyPair, TrainError> {
    let bytes = std::fs::read(path).map_err(|source| TrainError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let bytes: [u8; 64] = bytes.as_slice().try_into().map_err(|_| {
        TrainError::other(format!("identity key {} is not 64 bytes", path.display()))
    })?;
    Ok(KeyPair::from_bytes(&bytes))
}

/// Write a secret key: created 0600 (never readable by others, even for a
/// moment), replacing an older one, and synced.
fn write_secret(path: &Path, bytes: &[u8]) -> Result<(), TrainError> {
    use std::io::Write as _;
    let io = |source| TrainError::Io {
        path: path.to_path_buf(),
        source,
    };
    let _ = std::fs::remove_file(path);
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(path).map_err(io)?;
    file.write_all(bytes).map_err(io)?;
    file.sync_all().map_err(io)
}

fn write_json_atomic(path: &Path, value: &impl Serialize) -> Result<(), TrainError> {
    let body = serde_json::to_vec_pretty(value)
        .map_err(|e| TrainError::other(format!("encode {}: {e}", path.display())))?;
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".tmp");
    let tmp = path.with_file_name(name);
    std::fs::write(&tmp, body).map_err(|source| TrainError::Io {
        path: tmp.clone(),
        source,
    })?;
    rename(&tmp, path)
}

fn rename(from: &Path, to: &Path) -> Result<(), TrainError> {
    std::fs::rename(from, to).map_err(|source| TrainError::Io {
        path: to.to_path_buf(),
        source,
    })
}

/// Hex serde for fixed-size byte arrays.
mod hex_bytes {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer, const N: usize>(
        bytes: &[u8; N],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        faster_hex::hex_string(bytes).serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>, const N: usize>(
        d: D,
    ) -> Result<[u8; N], D::Error> {
        let hex: String = Deserialize::deserialize(d)?;
        if hex.len() != 2 * N {
            return Err(serde::de::Error::custom(format!(
                "expected {} hex characters, got {}",
                2 * N,
                hex.len()
            )));
        }
        let mut bytes = [0u8; N];
        faster_hex::hex_decode(hex.as_bytes(), &mut bytes)
            .map_err(|e| serde::de::Error::custom(format!("invalid hex: {e}")))?;
        Ok(bytes)
    }
}

#[cfg(test)]
mod mesh_tests;
#[cfg(test)]
mod tests;
