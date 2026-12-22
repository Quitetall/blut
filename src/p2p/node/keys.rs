// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Key rotation on the mesh (PARTICIPATION.md P11, [`crate::p2p::rotation`]):
//! a node presents its rotation chain to each peer it connects to, and
//! accepts or refuses the chains its peers present.

use std::sync::Arc;
use std::time::Duration;

use crate::error::TrainError;
use crate::p2p::mesh_wire::{MeshFrame, mesh_request};
use crate::p2p::peer::PeerId;
use crate::p2p::peer_text::escape;
use crate::p2p::rotation::{
    self, Decision, KeyCheck, KeyConflict, KeyRotation, NodeBindings, RotationError,
};

use super::MeshNode;

/// Bound on presenting a chain (open a stream, send, read the answer).
const PRESENT_TIMEOUT: Duration = Duration::from_secs(15);

/// A node's rotation state: the chain it presents, and the node bindings an
/// accepted rotation moves.
#[derive(Default)]
pub(super) struct KeyState {
    chain: std::sync::Mutex<Option<Arc<Vec<KeyRotation>>>>,
    bindings: std::sync::Mutex<Option<Arc<dyn NodeBindings>>>,
}

impl KeyState {
    fn chain(&self) -> Option<Arc<Vec<KeyRotation>>> {
        self.chain.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn bindings(&self) -> Option<Arc<dyn NodeBindings>> {
        self.bindings
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Whether there is a chain to present.
    pub(super) fn presents(&self) -> bool {
        self.chain().is_some()
    }
}

impl MeshNode {
    /// Present `chain` (this node's rotation chain, ending at its key) to
    /// every peer it connects to from now on. An empty chain presents
    /// nothing.
    pub fn set_key_rotations(&self, chain: Vec<KeyRotation>) {
        *self.keys.chain.lock().unwrap_or_else(|p| p.into_inner()) =
            (!chain.is_empty()).then(|| Arc::new(chain));
    }

    /// The node bindings an accepted rotation moves to the new key (the run
    /// history's in production). Without them a rotation still moves trust,
    /// and binds nothing.
    pub fn set_node_bindings(&self, bindings: Arc<dyn NodeBindings>) {
        *self.keys.bindings.lock().unwrap_or_else(|p| p.into_inner()) = Some(bindings);
    }

    /// Present this node's chain to the peer at the other end of `conn`.
    /// `Ok` when it accepted it or had nothing to change; the peer's reason
    /// when it refused.
    pub async fn present_key_rotation(&self, conn: &quinn::Connection) -> Result<(), TrainError> {
        let Some(chain) = self.keys.chain() else {
            return Ok(());
        };
        let frame = MeshFrame::KeyRotation {
            chain: chain.as_ref().clone(),
        };
        match tokio::time::timeout(PRESENT_TIMEOUT, mesh_request(conn, &frame)).await {
            Ok(Ok(MeshFrame::Ack)) => Ok(()),
            // The peer's words: escaped before they reach a log or terminal.
            Ok(Ok(MeshFrame::Error { message })) => {
                Err(TrainError::other(escape(&message).into_owned()))
            }
            Ok(Ok(other)) => Err(TrainError::other(format!(
                "unexpected key rotation response: {}",
                other.kind()
            ))),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(TrainError::other(format!(
                "no answer within {}s",
                PRESENT_TIMEOUT.as_secs()
            ))),
        }
    }

    /// [`present_key_rotation`](Self::present_key_rotation) to a newly
    /// adopted connection, logging the answer.
    pub(super) async fn present_key_rotation_to(&self, peer: &PeerId, conn: &quinn::Connection) {
        match self.present_key_rotation(conn).await {
            Ok(()) => tracing::debug!("key rotation: presented to {}", peer.short()),
            Err(e) => tracing::info!(
                "key rotation: {} did not accept it: {}",
                peer.short(),
                escape(&e.to_string())
            ),
        }
    }

    /// Accept or refuse the chain `peer` (authenticated by mutual TLS)
    /// presents. Accepted: the new key takes the old one's trust and node
    /// bindings, the old key is retired, and the registry is saved before
    /// the answer. Refused: nothing changes; a refusal that concerns a node
    /// or key known here is recorded beside the registry for `blut cluster
    /// status` and `blut doctor`, offered for acceptance by hand only when
    /// the chain is a hand-over the node's own key signed
    /// ([`rotation::signed_by_bound`]) and the registry holds `peer` at
    /// [`rotation::OFFER_TRUST`] or more ([`KeyConflict::assess`]).
    pub(super) async fn handle_key_rotation(
        &self,
        peer: &PeerId,
        chain: Vec<KeyRotation>,
    ) -> MeshFrame {
        let bindings = self.keys.bindings();
        let outcome = {
            // Held across the binding move so no other change interleaves.
            let mut registry = self.server.peers.write().await;
            match rotation::plan(&registry, &chain, peer) {
                Err(e) => Err(e),
                Ok(Decision::AlreadyCurrent) => Ok(None),
                Ok(Decision::Apply(plan)) => {
                    let plan = *plan;
                    let moved = match bindings.clone() {
                        None => Ok(()),
                        Some(bindings) => {
                            let plan = plan.clone();
                            tokio::task::spawn_blocking(move || {
                                rotation::move_bindings(bindings.as_ref(), &plan)
                            })
                            .await
                            .unwrap_or_else(|e| Err(RotationError::Bindings(e.to_string())))
                        }
                    };
                    moved.and_then(|()| {
                        rotation::apply(&mut registry, plan, jiff::Timestamp::now()).map(Some)
                    })
                }
            }
        };
        let conflicts = rotation::conflicts_path(self.server.peers.read().await.path());
        // A chain with no known key, for a node not bound here, is a new
        // peer's: nothing here to rotate from, and no refusal.
        let new_peer = matches!(outcome, Err(RotationError::UnknownKeys))
            && !self.node_is_known(&chain, &bindings).await;
        match outcome {
            Ok(None) => MeshFrame::Ack,
            Ok(Some(accepted)) => {
                // Saved before the answer: a submitter process reading the
                // registry from disk to bind a node sees the new key.
                self.server.flush_peers().await;
                tracing::info!(
                    "key rotation: node {} now speaks through {} ({}, generation {}); retired {}",
                    escape(&accepted.node),
                    accepted.current.short(),
                    accepted.trust.label(),
                    accepted.seq,
                    accepted
                        .retired
                        .iter()
                        .map(PeerId::short)
                        .collect::<Vec<_>>()
                        .join(", ")
                );
                // A retired key's gossiped advert is not relayed on.
                self.adverts
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .forget(&accepted.retired);
                let (node, current) = (accepted.node.clone(), accepted.current.to_string());
                let cleared = tokio::task::spawn_blocking(move || {
                    rotation::clear_conflicts(&conflicts, |c| {
                        c.node == node || c.claimed == current
                    })
                })
                .await;
                if let Ok(Err(e)) = cleared {
                    tracing::warn!("key rotation: {e}");
                }
                MeshFrame::Ack
            }
            Err(_) if new_peer => {
                tracing::debug!(
                    "key rotation from {}: no key in it is known here",
                    peer.short()
                );
                MeshFrame::Ack
            }
            Err(e) => {
                tracing::warn!(
                    "key rotation from {} refused: {}",
                    peer.short(),
                    escape(&e.to_string())
                );
                if let Some(conflict) = self.conflict_for(peer, &chain, &e, &bindings).await {
                    let recorded = tokio::task::spawn_blocking(move || {
                        rotation::record_conflict(&conflicts, conflict)
                    })
                    .await;
                    if let Ok(Err(e)) = recorded {
                        tracing::warn!("key rotation: {e}");
                    }
                }
                MeshFrame::Error {
                    message: format!("key rotation refused: {e}"),
                }
            }
        }
    }

    /// The node bindings, read off this task; empty without any.
    async fn read_bindings(
        bindings: &Option<Arc<dyn NodeBindings>>,
    ) -> std::collections::BTreeMap<String, String> {
        let Some(bindings) = bindings.clone() else {
            return Default::default();
        };
        tokio::task::spawn_blocking(move || bindings.bindings())
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default()
    }

    /// Whether the node a chain names is bound here.
    async fn node_is_known(
        &self,
        chain: &[KeyRotation],
        bindings: &Option<Arc<dyn NodeBindings>>,
    ) -> bool {
        match chain.first() {
            Some(first) => Self::read_bindings(bindings)
                .await
                .contains_key(&first.node),
            None => false,
        }
    }

    /// The conflict to record for a refused chain: the node it names, the
    /// key it is bound to here (or, unbound, the chain's first key this
    /// registry knows or retired), and the presenter. `None` when nothing in
    /// it is known here, or the node it names is not a node name. Offered
    /// or informational as [`KeyConflict::assess`] decides from the chain
    /// itself, never from why it was refused: only a valid chain that ends
    /// at `peer` and that the bound key (or a key retired into it) signed
    /// is offered ([`rotation::signed_by_bound`]); a forged, malformed or
    /// broken one, whatever old key it names, never is.
    async fn conflict_for(
        &self,
        peer: &PeerId,
        chain: &[KeyRotation],
        error: &RotationError,
        bindings: &Option<Arc<dyn NodeBindings>>,
    ) -> Option<KeyConflict> {
        let first = chain.first()?;
        if !crate::p2p::peer_text::valid_node_name(&first.node) {
            return None;
        }
        let bound = match Self::read_bindings(bindings).await.remove(&first.node) {
            Some(holder) => holder,
            None => {
                let registry = self.server.peers.read().await;
                chain
                    .iter()
                    .map(KeyRotation::old_id)
                    .find(|id| registry.get(id).is_some())
                    .or_else(|| {
                        // The current key of a retired one.
                        chain.iter().find_map(|link| {
                            let mut id = link.old_id();
                            let mut hops = 0;
                            while let Some(r) = registry.retired(&id) {
                                id = r.successor.clone();
                                hops += 1;
                                if hops > rotation::MAX_CHAIN {
                                    return None;
                                }
                            }
                            registry.get(&id).map(|_| id)
                        })
                    })?
                    .to_string()
            }
        };
        if bound == peer.to_string() {
            return None;
        }
        let registry = self.server.peers.read().await;
        Some(KeyConflict::assess(
            &registry,
            &first.node,
            bound,
            peer.to_string(),
            error.to_string(),
            chain,
        ))
    }

    /// What this node makes of node identity `node` claimed by `peer` (as
    /// adverts name it), from its own registry and node bindings
    /// ([`rotation::check_key`]). The check a gossiped advert's key goes
    /// through ([`check_node_keys`](Self::check_node_keys)).
    pub async fn check_node_key(&self, node: &str, peer: &str) -> KeyCheck {
        let claims = [(node.to_string(), peer.to_string())];
        self.check_node_keys(&claims)
            .await
            .pop()
            .unwrap_or(KeyCheck::Unbound)
    }

    /// [`check_node_key`](Self::check_node_key) for each `(node, peer)`
    /// claim, the node bindings and the registry read once: what a node
    /// asks of the adverts one gossip message carries.
    pub async fn check_node_keys(&self, claims: &[(String, String)]) -> Vec<KeyCheck> {
        if claims.is_empty() {
            return Vec::new();
        }
        let bindings = Self::read_bindings(&self.keys.bindings()).await;
        let registry = self.server.peers.read().await;
        claims
            .iter()
            .map(|(node, peer)| rotation::check_key(&registry, &bindings, node, peer))
            .collect()
    }
}
