// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Which node a peer's run counts for, and why a peer was passed over.

use crate::framework::execution::{ExecutionFailure, ExecutionPlacement};
use crate::p2p::peer::PeerId;
use crate::p2p::trust::DataClass;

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
    pub(super) local_id: Option<String>,
    /// The history directory; `None` is the default one.
    pub(super) history: Option<std::path::PathBuf>,
    /// The peer registry on disk, read again for each new binding.
    pub(super) registry: Option<std::path::PathBuf>,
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
        // A worker's node identity is peer text: only a node name is bound
        // (`p2p::peer_text`); anything else leaves the placement anonymous.
        if !crate::p2p::peer_text::valid_node_name(node) {
            tracing::warn!(
                "node binding of {}: refused, {}",
                crate::p2p::peer_text::escape(node),
                crate::p2p::peer_text::NODE_NAME_RULE
            );
            return false;
        }
        // The snapshot from this process's start and the registry on disk,
        // read under the history lock, must both trust the peer.
        let registry = self.registry.as_deref();
        let trusted_now = || trusted && registry_trusts(registry, peer);
        let bound = match &self.history {
            Some(dir) => crate::broker::history::bind_node_peer_in(dir, node, peer, &trusted_now),
            None => crate::broker::history::bind_node_peer(node, peer, &trusted_now),
        };
        let bound = bound.unwrap_or_else(|e| {
            tracing::warn!(
                "node binding of {}: {}",
                crate::p2p::peer_text::escape(node),
                crate::p2p::peer_text::escape(&e.to_string())
            );
            false
        });
        if !bound {
            self.note_refused_key(node, peer);
        }
        bound
    }
}

impl HistoryNodeBook {
    /// `peer` advertised `node`, and the binding was refused: when the node
    /// is bound here to another key, or `peer` is a retired key, record the
    /// refused key beside the registry, so `blut cluster status` and `blut
    /// doctor` show it (PARTICIPATION.md P11). Informational, whatever
    /// `peer`'s trust: an advert carries no statement the node's key signed,
    /// so no command that accepts `peer` is offered
    /// ([`signed_by_bound`](crate::p2p::rotation::signed_by_bound)). A peer
    /// that is merely untrusted, naming an unbound node, is not recorded,
    /// and neither is a node identity that is not a node name.
    fn note_refused_key(&self, node: &str, peer: &str) {
        let Some(registry_path) = self.registry.as_deref() else {
            return;
        };
        if !crate::p2p::peer_text::valid_node_name(node) {
            return;
        }
        let bindings = match &self.history {
            Some(dir) => crate::broker::history::read_node_bindings_in(dir),
            None => crate::broker::history::read_node_bindings(),
        };
        let (Ok(bindings), Ok(registry)) = (
            bindings,
            crate::p2p::registry::PeerRegistry::load(registry_path),
        ) else {
            return;
        };
        use crate::p2p::rotation::{KeyCheck, KeyConflict, check_key};
        let (bound, reason) = match check_key(&registry, &bindings, node, peer) {
            KeyCheck::Conflict { bound } => (
                bound,
                "it advertised the node with no rotation statement signed by the key the node \
                 is bound to"
                    .to_string(),
            ),
            KeyCheck::Retired { successor, seq } => (
                bindings
                    .get(node)
                    .cloned()
                    .unwrap_or_else(|| successor.to_string()),
                format!("a key retired here by rotation {seq} to {successor}"),
            ),
            _ => return,
        };
        // No statement: informational, never an offer (P11).
        let conflict = KeyConflict::new(node, bound, peer, reason);
        let path = crate::p2p::rotation::conflicts_path(registry_path);
        if let Err(e) = crate::p2p::rotation::record_conflict(&path, conflict) {
            tracing::warn!("node binding of {node}: {e}");
        }
    }
}

/// Where a stage runs when peer `id` takes it: target `p2p`. Its advert's
/// host, node identity and profile in force count only when the advert is
/// the peer's own (its `peer_id` is the authenticated `id` of the
/// connection) and the node is not `local_node`, this machine's identity;
/// otherwise the host is the peer's short id and no node is named, so the
/// run is never counted as this machine's or as another node's. [`bound`]
/// then checks that no other peer holds the node.
pub(super) fn placement_of(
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
            let placement = ExecutionPlacement::new("p2p")
                .with_host(host)
                .with_node(node);
            // The history keys the run by the profile the peer runs it under
            // (PT-EST); the peer's text counts only as a profile name.
            match advert
                .profile
                .as_deref()
                .and_then(crate::broker::history::accepted_profile)
            {
                Some(profile) => placement.with_profile(profile),
                None => placement,
            }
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
pub(super) fn bound(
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

pub(super) fn unavailable(message: String) -> ExecutionFailure {
    let mut failure = ExecutionFailure::unavailable(message);
    // Waiting again would wait the same way: the wait is configured.
    failure.retryable = false;
    failure
}

pub(super) fn trust_hint(id: &PeerId, class: DataClass) -> String {
    match class {
        DataClass::Internal => format!(
            "internal data needs a registered or trusted peer: `blut p2p peers trust \
             {} registered` on this machine",
            id.short()
        ),
        _ => format!("{class:?} data may not go to it under the trust matrix"),
    }
}
