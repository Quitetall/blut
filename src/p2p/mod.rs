// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! P2P distributed compute — dispatch DAG nodes to peer GPUs over the
//! network with encrypted inputs and content-addressed verification.
//!
//! BLUT is a DAG orchestrator. This module extends "where a node runs"
//! from local / Slurm / Ray to a P2P network of GPU peers. The trust
//! model ensures peers cannot steal model weights or data; the
//! content-addressed cache ensures peer output is correct.
//!
//! Gated behind `#[cfg(feature = "p2p")]`.

pub mod advert_gossip;
pub mod bundle;
pub mod chunkstore;
pub mod cluster;
pub mod coordinator;
pub mod crypto;
pub mod dispatch;
pub mod fedround;
pub mod gossip;
pub mod introduction;
pub mod mesh_exec;
pub mod mesh_runner;
pub mod mesh_wire;
pub mod node;
pub mod objects;
pub mod peer;
pub mod peer_exec;
pub mod peer_text;
pub mod privacy;
pub mod registry;
pub mod rotation;
pub mod smoke;
pub mod task;
pub mod transport;
pub mod trust;

/// Test scratch: directories that live as long as the test holding this.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct TestDirs(std::sync::Mutex<Vec<tempfile::TempDir>>);

#[cfg(test)]
impl TestDirs {
    /// A new directory, removed when this value drops.
    pub(crate) fn dir(&self) -> std::path::PathBuf {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_path_buf();
        self.0.lock().unwrap().push(dir);
        path
    }
}

pub use advert_gossip::{AdvertCache, AdvertRejection, SignedAdvert, VerifiedAdvert};
pub use bundle::{BlobDir, BundleError, BundleManifest, bundle, unbundle};
pub use chunkstore::{ChunkError, ChunkIndex, ChunkStore};
pub use coordinator::Coordinator;
pub use crypto::{EncryptedPayload, KeyPair};
pub use dispatch::{DefaultDispatchPolicy, DispatchPolicy, DispatchVerdict};
pub use fedround::{CollectedDelta, FedRoundConfig, RoundOutcome, finalize_round};
pub use gossip::{PeerExchange, PeerRecord};
pub use introduction::{IntroError, Introduction, MAX_INTRODUCED_TRUST};
pub use mesh_exec::{MeshExecutionAdapter, MeshStageWorker};
pub use mesh_runner::{MeshDispatch, SharedCacheRunner, dispatch_stage};
pub use mesh_wire::{
    MeshFrame, MeshHello, PROTOCOL_VERSION, Wire, accept_request, mesh_request, negotiate,
};
pub use node::{
    GossipConfig, MeshNode, MeshPeerView, MeshTaskRunner, NodeCapabilities, PeerSource, TaskOrigin,
};
pub use objects::MeshObjects;
pub use peer::{PeerCapabilities, PeerId, PeerInfo};
pub use privacy::{DpConfig, GradientStatus, PrivacyLedger, gate_gradient_dispatch};
pub use registry::PeerRegistry;
pub use task::{ResourceRequest, TaskManifest, TaskResult};
pub use transport::{P2pClient, P2pServer};
pub use trust::{DataClass, DispatchMatrix, TrustLevel};
