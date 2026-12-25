// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! [`P2pServer`]: the coordinator side, which accepts and authenticates peers.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use quinn::{Connection as QuinnConnection, Endpoint, ServerConfig};
// write_all/read_exact are inherent on quinn streams, no trait import needed.
use tokio::sync::RwLock;

use crate::error::TrainError;
use crate::p2p::crypto::KeyPair;
use crate::p2p::peer::{PeerId, PeerInfo};
use crate::p2p::registry::PeerRegistry;
use crate::p2p::task::{TaskManifest, TaskResult};
use crate::p2p::trust::TrustLevel;

use super::tls::{MeshClientVerifier, identity_cert, ring_provider, tls_authenticated_pubkey};
use super::{
    HANDSHAKE_MESSAGE_TIMEOUT, TaskReply, WireMessage, recv_message, send_message, transport_config,
};

/// P2P QUIC server — runs on the coordinator, accepts peer connections.
pub struct P2pServer {
    endpoint: Endpoint,
    pub peers: Arc<RwLock<PeerRegistry>>,
    /// When true, accept peers that present NO client cert and skip binding the
    /// handshake `PeerId` to a TLS-authenticated key (the pre-ADR-0079
    /// self-asserted-identity behavior). Off by default: the mesh requires
    /// mutual TLS auth. `--allow-legacy-peers` turns it on for one transition
    /// release.
    allow_legacy: bool,
    /// Set by [`shutdown`](Self::shutdown) so an accept loop can tell a
    /// terminal close from a transient per-connection error and stop cleanly
    /// instead of spinning.
    closing: Arc<std::sync::atomic::AtomicBool>,
    /// Writes the registry off the async path ([`RegistrySaver`]).
    saver: RegistrySaver,
}

/// Persists a [`PeerRegistry`] without blocking the task that changed it.
///
/// `PeerRegistry::save` fsyncs and renames. Called from an inbound handshake
/// while holding the registry lock, it stalled every handshake behind the
/// disk: on a loaded disk a single save took seconds and dials hit their 10 s
/// timeout. A change now marks the registry dirty and returns; one background
/// task snapshots it and saves on a blocking thread, one save at a time, and
/// marks that arrive during a save collapse into one more save. Durability is
/// unchanged (the same fsync and rename); the save just happens after the
/// handshake instead of inside it. The last mark is saved when the server is
/// dropped.
#[derive(Clone)]
pub(crate) struct RegistrySaver {
    dirty: tokio::sync::mpsc::Sender<()>,
}

impl RegistrySaver {
    pub(super) fn spawn(peers: Arc<RwLock<PeerRegistry>>) -> Self {
        let (dirty, mut marks) = tokio::sync::mpsc::channel::<()>(1);
        tokio::spawn(async move {
            while marks.recv().await.is_some() {
                let snapshot = peers.read().await.clone();
                match tokio::task::spawn_blocking(move || snapshot.write_atomic()).await {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => tracing::warn!("p2p: failed to persist the peer registry: {e}"),
                    Err(e) => tracing::warn!("p2p: peer registry save task failed: {e}"),
                }
            }
        });
        Self { dirty }
    }

    /// Mark the registry changed. Never blocks.
    pub(crate) fn mark_dirty(&self) {
        let _ = self.dirty.try_send(());
    }
}

impl P2pServer {
    /// Bind the QUIC server to `addr`. Uses a self-signed TLS certificate
    /// derived from the coordinator's Ed25519 key.
    pub async fn bind(
        addr: SocketAddr,
        keypair: Arc<KeyPair>,
        peers: PeerRegistry,
    ) -> Result<Self, TrainError> {
        // Secure default: require mutual TLS auth (ADR 0079 A1).
        Self::bind_with_options(addr, keypair, peers, false).await
    }

    /// Like [`bind`](Self::bind), but `allow_legacy` accepts peers that present
    /// no client certificate (falling back to self-asserted identity). Used by
    /// the deprecated `serve` path during the transition; the mesh `node` binds
    /// with `allow_legacy = false`.
    pub async fn bind_with_options(
        addr: SocketAddr,
        keypair: Arc<KeyPair>,
        peers: PeerRegistry,
        allow_legacy: bool,
    ) -> Result<Self, TrainError> {
        let server_config = Self::make_server_config(&keypair, allow_legacy)?;
        #[expect(
            clippy::disallowed_methods,
            reason = "the p2p QUIC listener, an EGRESS entry (export::surfaces)"
        )]
        let endpoint = Endpoint::server(server_config, addr)
            .map_err(|e| TrainError::other(format!("bind QUIC endpoint: {e}")))?;
        // Background saves expect the directory; see `write_atomic`.
        if let Err(e) = peers.ensure_dir() {
            tracing::warn!("p2p: peer registry directory: {e}");
        }
        let peers = Arc::new(RwLock::new(peers));
        Ok(Self {
            endpoint,
            saver: RegistrySaver::spawn(peers.clone()),
            peers,
            allow_legacy,
            closing: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }

    /// Persist the peer registry after a change, off the caller's task
    /// ([`RegistrySaver`]).
    pub(crate) fn persist_peers(&self) {
        self.saver.mark_dirty();
    }

    /// Save the peer registry now, on a blocking thread, and wait for it: for
    /// a process about to exit, whose background save might not get to run.
    pub(crate) async fn flush_peers(&self) {
        let snapshot = self.peers.read().await.clone();
        match tokio::task::spawn_blocking(move || snapshot.write_atomic()).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::warn!("p2p: failed to persist the peer registry: {e}"),
            Err(e) => tracing::warn!("p2p: peer registry save task failed: {e}"),
        }
    }

    /// Whether [`shutdown`](Self::shutdown) has been called — a terminal signal
    /// for an accept loop (vs. a transient per-connection error).
    pub fn is_endpoint_closed(&self) -> bool {
        self.closing.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Accept the next incoming peer connection. Returns the peer's ID
    /// and the connection handle after a successful handshake.
    pub async fn accept_peer(&self) -> Result<(PeerId, QuinnConnection), TrainError> {
        let incoming = self.accept_incoming().await?;
        self.complete_incoming(incoming).await
    }

    /// The first half of [`accept_peer`](Self::accept_peer): wait for the next
    /// connection attempt, without doing its handshake. A server that accepts
    /// many peers hands each attempt to [`complete_incoming`] in its own task,
    /// so one slow or stalled handshake does not hold up the others.
    ///
    /// [`complete_incoming`]: Self::complete_incoming
    pub(crate) async fn accept_incoming(&self) -> Result<quinn::Incoming, TrainError> {
        self.endpoint.accept().await.ok_or_else(|| {
            // `accept()` yields None only once the endpoint is closed, which
            // is terminal: record it so accept loops stop.
            self.closing
                .store(true, std::sync::atomic::Ordering::Relaxed);
            TrainError::other("QUIC endpoint closed")
        })
    }

    /// The second half of [`accept_peer`](Self::accept_peer): the QUIC and
    /// mutual-TLS handshake, then the bounded handshake message.
    pub(crate) async fn complete_incoming(
        &self,
        incoming: quinn::Incoming,
    ) -> Result<(PeerId, QuinnConnection), TrainError> {
        let conn = incoming
            .await
            .map_err(|e| TrainError::other(format!("accept connection: {e}")))?;

        // The key TLS mutually authenticated for this connection (None only in
        // legacy mode, where the peer presented no client cert).
        let tls_pubkey = tls_authenticated_pubkey(&conn);
        if !self.allow_legacy && tls_pubkey.is_none() {
            return Err(TrainError::other(
                "peer presented no client certificate (mutual TLS required; \
                 use --allow-legacy-peers to accept legacy peers)",
            ));
        }

        // Read the handshake message, bounded (see HANDSHAKE_MESSAGE_TIMEOUT).
        let msg = tokio::time::timeout(HANDSHAKE_MESSAGE_TIMEOUT, async {
            let mut stream = conn
                .accept_uni()
                .await
                .map_err(|e| TrainError::other(format!("accept stream: {e}")))?;
            recv_message(&mut stream).await
        })
        .await
        .map_err(|_| {
            conn.close(0u32.into(), b"handshake timeout");
            TrainError::other(format!(
                "peer {} sent no handshake within {}s",
                conn.remote_address(),
                HANDSHAKE_MESSAGE_TIMEOUT.as_secs()
            ))
        })??;

        let (peer_id, trust) = match msg {
            WireMessage::Handshake {
                pubkey,
                x25519_pub,
                capabilities,
            } => {
                // Bind the self-asserted handshake identity to the key TLS
                // actually authenticated (ADR 0079 A1). A peer can no longer
                // claim a `pubkey` it doesn't hold the private half of.
                if let Some(tls_key) = tls_pubkey
                    && tls_key != pubkey
                {
                    return Err(TrainError::other(
                        "handshake pubkey does not match the TLS-authenticated \
                         client identity (rejected)",
                    ));
                }
                // Peer text is checked where it enters (`p2p::peer_text`):
                // the registry keeps the capabilities, and `p2p peers list`
                // prints them.
                if let Err(why) = capabilities.check_text() {
                    conn.close(0u32.into(), b"handshake refused");
                    return Err(TrainError::other(format!("handshake refused: {why}")));
                }
                let verifying = ed25519_dalek::VerifyingKey::from_bytes(&pubkey)
                    .map_err(|e| TrainError::other(format!("invalid pubkey: {e}")))?;
                let x25519_pub = x25519_dalek::PublicKey::from(x25519_pub);
                let peer_id = PeerId::from_pubkey(&verifying);

                // Register or update the peer.
                let mut registry = self.peers.write().await;
                let trust = if let Some(existing) = registry.get(&peer_id) {
                    existing.trust
                } else {
                    // New peer starts as Anonymous.
                    let info =
                        PeerInfo::new(verifying, x25519_pub, TrustLevel::Anonymous, capabilities);
                    let _id = info.id.clone();
                    registry.upsert(info);
                    TrustLevel::Anonymous
                };
                drop(registry);
                // Saved off this task: an fsync here held the handshake (and
                // the registry lock) behind the disk.
                self.persist_peers();

                // Send ack.
                let ack = WireMessage::HandshakeAck {
                    peer_id: peer_id.clone(),
                    trust,
                };
                let mut send = conn
                    .open_uni()
                    .await
                    .map_err(|e| TrainError::other(format!("open ack stream: {e}")))?;
                send_message(&mut send, &ack).await?;

                (peer_id, trust)
            }
            _ => return Err(TrainError::other("expected Handshake message")),
        };

        tracing::info!("P2P peer connected: {} (trust: {})", peer_id, trust.label());
        Ok((peer_id, conn))
    }

    /// Send a task to a peer over a new unidirectional stream.
    pub async fn send_task(conn: &QuinnConnection, task: &TaskManifest) -> Result<(), TrainError> {
        let mut stream = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open task stream: {e}")))?;
        send_message(&mut stream, &WireMessage::Task(task.clone())).await
    }

    /// Wait for one terminal task reply from a peer on an accepted stream.
    pub async fn recv_task_reply(conn: &QuinnConnection) -> Result<TaskReply, TrainError> {
        let mut stream = conn
            .accept_uni()
            .await
            .map_err(|e| TrainError::other(format!("accept result stream: {e}")))?;
        match recv_message(&mut stream).await? {
            WireMessage::Result(result) => Ok(TaskReply::Succeeded(result)),
            WireMessage::ExecutionFailed { task_id, failure } => {
                Ok(TaskReply::Failed { task_id, failure })
            }
            WireMessage::ExecutionCancelled { task_id, reason } => {
                Ok(TaskReply::Cancelled { task_id, reason })
            }
            WireMessage::Error { message } => {
                Err(TrainError::other(format!("peer error: {message}")))
            }
            other => Err(TrainError::other(format!("unexpected message: {other:?}"))),
        }
    }

    /// Compatibility helper for standalone callers that only accept success.
    pub async fn recv_result(conn: &QuinnConnection) -> Result<TaskResult, TrainError> {
        match Self::recv_task_reply(conn).await? {
            TaskReply::Succeeded(result) => Ok(result),
            TaskReply::Failed { task_id, failure } => Err(TrainError::other(format!(
                "peer task {task_id} failed: {failure}"
            ))),
            TaskReply::Cancelled { task_id, reason } => Err(TrainError::other(format!(
                "peer task {task_id} cancelled: {reason}"
            ))),
        }
    }

    /// Send a cancel signal to a peer.
    pub async fn send_cancel(conn: &QuinnConnection, task_id: &str) -> Result<(), TrainError> {
        let mut stream = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open cancel stream: {e}")))?;
        send_message(
            &mut stream,
            &WireMessage::Cancel {
                task_id: task_id.to_string(),
            },
        )
        .await
    }

    /// The local address the server is bound to.
    pub fn local_addr(&self) -> Result<SocketAddr, TrainError> {
        self.endpoint
            .local_addr()
            .map_err(|e| TrainError::other(format!("local_addr: {e}")))
    }

    /// Shut down the server.
    pub fn shutdown(&self) {
        self.closing
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.endpoint.close(0u32.into(), b"shutdown");
    }

    /// Wait (at most `max`) until every connection on this endpoint has
    /// finished closing, so the close frames are on the wire before the process
    /// exits. Call after [`end_session`](super::end_session) / [`shutdown`](Self::shutdown).
    pub async fn drain(&self, max: Duration) {
        let _ = tokio::time::timeout(max, self.endpoint.wait_idle()).await;
    }

    pub(super) fn make_server_config(
        keypair: &KeyPair,
        allow_legacy: bool,
    ) -> Result<ServerConfig, TrainError> {
        // Derive the TLS leaf cert's key pair FROM the coordinator's Ed25519
        // identity key (rather than an unrelated, freshly-random one) so the
        // cert's SubjectPublicKeyInfo IS `keypair.verifying`. This is what
        // lets `PinnedVerifier::verify_server_cert` (below) actually pin: it
        // extracts the presented cert's SPKI and compares it byte-for-byte
        // against `--coordinator-pubkey`, so the generate side here and the
        // verify side must agree on the same key material and encoding —
        // see `identity_cert`.
        let (cert_der, key_der) = identity_cert(keypair)?;

        // Mutual auth (ADR 0079 A1): require + verify a client cert unless the
        // operator opted into legacy no-client-auth for the transition.
        let builder = rustls::ServerConfig::builder_with_provider(ring_provider())
            .with_safe_default_protocol_versions()
            .map_err(|e| TrainError::other(format!("TLS config: {e}")))?;
        let mut server_crypto = if allow_legacy {
            builder.with_no_client_auth()
        } else {
            builder.with_client_cert_verifier(Arc::new(MeshClientVerifier))
        }
        .with_single_cert(vec![cert_der], key_der.into())
        .map_err(|e| TrainError::other(format!("TLS config: {e}")))?;
        server_crypto.alpn_protocols = vec![b"blut-p2p".to_vec()];

        let mut config = ServerConfig::with_crypto(Arc::new(
            quinn::crypto::rustls::QuicServerConfig::try_from(server_crypto)
                .map_err(|e| TrainError::other(format!("QUIC server config: {e}")))?,
        ));
        config.transport_config(transport_config());
        Ok(config)
    }
}
