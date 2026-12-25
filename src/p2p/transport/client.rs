// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! [`P2pClient`]: the peer side, which dials a coordinator and exchanges messages.

use std::net::SocketAddr;
use std::sync::Arc;

use quinn::{Connection as QuinnConnection, Endpoint};
// write_all/read_exact are inherent on quinn streams, no trait import needed.

use crate::error::TrainError;
use crate::framework::execution::ExecutionFailure;
use crate::p2p::crypto::KeyPair;
use crate::p2p::peer::{PeerCapabilities, PeerId};
use crate::p2p::task::{TaskManifest, TaskResult};

use super::tls::{
    AdvertisedX25519, InsecureVerifier, PinMismatch, PinnedVerifier, identity_cert, ring_provider,
};
use super::{
    HANDSHAKE_MESSAGE_TIMEOUT, IDLE_TIMEOUT, PeerInbound, WireMessage, recv_message, send_message,
    transport_config,
};

/// P2P QUIC client — runs on a peer, connects to the coordinator.
pub struct P2pClient {
    keypair: Arc<KeyPair>,
    /// Expected Ed25519 public key of the coordinator (for TLS cert pinning).
    coordinator_pubkey: Option<[u8; 32]>,
    /// Expected X25519 key of the coordinator, checked against the one its
    /// pinned cert publishes. Results are sealed to this key, so a wrong one
    /// means work whose output nobody can open.
    coordinator_x25519: Option<[u8; 32]>,
    /// What the handshake says this peer has.
    capabilities: PeerCapabilities,
}

impl P2pClient {
    /// Create a new P2P client.
    pub fn new(keypair: Arc<KeyPair>) -> Self {
        Self {
            keypair,
            coordinator_pubkey: None,
            coordinator_x25519: None,
            capabilities: PeerCapabilities::default(),
        }
    }

    /// Create a new P2P client with coordinator pubkey pinning.
    /// The client will reject connections from servers whose TLS cert
    /// doesn't match the expected coordinator identity.
    pub fn with_coordinator_pin(keypair: Arc<KeyPair>, coordinator_pubkey: [u8; 32]) -> Self {
        Self {
            keypair,
            coordinator_pubkey: Some(coordinator_pubkey),
            coordinator_x25519: None,
            capabilities: PeerCapabilities::default(),
        }
    }

    /// Pin both halves of the coordinator's public key: the Ed25519 identity
    /// (checked against its TLS cert) and the X25519 key results are sealed
    /// to (checked against the key that cert publishes, when it publishes
    /// one). A mismatch in either refuses the connection before any work.
    pub fn with_coordinator_keys(
        keypair: Arc<KeyPair>,
        coordinator_pubkey: [u8; 32],
        coordinator_x25519: [u8; 32],
    ) -> Self {
        Self {
            keypair,
            coordinator_pubkey: Some(coordinator_pubkey),
            coordinator_x25519: Some(coordinator_x25519),
            capabilities: PeerCapabilities::default(),
        }
    }

    /// Send `capabilities` in the handshake (a test of what the server
    /// accepts).
    #[cfg(test)]
    pub(crate) fn with_capabilities(mut self, capabilities: PeerCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Connect to a coordinator and perform the handshake.
    /// Returns the connection handle and the assigned peer ID.
    pub async fn connect(
        &self,
        coordinator_addr: SocketAddr,
    ) -> Result<(QuinnConnection, PeerId), TrainError> {
        let pin_mismatch = Arc::new(std::sync::Mutex::new(None));
        let advertised_x25519: AdvertisedX25519 = Arc::new(std::sync::Mutex::new(None));
        let client_config = Self::make_client_config(
            &self.keypair,
            self.coordinator_pubkey,
            pin_mismatch.clone(),
            advertised_x25519.clone(),
        )?;
        let bind: SocketAddr = if coordinator_addr.is_ipv6() {
            (std::net::Ipv6Addr::UNSPECIFIED, 0).into()
        } else {
            (std::net::Ipv4Addr::UNSPECIFIED, 0).into()
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "the p2p QUIC client, an EGRESS entry (export::surfaces)"
        )]
        let mut endpoint = Endpoint::client(bind)
            .map_err(|e| TrainError::other(format!("create client endpoint: {e}")))?;
        endpoint.set_default_client_config(client_config);

        let conn = endpoint
            .connect(coordinator_addr, "blut-p2p")
            .map_err(|e| TrainError::other(format!("connect: {e}")))?
            .await
            .map_err(|e| {
                let presented = *pin_mismatch.lock().unwrap_or_else(|p| p.into_inner());
                TrainError::other(describe_dial_error(
                    coordinator_addr,
                    &e,
                    self.coordinator_pubkey,
                    presented,
                ))
            })?;

        let advertised = *advertised_x25519.lock().unwrap_or_else(|p| p.into_inner());
        if let (Some(expected), Some(advertised)) = (self.coordinator_x25519, advertised)
            && expected != advertised
        {
            conn.close(0u32.into(), b"x25519 pin mismatch");
            return Err(TrainError::other(format!(
                "coordinator {coordinator_addr} proved the pinned identity, but its sealing \
                 (X25519) key is {} while the second half of --coordinator-pubkey is {}. \
                 Results would be sealed to a key the coordinator cannot open; copy the whole \
                 `pubkey` line from `blut p2p keys show` on the coordinator",
                faster_hex::hex_string(&advertised),
                faster_hex::hex_string(&expected),
            )));
        }

        // Send handshake, read ack — bounded (HANDSHAKE_MESSAGE_TIMEOUT).
        let handshake = WireMessage::Handshake {
            pubkey: self.keypair.verifying.to_bytes(),
            x25519_pub: self.keypair.x25519_public.to_bytes(),
            capabilities: self.capabilities.clone(),
        };
        let msg = tokio::time::timeout(HANDSHAKE_MESSAGE_TIMEOUT, async {
            let mut stream = conn
                .open_uni()
                .await
                .map_err(|e| TrainError::other(format!("open handshake stream: {e}")))?;
            send_message(&mut stream, &handshake).await?;
            let mut ack_stream = conn
                .accept_uni()
                .await
                .map_err(|e| TrainError::other(format!("accept ack stream: {e}")))?;
            recv_message(&mut ack_stream).await
        })
        .await
        .map_err(|_| {
            TrainError::other(format!(
                "coordinator {coordinator_addr} accepted the QUIC connection but sent \
                 no handshake reply within {}s",
                HANDSHAKE_MESSAGE_TIMEOUT.as_secs()
            ))
        })??;
        let peer_id = match msg {
            WireMessage::HandshakeAck { peer_id, trust } => {
                tracing::info!(
                    "handshake with {coordinator_addr} complete: it knows this node as {} \
                     (trust: {})",
                    peer_id,
                    trust.label()
                );
                peer_id
            }
            WireMessage::Error { message } => {
                return Err(TrainError::other(format!("handshake rejected: {message}")));
            }
            other => return Err(TrainError::other(format!("unexpected ack: {other:?}"))),
        };

        Ok((conn, peer_id))
    }

    /// Wait for the next message a worker acts on between tasks: a task, an
    /// orderly `Goodbye`, or a cancel for a task that is not running.
    pub async fn recv_inbound(conn: &QuinnConnection) -> Result<PeerInbound, TrainError> {
        let mut stream = conn
            .accept_uni()
            .await
            .map_err(|e| TrainError::other(format!("accept task stream: {e}")))?;
        match recv_message(&mut stream).await? {
            WireMessage::Task(task) => Ok(PeerInbound::Task(Box::new(task))),
            WireMessage::Goodbye { reason } => Ok(PeerInbound::Goodbye(reason)),
            WireMessage::Cancel { task_id } => Ok(PeerInbound::StrayCancel(task_id)),
            other => Err(TrainError::other(format!("unexpected message: {other:?}"))),
        }
    }

    /// Wait for a task from the coordinator.
    pub async fn recv_task(conn: &QuinnConnection) -> Result<TaskManifest, TrainError> {
        let mut stream = conn
            .accept_uni()
            .await
            .map_err(|e| TrainError::other(format!("accept task stream: {e}")))?;
        match recv_message(&mut stream).await? {
            WireMessage::Task(task) => Ok(task),
            WireMessage::Cancel { task_id } => {
                Err(TrainError::other(format!("cancelled: {task_id}")))
            }
            other => Err(TrainError::other(format!("unexpected message: {other:?}"))),
        }
    }

    /// Send a result back to the coordinator.
    pub async fn send_result(
        conn: &QuinnConnection,
        result: &TaskResult,
    ) -> Result<(), TrainError> {
        let mut stream = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open result stream: {e}")))?;
        send_message(&mut stream, &WireMessage::Result(result.clone())).await
    }

    /// Send a structured task failure back to the coordinator.
    pub async fn send_execution_failure(
        conn: &QuinnConnection,
        task_id: &str,
        failure: &ExecutionFailure,
    ) -> Result<(), TrainError> {
        let mut stream = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open execution-failure stream: {e}")))?;
        send_message(
            &mut stream,
            &WireMessage::ExecutionFailed {
                task_id: task_id.to_string(),
                failure: failure.clone(),
            },
        )
        .await
    }

    /// Send a cancellation acknowledgement back to the coordinator.
    pub async fn send_execution_cancelled(
        conn: &QuinnConnection,
        task_id: &str,
        reason: &str,
    ) -> Result<(), TrainError> {
        let mut stream = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open execution-cancel stream: {e}")))?;
        send_message(
            &mut stream,
            &WireMessage::ExecutionCancelled {
                task_id: task_id.to_string(),
                reason: reason.to_string(),
            },
        )
        .await
    }

    /// Send an error to the coordinator.
    pub async fn send_error(conn: &QuinnConnection, message: &str) -> Result<(), TrainError> {
        let mut stream = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open error stream: {e}")))?;
        send_message(
            &mut stream,
            &WireMessage::Error {
                message: message.to_string(),
            },
        )
        .await
    }

    pub(super) fn make_client_config(
        keypair: &KeyPair,
        coordinator_pubkey: Option<[u8; 32]>,
        pin_mismatch: PinMismatch,
        advertised_x25519: AdvertisedX25519,
    ) -> Result<quinn::ClientConfig, TrainError> {
        // If a coordinator pubkey is provided, pin it — reject connections
        // from servers whose TLS cert doesn't match. Otherwise accept any
        // cert (the Ed25519 handshake authenticates the peer).
        let verifier: Arc<dyn rustls::client::danger::ServerCertVerifier> =
            if let Some(pubkey) = coordinator_pubkey {
                Arc::new(PinnedVerifier {
                    expected_pubkey: pubkey,
                    mismatch: pin_mismatch,
                    advertised_x25519,
                })
            } else {
                Arc::new(InsecureVerifier)
            };

        // Present OUR identity cert (ADR 0079 A1) so a mutual-auth server can
        // bind our PeerId to the TLS-proven key. Derived from our Ed25519
        // identity via the same `identity_cert` the server uses, so the SPKI
        // the server extracts equals our `keypair.verifying`.
        let (cert_der, key_der) = identity_cert(keypair)?;
        let mut crypto = rustls::ClientConfig::builder_with_provider(ring_provider())
            .with_safe_default_protocol_versions()
            .map_err(|e| TrainError::other(format!("TLS client config: {e}")))?
            .dangerous()
            .with_custom_certificate_verifier(verifier)
            .with_client_auth_cert(vec![cert_der], key_der.into())
            .map_err(|e| TrainError::other(format!("TLS client cert: {e}")))?;
        crypto.alpn_protocols = vec![b"blut-p2p".to_vec()];

        let mut config = quinn::ClientConfig::new(Arc::new(
            quinn::crypto::rustls::QuicClientConfig::try_from(crypto)
                .map_err(|e| TrainError::other(format!("QUIC client config: {e}")))?,
        ));
        config.transport_config(transport_config());
        Ok(config)
    }
}

/// Turn a failed dial into an error an operator can act on.
pub(super) fn describe_dial_error(
    addr: SocketAddr,
    e: &quinn::ConnectionError,
    pinned: Option<[u8; 32]>,
    presented: Option<Option<[u8; 32]>>,
) -> String {
    if let (Some(pinned), Some(presented)) = (pinned, presented) {
        let presented = match presented {
            Some(k) => faster_hex::hex_string(&k),
            None => "a non-Ed25519 key".to_string(),
        };
        return format!(
            "the node at {addr} is not the one you pinned (--coordinator-pubkey, or the \
             key in --seed): it presented Ed25519 key {presented}, the pin is {}. Copy \
             the pubkey from `blut p2p keys show` on that node (the first 64 hex \
             characters are the Ed25519 part)",
            faster_hex::hex_string(&pinned)
        );
    }
    if matches!(e, quinn::ConnectionError::TimedOut) {
        return format!(
            "no QUIC response from {addr} within {}s. Check that the coordinator is \
             running and listening on that address and port, and that UDP port {} \
             is reachable (firewalls and NAT often pass TCP but drop UDP)",
            IDLE_TIMEOUT.as_secs(),
            addr.port()
        );
    }
    format!("QUIC handshake with {addr}: {e}")
}
