// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! QUIC transport layer for P2P task dispatch.
//!
//! The coordinator runs a [`P2pServer`] that accepts peer connections.
//! Peers connect via [`P2pClient`]. Messages are serialized as
//! length-prefixed JSON over QUIC bidirectional streams.
//!
//! Wire protocol per stream:
//!   1. Sender writes: [4-byte LE length][JSON payload]
//!   2. Receiver reads: [4-byte LE length][JSON payload]
//!   3. Stream is closed after the exchange.
//!
//! Authentication: the peer sends its Ed25519 pubkey in the initial
//! handshake message. The coordinator verifies it against the registry.

use std::sync::Arc;
use std::time::Duration;

use quinn::Connection as QuinnConnection;
use serde::{Deserialize, Serialize};
// write_all/read_exact are inherent on quinn streams, no trait import needed.

use crate::error::TrainError;
use crate::framework::artifact::ContentHash;
use crate::framework::execution::ExecutionFailure;
use crate::p2p::peer::{PeerCapabilities, PeerId};
use crate::p2p::task::{TaskManifest, TaskResult};
use crate::p2p::trust::TrustLevel;

mod blob;
mod client;
mod server;
mod tls;

pub use blob::{recv_blob, recv_blob_deduped, send_blob, send_blob_deduped};
pub(crate) use blob::{recv_blob_deduped_on, send_blob_deduped_on};
pub use client::P2pClient;
pub use server::P2pServer;
pub(crate) use tls::tls_authenticated_pubkey;

/// Messages exchanged between coordinator and peer over QUIC streams.
///
/// Non-exhaustive: the protocol gains messages over time (`Goodbye` arrived in
/// 0.2.0-alpha.2), and a peer must already treat an unknown message as an
/// error, so code outside this crate should too.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[non_exhaustive]
pub enum WireMessage {
    /// Peer → Coordinator: initial handshake with identity.
    Handshake {
        pubkey: [u8; 32],
        x25519_pub: [u8; 32],
        capabilities: PeerCapabilities,
    },
    /// Coordinator → Peer: authentication result.
    HandshakeAck { peer_id: PeerId, trust: TrustLevel },
    /// Coordinator → Peer: a task to execute.
    Task(TaskManifest),
    /// Peer → Coordinator: task result.
    Result(TaskResult),
    /// Peer → Coordinator: typed terminal failure. This preserves cookbook
    /// failure identity instead of flattening it into `Error { message }`.
    ExecutionFailed {
        task_id: String,
        failure: ExecutionFailure,
    },
    /// Peer → Coordinator: peer observed cancellation before producing output.
    ExecutionCancelled { task_id: String, reason: String },
    /// Coordinator → Peer: cancel a running task.
    Cancel { task_id: String },
    /// Either direction: error message.
    Error { message: String },
    /// Either direction: start of an artifact-bundle blob side-stream, keyed by
    /// `task_id`. The blob bytes follow in `BundleBlobChunk` frames and end with
    /// `BundleBlobEnd`. `total_len`/`blob_sha256` let the receiver size + verify
    /// (the `p2p::bundle` layer owns the per-file verification).
    BundleBlobBegin {
        task_id: String,
        dir: crate::p2p::bundle::BlobDir,
        total_len: u64,
        blob_sha256: ContentHash,
    },
    /// Either direction: one chunk of a bundle blob. `bytes.len()` stays under
    /// `CHUNK_MAX` so the JSON-framed message stays under the 64 MiB recv cap.
    BundleBlobChunk {
        task_id: String,
        dir: crate::p2p::bundle::BlobDir,
        seq: u32,
        bytes: Vec<u8>,
    },
    /// Either direction: end of a bundle blob side-stream.
    BundleBlobEnd {
        task_id: String,
        dir: crate::p2p::bundle::BlobDir,
    },
    /// Coordinator → Peer: the session is over and the peer should close and
    /// exit. Sent on a reliable stream before the QUIC close, because the
    /// CONNECTION_CLOSE frame itself is not retransmitted: if it is lost and the
    /// coordinator process has exited, the peer would otherwise wait out the
    /// idle timeout. A peer that predates this variant fails to decode it and
    /// ends its loop, which is also an exit.
    Goodbye { reason: String },
}

/// What a worker can receive between tasks.
#[derive(Clone, Debug)]
pub enum PeerInbound {
    /// A task to execute.
    Task(Box<TaskManifest>),
    /// The coordinator ended the session in order.
    Goodbye(String),
    /// A cancel for a task that is not running here (late or duplicate).
    StrayCancel(String),
}

/// QUIC idle timeout for every P2P connection: a connection that hears nothing
/// from its peer for this long is closed with `timed out`. This is also the
/// bound on an unanswered dial (no QUIC response at all).
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Keep-alive PING interval. Without it an idle session (a worker waiting for
/// tasks) is torn down after [`IDLE_TIMEOUT`] even though both ends are alive,
/// and a session that loses connectivity mid-transfer does not send anything
/// for long stretches (PTO backoff) once the path heals, so the idle timer
/// fires first. A PING every few seconds both keeps the session up and probes
/// a healed path promptly.
pub const KEEP_ALIVE_INTERVAL: Duration = Duration::from_secs(5);

/// Bound on the application-level handshake (`Handshake` / `HandshakeAck`)
/// after QUIC connects, so a client that completes QUIC but never speaks cannot
/// hold an accept loop (keep-alives would otherwise keep it from idling out).
pub const HANDSHAKE_MESSAGE_TIMEOUT: Duration = Duration::from_secs(10);

/// Bound on an orderly close: how long [`end_session`] waits for the peer to
/// acknowledge `Goodbye`, and how long [`P2pServer::drain`] waits for closes
/// to be sent before the process may exit.
pub const CLOSE_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/// QUIC application close code for an orderly end of session.
pub const SESSION_DONE: u32 = 0x5d;

/// Environment variable that selects the QUIC congestion controller.
pub const CONGESTION_ENV: &str = "BLUT_P2P_CONGESTION";

/// The QUIC congestion controller P2P endpoints use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Congestion {
    /// quinn's default, loss-based. Collapses on lossy long paths: on a real
    /// Australia-to-Germany path, 1 MiB each way took 12 s clean, 87-145 s
    /// at 1% random loss, and did not finish in 300 s at 5%.
    Cubic,
    /// Model-based, so random loss is not read as congestion: the same path
    /// took 10.4 s clean, 11.3 s at 1% and 14.2 s at 5%. quinn marks its BBR
    /// experimental, which is why it is opt-in.
    Bbr,
}

/// The controller selected by [`CONGESTION_ENV`]: unset or `cubic` is
/// [`Congestion::Cubic`], `bbr` is [`Congestion::Bbr`]; anything else is an
/// error, so a typo never silently runs the default.
pub fn congestion_from_env() -> Result<Congestion, TrainError> {
    match std::env::var(CONGESTION_ENV) {
        Err(_) => Ok(Congestion::Cubic),
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "cubic" => Ok(Congestion::Cubic),
            "bbr" => Ok(Congestion::Bbr),
            other => Err(TrainError::other(format!(
                "{CONGESTION_ENV}={other:?}: expected `cubic` (default) or `bbr`"
            ))),
        },
    }
}

/// The transport parameters every P2P endpoint uses (server and client).
fn transport_config() -> Arc<quinn::TransportConfig> {
    let mut t = quinn::TransportConfig::default();
    // 30 s is well inside the QUIC varint range, so this cannot fail.
    t.max_idle_timeout(quinn::IdleTimeout::try_from(IDLE_TIMEOUT).ok());
    t.keep_alive_interval(Some(KEEP_ALIVE_INTERVAL));
    // The CLI validates the variable before any endpoint exists; a library
    // caller that skipped that gets the default rather than a panic here.
    if matches!(congestion_from_env(), Ok(Congestion::Bbr)) {
        t.congestion_controller_factory(Arc::new(quinn::congestion::BbrConfig::default()));
    }
    Arc::new(t)
}

/// Why a connection ended, in words an operator can act on. `None` while the
/// connection is still open.
pub fn connection_end_reason(conn: &QuinnConnection) -> Option<String> {
    conn.close_reason().map(|e| connection_end_reason_of(&e))
}

/// [`connection_end_reason`] for an already-extracted close reason.
pub fn connection_end_reason_of(e: &quinn::ConnectionError) -> String {
    match e {
        quinn::ConnectionError::TimedOut => format!(
            "timed out: nothing heard from the other side for {}s (QUIC idle \
             timeout) — a network partition, a crashed process, or UDP blocked",
            IDLE_TIMEOUT.as_secs()
        ),
        quinn::ConnectionError::ApplicationClosed(c) => format!(
            "closed by the other side (code {}, reason {:?})",
            c.error_code,
            String::from_utf8_lossy(&c.reason)
        ),
        other => other.to_string(),
    }
}

/// End a session in order from the coordinator side: send `Goodbye` on a
/// reliable stream, wait (at most [`CLOSE_DRAIN_TIMEOUT`]) until the peer has
/// received it, then close with [`SESSION_DONE`]. Best-effort and bounded: a
/// peer that is already gone costs at most the drain timeout.
pub async fn end_session(conn: &QuinnConnection, reason: &str) {
    let goodbye = async {
        let mut stream = conn.open_uni().await.ok()?;
        send_message(
            &mut stream,
            &WireMessage::Goodbye {
                reason: reason.to_string(),
            },
        )
        .await
        .ok()?;
        // Resolves once the peer has acknowledged every byte of the stream.
        stream.stopped().await.ok()
    };
    let _ = tokio::time::timeout(CLOSE_DRAIN_TIMEOUT, goodbye).await;
    conn.close(SESSION_DONE.into(), reason.as_bytes());
}

/// Terminal reply for one dispatched P2P task. The coordinator adapter maps
/// this directly into the canonical execution lifecycle.
#[derive(Clone, Debug)]
pub enum TaskReply {
    Succeeded(TaskResult),
    Failed {
        task_id: String,
        failure: ExecutionFailure,
    },
    Cancelled {
        task_id: String,
        reason: String,
    },
}

/// Max plaintext bytes per [`WireMessage::BundleBlobChunk`]. Stays well under
/// the 64 MiB `recv_message` cap with headroom for JSON array framing (a `u8`
/// serializes to up to 4 JSON bytes `"255,"`), so a chunk's JSON form fits.
pub const CHUNK_MAX: usize = 12 * 1024 * 1024;

/// Default hard ceiling on a single bundle blob a peer will accept (16 GiB).
/// `recv_blob` rejects a `total_len` above this before any chunk is read, so a
/// sender-declared length can't be a memory-exhaustion lever. Callers with a
/// tighter resource budget pass their own cap.
pub const MAX_BLOB_SIZE: u64 = 16 * 1024 * 1024 * 1024;

/// Write a length-prefixed JSON message to a QUIC stream.
async fn send_message(stream: &mut quinn::SendStream, msg: &WireMessage) -> Result<(), TrainError> {
    let json = serde_json::to_vec(msg)
        .map_err(|e| TrainError::other(format!("serialize message: {e}")))?;
    let len = (json.len() as u32).to_le_bytes();
    stream
        .write_all(&len)
        .await
        .map_err(|e| TrainError::other(format!("write length: {e}")))?;
    stream
        .write_all(&json)
        .await
        .map_err(|e| TrainError::other(format!("write payload: {e}")))?;
    stream
        .finish()
        .map_err(|e| TrainError::other(format!("finish stream: {e}")))?;
    Ok(())
}

/// Read a length-prefixed JSON message from a QUIC stream.
async fn recv_message(stream: &mut quinn::RecvStream) -> Result<WireMessage, TrainError> {
    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .await
        .map_err(|e| TrainError::other(format!("read length: {e}")))?;
    let len = u32::from_le_bytes(len_buf) as usize;
    if len > 64 * 1024 * 1024 {
        return Err(TrainError::other(format!("message too large: {len} bytes")));
    }
    let mut buf = vec![0u8; len];
    stream
        .read_exact(&mut buf)
        .await
        .map_err(|e| TrainError::other(format!("read payload: {e}")))?;
    serde_json::from_slice(&buf).map_err(|e| TrainError::other(format!("deserialize message: {e}")))
}

#[cfg(test)]
mod pinned_verifier_tests;
