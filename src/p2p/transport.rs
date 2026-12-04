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

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use quinn::{Connection as QuinnConnection, Endpoint, ServerConfig};
use serde::{Deserialize, Serialize};
// write_all/read_exact are inherent on quinn streams, no trait import needed.
use tokio::sync::RwLock;

use crate::error::TrainError;
use crate::framework::artifact::ContentHash;
use crate::framework::execution::ExecutionFailure;
use crate::p2p::bundle::BlobDir;
use crate::p2p::crypto::KeyPair;
use crate::p2p::peer::{PeerCapabilities, PeerId, PeerInfo};
use crate::p2p::registry::PeerRegistry;
use crate::p2p::task::{TaskManifest, TaskResult};
use crate::p2p::trust::TrustLevel;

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

/// Send a bundle blob over a sequence of fresh uni streams: one `BundleBlobBegin`,
/// then `BundleBlobChunk` frames of ≤ `CHUNK_MAX` plaintext bytes, then a
/// `BundleBlobEnd`. Each frame is its own length-prefixed message (one per uni
/// stream), so no single message exceeds the 64 MiB recv cap. The `pack` is the
/// plaintext from `bundle()`; encryption (if any) is applied per-chunk by the
/// caller before handing bytes here — this layer is framing only.
pub async fn send_blob(
    conn: &QuinnConnection,
    task_id: &str,
    dir: BlobDir,
    pack: &[u8],
) -> Result<(), TrainError> {
    let blob_sha256 = ContentHash::of_bytes(pack);
    {
        let mut s = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open blob-begin stream: {e}")))?;
        send_message(
            &mut s,
            &WireMessage::BundleBlobBegin {
                task_id: task_id.to_string(),
                dir,
                total_len: pack.len() as u64,
                blob_sha256,
            },
        )
        .await?;
    }
    for (seq, chunk) in pack.chunks(CHUNK_MAX).enumerate() {
        let seq = u32::try_from(seq)
            .map_err(|_| TrainError::other("blob has too many chunks (seq overflow)"))?;
        let s = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open blob-chunk stream: {e}")))?;
        // Held until the peer has acknowledged the chunk: if this transfer is
        // abandoned (the caller's deadline fires), the guard resets the stream
        // so the unsent megabytes are dropped instead of being transmitted for
        // nobody — a backlog that also held the connection's CLOSE frame behind
        // congestion control, leaving the worker to wait out the idle timeout.
        let mut guard = ResetOnDrop(Some(s));
        let stream = guard
            .0
            .as_mut()
            .expect("guard holds the stream until acked");
        send_message(
            stream,
            &WireMessage::BundleBlobChunk {
                task_id: task_id.to_string(),
                dir,
                seq,
                bytes: chunk.to_vec(),
            },
        )
        .await?;
        // `Some(code)`: the receiver stopped the stream. quinn does that when a
        // receiver drops a stream it has read the whole message from but not
        // yet seen FIN on, so it is not a failure; the receiver's own reply
        // says whether the blob was accepted. Only a lost connection is.
        if let Err(e) = stream.stopped().await {
            return Err(TrainError::other(format!("blob chunk {seq}: {e}")));
        }
        guard.0 = None;
    }
    {
        let mut s = conn
            .open_uni()
            .await
            .map_err(|e| TrainError::other(format!("open blob-end stream: {e}")))?;
        send_message(
            &mut s,
            &WireMessage::BundleBlobEnd {
                task_id: task_id.to_string(),
                dir,
            },
        )
        .await?;
    }
    Ok(())
}

/// A send stream that is reset when dropped while still holding it (see the
/// chunk loop in [`send_blob`]). Resetting discards data quinn has buffered
/// but not yet sent, even after `finish`.
struct ResetOnDrop(Option<quinn::SendStream>);

impl Drop for ResetOnDrop {
    fn drop(&mut self) {
        if let Some(mut stream) = self.0.take() {
            let _ = stream.reset(SESSION_DONE.into());
        }
    }
}

/// Receive a bundle blob sent by `send_blob`: accept uni streams, expect a
/// `BundleBlobBegin` for `task_id`, accumulate in-order `BundleBlobChunk`s until
/// `BundleBlobEnd`, then verify the reassembled length + SHA-256 against the
/// `Begin` header. Returns the plaintext pack for `bundle::unbundle`.
///
/// Chunk ordering is enforced by `seq` (reject a gap/reorder) and the buffer is
/// bounded both by `max_blob_size` (the declared `total_len` is rejected up
/// front if it exceeds the cap) and against `total_len` DURING accumulation, so
/// a dropped, duplicated, or oversized stream can't silently corrupt the pack or
/// OOM the receiver — the `p2p::bundle` layer then does the per-file +
/// whole-artifact verification.
///
/// # Caller contract
/// - **Wrap in a timeout.** This loops on `accept_uni` and will hang if the
///   sender crashes mid-transfer; the caller must bound it (e.g.
///   `tokio::time::timeout`).
/// - **Tear down the connection on `Err`.** On a mid-transfer error, unconsumed
///   blob streams remain in the connection's `accept_uni` queue, so the
///   connection is left in an undefined state and must be closed, not reused.
/// - Assumes no OTHER uni-stream traffic on this connection during the
///   transfer (it consumes every accepted uni stream); the dispatch protocol
///   uses one connection per task leg, which holds.
pub async fn recv_blob(
    conn: &QuinnConnection,
    expect_task_id: &str,
    expect_dir: BlobDir,
    max_blob_size: u64,
) -> Result<Vec<u8>, TrainError> {
    let mut pack: Vec<u8> = Vec::new();
    let mut header: Option<(u64, ContentHash)> = None;
    let mut next_seq: u32 = 0;
    loop {
        let mut s = conn
            .accept_uni()
            .await
            .map_err(|e| TrainError::other(format!("accept blob stream: {e}")))?;
        match recv_message(&mut s).await? {
            WireMessage::BundleBlobBegin {
                task_id,
                dir,
                total_len,
                blob_sha256,
            } => {
                if task_id != expect_task_id || dir != expect_dir {
                    return Err(TrainError::other("blob begin: task_id/dir mismatch"));
                }
                if header.is_some() {
                    return Err(TrainError::other("duplicate BundleBlobBegin"));
                }
                // Hard memory ceiling: reject an oversized declared length BEFORE
                // accepting any chunks, so `total_len` (sender-controlled) can't be
                // a multi-GiB OOM lever even within the timeout window.
                if total_len > max_blob_size {
                    return Err(TrainError::other(format!(
                        "blob total_len {total_len} exceeds max_blob_size {max_blob_size}"
                    )));
                }
                // Deliberately NOT pre-reserving `total_len`: that would let a
                // sender allocate the full (under-cap) size upfront without ever
                // sending it. The buffer grows chunk-by-chunk, bounded below.
                header = Some((total_len, blob_sha256));
            }
            WireMessage::BundleBlobChunk {
                task_id,
                dir,
                seq,
                bytes,
            } => {
                if task_id != expect_task_id || dir != expect_dir {
                    return Err(TrainError::other("blob chunk: task_id/dir mismatch"));
                }
                let (total_len, _) =
                    header.ok_or_else(|| TrainError::other("BundleBlobChunk before Begin"))?;
                if seq != next_seq {
                    return Err(TrainError::other(format!(
                        "blob chunk out of order: got seq {seq}, want {next_seq}"
                    )));
                }
                // Bound the buffer DURING accumulation (not just at End) so a
                // malicious sender can't OOM the receiver by pushing chunks past
                // the declared total_len. Also cap a single chunk at CHUNK_MAX.
                if bytes.len() > CHUNK_MAX {
                    return Err(TrainError::other(format!(
                        "blob chunk too large: {} > {CHUNK_MAX}",
                        bytes.len()
                    )));
                }
                if pack.len() as u64 + bytes.len() as u64 > total_len {
                    return Err(TrainError::other("blob chunks exceed declared total_len"));
                }
                next_seq += 1;
                pack.extend_from_slice(&bytes);
            }
            WireMessage::BundleBlobEnd { task_id, dir } => {
                if task_id != expect_task_id || dir != expect_dir {
                    return Err(TrainError::other("blob end: task_id/dir mismatch"));
                }
                let (total_len, sha) =
                    header.ok_or_else(|| TrainError::other("BundleBlobEnd before Begin"))?;
                if pack.len() as u64 != total_len {
                    return Err(TrainError::other(format!(
                        "blob length {} != declared {total_len}",
                        pack.len()
                    )));
                }
                if ContentHash::of_bytes(&pack) != sha {
                    return Err(TrainError::other("blob sha256 mismatch on reassembly"));
                }
                return Ok(pack);
            }
            other => {
                return Err(TrainError::other(format!(
                    "unexpected message during blob transfer: {other:?}"
                )));
            }
        }
    }
}

// ── Deduped + resumable blob transfer (ADR 0067 T4.1 · D1.1) ──────────────────

/// Cap on a control frame (the index / needed-set) before allocation.
const MAX_CONTROL_FRAME: usize = 16 * 1024 * 1024;

/// Length-prefixed write: `[u32-le len][bytes]`.
async fn write_lp(stream: &mut quinn::SendStream, bytes: &[u8]) -> Result<(), TrainError> {
    stream
        .write_all(&(bytes.len() as u32).to_le_bytes())
        .await
        .map_err(|e| TrainError::other(format!("write lp len: {e}")))?;
    stream
        .write_all(bytes)
        .await
        .map_err(|e| TrainError::other(format!("write lp body: {e}")))
}

/// Bound one read by `stall` (None = unbounded, the caller's own deadline
/// applies). A peer that goes quiet mid-transfer fails here instead of holding
/// the transfer open until an outer deadline that may be hours away.
async fn within_stall<T>(
    stall: Option<Duration>,
    what: &str,
    fut: impl std::future::Future<Output = Result<T, TrainError>>,
) -> Result<T, TrainError> {
    match stall {
        None => fut.await,
        Some(limit) => tokio::time::timeout(limit, fut).await.map_err(|_| {
            TrainError::other(format!(
                "peer stalled: nothing received for {}s while reading {what}",
                limit.as_secs()
            ))
        })?,
    }
}

/// Length-prefixed read, capped before allocation, each read bounded by
/// `stall` when given.
async fn read_lp_stalled(
    stream: &mut quinn::RecvStream,
    cap: usize,
    stall: Option<Duration>,
) -> Result<Vec<u8>, TrainError> {
    let mut len = [0u8; 4];
    within_stall(stall, "a frame length", async {
        stream
            .read_exact(&mut len)
            .await
            .map_err(|e| TrainError::other(format!("read lp len: {e}")))
    })
    .await?;
    let n = u32::from_le_bytes(len) as usize;
    if n > cap {
        return Err(TrainError::other(format!(
            "lp frame too large: {n} > {cap}"
        )));
    }
    let mut buf = vec![0u8; n];
    within_stall(stall, "a frame body", async {
        stream
            .read_exact(&mut buf)
            .await
            .map_err(|e| TrainError::other(format!("read lp body: {e}")))
    })
    .await?;
    Ok(buf)
}

/// Send a blob with dedup + resume (ADR 0079 data plane): publish it into the
/// sender's chunk store, offer the [`crate::p2p::chunkstore::ChunkIndex`] over a bi-stream, and stream
/// back ONLY the chunks the receiver says it's missing. A receiver that already
/// holds chunks (a prior transfer, or a resumed one) requests fewer — so a
/// re-send of unchanged content moves ~0 bytes.
pub async fn send_blob_deduped(
    conn: &QuinnConnection,
    store: &crate::p2p::chunkstore::ChunkStore,
    blob: &[u8],
) -> Result<(), TrainError> {
    let (mut send, mut recv) = conn
        .open_bi()
        .await
        .map_err(|e| TrainError::other(format!("open blob bi-stream: {e}")))?;
    send_blob_deduped_on(&mut send, &mut recv, store, blob, None).await
}

/// The sender half of the deduped transfer over an already-open bi-stream.
/// Shared by [`send_blob_deduped`] and the mesh object plane
/// ([`crate::p2p::objects`]), which runs it after its own request header.
pub(crate) async fn send_blob_deduped_on(
    send: &mut quinn::SendStream,
    recv: &mut quinn::RecvStream,
    store: &crate::p2p::chunkstore::ChunkStore,
    blob: &[u8],
    stall: Option<Duration>,
) -> Result<(), TrainError> {
    let index = store
        .put_blob(blob)
        .map_err(|e| TrainError::other(format!("chunk blob: {e}")))?;

    // 1. Offer the index.
    let idx_bytes = bincode::serialize(&index)
        .map_err(|e| TrainError::other(format!("serialize chunk index: {e}")))?;
    write_lp(send, &idx_bytes).await?;

    // 2. Learn the receiver's missing set.
    let needed_bytes = read_lp_stalled(recv, MAX_CONTROL_FRAME, stall).await?;
    let needed: Vec<u32> = bincode::deserialize(&needed_bytes)
        .map_err(|e| TrainError::other(format!("decode needed set: {e}")))?;
    // Fail fast on an implausible request: a receiver can't need more chunks
    // than the blob has (guards against a bogus/amplifying `needed`).
    if needed.len() > index.chunk_hashes.len() {
        return Err(TrainError::other(format!(
            "receiver requested {} chunks but the blob has {}",
            needed.len(),
            index.chunk_hashes.len()
        )));
    }

    // 3. Stream only those chunks: `[u32-le seq]` then the length-prefixed bytes.
    for &seq in &needed {
        let hash = *index.chunk_hashes.get(seq as usize).ok_or_else(|| {
            TrainError::other(format!("receiver requested out-of-range chunk {seq}"))
        })?;
        let bytes = store
            .get_chunk(hash)
            .map_err(|e| TrainError::other(format!("read chunk: {e}")))?
            .ok_or_else(|| TrainError::other("sender missing a chunk it offered"))?;
        send.write_all(&seq.to_le_bytes())
            .await
            .map_err(|e| TrainError::other(format!("write chunk seq: {e}")))?;
        write_lp(send, &bytes).await?;
    }
    send.finish()
        .map_err(|e| TrainError::other(format!("finish blob stream: {e}")))?;

    // 4. Completion barrier: wait for the receiver's 1-byte ack (it has
    //    reassembled + verified) before returning — so neither side tears the
    //    connection down while stream data is still in flight (esp. the 0-chunk
    //    resend, where the receiver never reads our send half to EOF).
    let mut ack = [0u8; 1];
    within_stall(stall, "the completion ack", async {
        recv.read_exact(&mut ack)
            .await
            .map_err(|e| TrainError::other(format!("read completion ack: {e}")))
    })
    .await?;
    Ok(())
}

/// Receive a deduped blob (companion of [`send_blob_deduped`]). Chunks already
/// in the local `store` are NOT re-fetched; received chunks are hash-verified
/// on store, so a partially-completed transfer resumes cheaply on reconnect.
///
/// Like [`recv_blob`], the caller should wrap this in a timeout: a sender that
/// stalls mid-transfer leaves this awaiting the next chunk until the connection
/// dies or the deadline fires.
pub async fn recv_blob_deduped(
    conn: &QuinnConnection,
    store: &crate::p2p::chunkstore::ChunkStore,
    max_blob_size: u64,
) -> Result<Vec<u8>, TrainError> {
    let (mut send, mut recv) = conn
        .accept_bi()
        .await
        .map_err(|e| TrainError::other(format!("accept blob bi-stream: {e}")))?;
    recv_blob_deduped_on(&mut send, &mut recv, store, max_blob_size, None).await
}

/// The receiver half of the deduped transfer over an already-open bi-stream.
/// With `stall`, every read is bounded: a sender that goes quiet mid-transfer
/// fails the receive instead of holding it open.
pub(crate) async fn recv_blob_deduped_on(
    send: &mut quinn::SendStream,
    recv: &mut quinn::RecvStream,
    store: &crate::p2p::chunkstore::ChunkStore,
    max_blob_size: u64,
    stall: Option<Duration>,
) -> Result<Vec<u8>, TrainError> {
    // 1. Read + validate the offered index.
    let idx_bytes = read_lp_stalled(recv, MAX_CONTROL_FRAME, stall).await?;
    let index: crate::p2p::chunkstore::ChunkIndex = bincode::deserialize(&idx_bytes)
        .map_err(|e| TrainError::other(format!("decode chunk index: {e}")))?;
    index
        .validate()
        .map_err(|e| TrainError::other(format!("chunk index: {e}")))?;
    if index.total_len > max_blob_size {
        return Err(TrainError::other(format!(
            "blob {} exceeds cap {max_blob_size}",
            index.total_len
        )));
    }

    // 2. Reply the positions we're missing (dedup: skip chunks we already hold).
    let missing = store
        .missing(&index)
        .map_err(|e| TrainError::other(format!("compute missing: {e}")))?;
    let needed: Vec<u32> = missing.iter().map(|&i| i as u32).collect();
    // Keep our send half OPEN (don't finish here) — the completion ack rides it.
    write_lp(
        send,
        &bincode::serialize(&needed)
            .map_err(|e| TrainError::other(format!("serialize needed: {e}")))?,
    )
    .await?;

    // 3. Receive exactly the requested chunks; store_chunk verifies each hash.
    //    Track the still-outstanding positions so a sender that sends a chunk
    //    we DIDN'T request (or a DUPLICATE) is rejected — otherwise it could
    //    satisfy a fixed loop count while leaving a real gap, and reassembly
    //    would fail confusingly. Every requested chunk must arrive exactly once.
    let mut outstanding: std::collections::HashSet<usize> = missing.iter().copied().collect();
    while !outstanding.is_empty() {
        let mut seqb = [0u8; 4];
        within_stall(stall, "a chunk header", async {
            recv.read_exact(&mut seqb)
                .await
                .map_err(|e| TrainError::other(format!("read chunk seq: {e}")))
        })
        .await?;
        let seq = u32::from_le_bytes(seqb) as usize;
        if !outstanding.remove(&seq) {
            return Err(TrainError::other(format!(
                "sender sent chunk {seq} that was not outstanding (unrequested or duplicate)"
            )));
        }
        let bytes = read_lp_stalled(recv, CHUNK_MAX, stall).await?;
        // `seq` came from `outstanding` ⊆ the index range, so this is in range.
        store
            .store_chunk(index.chunk_hashes[seq], &bytes)
            .map_err(|e| TrainError::other(format!("store chunk: {e}")))?;
    }

    // 4. Reassemble from local chunks (deduped + freshly received).
    let blob = store
        .reassemble(&index)
        .map_err(|e| TrainError::other(format!("reassemble blob: {e}")))?;

    // 5. Ack completion so the sender returns cleanly (completion barrier).
    send.write_all(&[1u8])
        .await
        .map_err(|e| TrainError::other(format!("write completion ack: {e}")))?;
    send.finish()
        .map_err(|e| TrainError::other(format!("finish ack stream: {e}")))?;
    Ok(blob)
}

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
    fn spawn(peers: Arc<RwLock<PeerRegistry>>) -> Self {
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
    /// exits. Call after [`end_session`] / [`shutdown`](Self::shutdown).
    pub async fn drain(&self, max: Duration) {
        let _ = tokio::time::timeout(max, self.endpoint.wait_idle()).await;
    }

    fn make_server_config(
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

/// Derive a self-signed TLS leaf certificate whose key pair — and therefore
/// whose `SubjectPublicKeyInfo` — IS `keypair`'s Ed25519 identity key,
/// encoded via the fixed RFC 8410 PKCS#8 layout (`ed25519_pkcs8_der`).
/// Shared by [`P2pServer::make_server_config`] (the real QUIC server config)
/// and by unit tests below, so the "generate side" encoding a test exercises
/// is provably the same one production ships — see the note on
/// `PinnedVerifier::verify_server_cert` about generate/verify agreement.
fn identity_cert(
    keypair: &KeyPair,
) -> Result<
    (
        rustls::pki_types::CertificateDer<'static>,
        rustls::pki_types::PrivatePkcs8KeyDer<'static>,
    ),
    TrainError,
> {
    let seed: [u8; 32] = keypair.to_bytes()[..32]
        .try_into()
        .map_err(|_| TrainError::other("KeyPair::to_bytes() did not return >= 32 bytes"))?;
    let pkcs8_der = ed25519_pkcs8_der(&seed);
    let cert_key_pair = rcgen::KeyPair::from_pkcs8_der_and_sign_algo(
        &rustls::pki_types::PrivatePkcs8KeyDer::from(pkcs8_der),
        &rcgen::PKCS_ED25519,
    )
    .map_err(|e| TrainError::other(format!("derive TLS keypair from identity: {e}")))?;
    let names = vec![
        "blut-p2p".to_string(),
        x25519_dns_name(&keypair.x25519_public.to_bytes()),
    ];
    let rcgen_cert = rcgen::CertificateParams::new(names)
        .map_err(|e| TrainError::other(format!("cert params: {e}")))?
        .self_signed(&cert_key_pair)
        .map_err(|e| TrainError::other(format!("generate cert: {e}")))?;
    let cert_der = rcgen_cert.der().clone();
    let key_der = rustls::pki_types::PrivatePkcs8KeyDer::from(cert_key_pair.serialize_der());
    Ok((cert_der, key_der))
}

/// Wrap a raw 32-byte Ed25519 private key seed in the fixed RFC 8410 §7 /
/// Appendix A PKCS#8 v1 DER encoding: a constant 16-byte prefix followed by
/// the 32-byte seed, with no attributes and no embedded public key ("v1,
/// unchecked" — `rcgen` decodes this via ring's
/// `Ed25519KeyPair::from_pkcs8_maybe_unchecked`, which accepts exactly this
/// shape). This lets [`rcgen::KeyPair::from_pkcs8_der_and_sign_algo`] build
/// a TLS certificate key pair directly from a [`KeyPair`]'s Ed25519 identity
/// without pulling in a `pkcs8`-encoding crate for one fixed-format wrapper.
fn ed25519_pkcs8_der(seed: &[u8; 32]) -> Vec<u8> {
    #[rustfmt::skip]
    const PREFIX: [u8; 16] = [
        0x30, 0x2e,                               // SEQUENCE, len 46
        0x02, 0x01, 0x00,                         // INTEGER version = 0
        0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, // AlgorithmIdentifier: OID 1.3.101.112 (id-Ed25519)
        0x04, 0x22,                               // OCTET STRING (outer "privateKey"), len 34
        0x04, 0x20,                               // OCTET STRING (inner CurvePrivateKey), len 32
    ];
    let mut der = Vec::with_capacity(PREFIX.len() + 32);
    der.extend_from_slice(&PREFIX);
    der.extend_from_slice(seed);
    der
}

/// Build the fixed RFC 8410 `SubjectPublicKeyInfo` DER encoding for a raw
/// 32-byte Ed25519 public key: a constant 12-byte prefix followed by the
/// 32-byte key. Used by [`PinnedVerifier::verify_server_cert`] to compare,
/// byte-for-byte, against the SPKI `rustls-webpki` parses out of the peer's
/// presented certificate. This is the public-key half of the SAME encoding
/// `ed25519_pkcs8_der`'s cert embeds, since both sides derive from a
/// `p2p::crypto::KeyPair`'s Ed25519 key — a legitimate coordinator's cert
/// (built by `identity_cert`) therefore matches byte-for-byte, while an
/// attacker's unrelated self-signed cert does not.
fn ed25519_spki_der(pubkey: &[u8; 32]) -> Vec<u8> {
    let mut der = Vec::with_capacity(ED25519_SPKI_PREFIX.len() + 32);
    der.extend_from_slice(&ED25519_SPKI_PREFIX);
    der.extend_from_slice(pubkey);
    der
}

/// The fixed 12-byte RFC 8410 SPKI prefix for an Ed25519 public key. A full
/// Ed25519 SPKI is exactly this prefix followed by the raw 32-byte key (44
/// bytes total).
#[rustfmt::skip]
const ED25519_SPKI_PREFIX: [u8; 12] = [
    0x30, 0x2a,                               // SEQUENCE, len 42
    0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, // AlgorithmIdentifier: OID 1.3.101.112 (id-Ed25519)
    0x03, 0x21, 0x00,                         // BIT STRING, len 33, 0 unused bits
];

/// Recover the raw 32-byte Ed25519 public key from a `SubjectPublicKeyInfo`
/// DER blob, or `None` if it isn't a well-formed Ed25519 SPKI. The inverse of
/// [`ed25519_spki_der`].
fn ed25519_pubkey_from_spki(spki: &[u8]) -> Option<[u8; 32]> {
    let plen = ED25519_SPKI_PREFIX.len();
    if spki.len() != plen + 32 || spki[..plen] != ED25519_SPKI_PREFIX {
        return None;
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(&spki[plen..plen + 32]);
    Some(key)
}

/// The DNS name an identity cert carries to publish its holder's X25519
/// (sealing) key: `x25519-<first 16 bytes>.<last 16 bytes>.blut-p2p.invalid`,
/// hex, split so no label exceeds 63 characters. Only the holder of the cert's
/// Ed25519 key can complete a TLS handshake with it, so a peer that pinned
/// that key can trust the value. `.invalid` can never resolve.
fn x25519_dns_name(x25519_pub: &[u8; 32]) -> String {
    let hex = faster_hex::hex_string(x25519_pub);
    format!("x25519-{}.{}.blut-p2p.invalid", &hex[..32], &hex[32..])
}

/// The X25519 key published by [`x25519_dns_name`], if a cert carries one.
/// Certs from releases before this name existed carry none.
fn x25519_from_dns_names<'a>(names: impl Iterator<Item = &'a str>) -> Option<[u8; 32]> {
    names.into_iter().find_map(|name| {
        let rest = name
            .strip_prefix("x25519-")?
            .strip_suffix(".blut-p2p.invalid")?;
        let (first, second) = rest.split_once('.')?;
        if first.len() != 32 || second.len() != 32 {
            return None;
        }
        let mut key = [0u8; 32];
        faster_hex::hex_decode(format!("{first}{second}").as_bytes(), &mut key).ok()?;
        Some(key)
    })
}

/// Extract the Ed25519 identity that TLS mutually authenticated for `conn` —
/// i.e. the public key the peer PROVED it holds the private half of during the
/// handshake (via its client cert + `CertificateVerify`). `None` if the peer
/// presented no cert (legacy peer) or a non-Ed25519 cert. This is the value
/// `accept_peer` binds the handshake-asserted `PeerId` against, closing the
/// self-asserted-identity hole.
pub(crate) fn tls_authenticated_pubkey(conn: &QuinnConnection) -> Option<[u8; 32]> {
    let identity = conn.peer_identity()?;
    let certs = identity
        .downcast::<Vec<rustls::pki_types::CertificateDer<'static>>>()
        .ok()?;
    let leaf = certs.first()?;
    let cert = webpki::EndEntityCert::try_from(leaf).ok()?;
    ed25519_pubkey_from_spki(cert.subject_public_key_info().as_ref())
}

/// P2P QUIC client — runs on a peer, connects to the coordinator.
pub struct P2pClient {
    keypair: Arc<KeyPair>,
    /// Expected Ed25519 public key of the coordinator (for TLS cert pinning).
    coordinator_pubkey: Option<[u8; 32]>,
    /// Expected X25519 key of the coordinator, checked against the one its
    /// pinned cert publishes. Results are sealed to this key, so a wrong one
    /// means work whose output nobody can open.
    coordinator_x25519: Option<[u8; 32]>,
}

impl P2pClient {
    /// Create a new P2P client.
    pub fn new(keypair: Arc<KeyPair>) -> Self {
        Self {
            keypair,
            coordinator_pubkey: None,
            coordinator_x25519: None,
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
        }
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
            capabilities: PeerCapabilities::default(),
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

    fn make_client_config(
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

/// Where [`PinnedVerifier`] records the key a coordinator presented when it did
/// not match the pin (`Some(None)`: not an Ed25519 key), so the dial error can
/// say so instead of surfacing a bare TLS alert.
type PinMismatch = Arc<std::sync::Mutex<Option<Option<[u8; 32]>>>>;

/// Where [`PinnedVerifier`] leaves the X25519 key the pinned cert publishes.
type AdvertisedX25519 = Arc<std::sync::Mutex<Option<[u8; 32]>>>;

/// Turn a failed dial into an error an operator can act on.
fn describe_dial_error(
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

/// TLS cert verifier enforcing `--coordinator-pubkey` pinning.
///
/// SECURITY: `end_entity` is fully attacker-controlled in the MITM threat
/// model this verifier exists to defeat (rogue AP / ARP / DNS spoof
/// terminating the QUIC/TLS handshake), so cert parsing is delegated to
/// `rustls-webpki` — the same hardened DER/X.509 parser rustls's own default
/// verifier uses — rather than hand-rolled here. `verify_server_cert`
/// requires the presented leaf cert's `SubjectPublicKeyInfo` to be an EXACT
/// byte match for `expected_pubkey` (encoded via `ed25519_spki_der`); the
/// coordinator's cert is generated in `identity_cert` from the SAME Ed25519
/// identity key using the SAME fixed RFC 8410 encoding, so a legitimate
/// coordinator always matches and an impostor's unrelated self-signed cert
/// never does.
///
/// `verify_tls12_signature` / `verify_tls13_signature` matter just as much
/// as the SPKI check above: they verify the `CertificateVerify` handshake
/// message actually proves possession of the private key for `cert` (via
/// `rustls::crypto::verify_tls1{2,3}_signature`, which internally re-parses
/// `cert` and checks the signature against its SPKI). Without this, an
/// attacker could present a cert with byte-for-byte the correct (public,
/// non-secret) pinned SPKI and skip proving they hold the matching private
/// key — `verify_server_cert` alone is not sufficient authentication.
#[derive(Debug)]
struct PinnedVerifier {
    expected_pubkey: [u8; 32],
    mismatch: PinMismatch,
    advertised_x25519: AdvertisedX25519,
}

impl rustls::client::danger::ServerCertVerifier for PinnedVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        let cert = webpki::EndEntityCert::try_from(end_entity).map_err(|_| {
            rustls::Error::InvalidCertificate(rustls::CertificateError::BadEncoding)
        })?;
        let expected_spki = ed25519_spki_der(&self.expected_pubkey);
        if cert.subject_public_key_info().as_ref() != expected_spki.as_slice() {
            let presented = ed25519_pubkey_from_spki(cert.subject_public_key_info().as_ref());
            *self.mismatch.lock().unwrap_or_else(|p| p.into_inner()) = Some(presented);
            return Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::ApplicationVerificationFailure,
            ));
        }
        *self
            .advertised_x25519
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = x25519_from_dns_names(cert.valid_dns_names());
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &ring_default().signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &ring_default().signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        ring_default()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Server-side TLS verifier that authenticates a peer's CLIENT certificate for
/// the symmetric mesh (ADR 0079 A1). Unlike [`PinnedVerifier`] (which pins ONE
/// expected identity on the client side), the server accepts ANY well-formed
/// self-signed Ed25519 client cert — it can't know who will dial ahead of time
/// — but *requires* one and verifies the handshake signature, so the presented
/// identity is CRYPTOGRAPHICALLY PROVEN rather than self-asserted. `accept_peer`
/// then reads that authenticated key via [`tls_authenticated_pubkey`] and binds
/// it to the handshake-claimed `PeerId`, closing the hole where the old
/// `with_no_client_auth` server trusted whatever pubkey a peer typed into its
/// `Handshake`.
///
/// `verify_tls1{2,3}_signature` is load-bearing exactly as in `PinnedVerifier`:
/// it proves the client holds the private key for the cert it presented, so an
/// attacker can't replay someone else's (public) cert.
///
/// REVOCATION: identity certs are self-signed and long-lived, so revocation is
/// NOT at the cert layer — it is the peer registry + trust matrix. A compromised
/// or retired key is handled by demoting/removing that `PeerId` (the dispatch
/// matrix then fail-closed-blocks it); cert-level short-lived-credential
/// rotation is a documented later extension (ADR 0079).
#[derive(Debug)]
struct MeshClientVerifier;

impl rustls::server::danger::ClientCertVerifier for MeshClientVerifier {
    fn root_hint_subjects(&self) -> &[rustls::DistinguishedName] {
        // Self-signed identity certs — no CA roots to advertise.
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::server::danger::ClientCertVerified, rustls::Error> {
        // Accept any cert that parses as a well-formed Ed25519 leaf. The
        // identity *binding* (does this key match the handshake?) is enforced
        // in `accept_peer`; here we only require a structurally valid cert so
        // `tls_authenticated_pubkey` has something to extract. A cert whose
        // SPKI isn't Ed25519 is refused up front.
        let cert = webpki::EndEntityCert::try_from(end_entity).map_err(|_| {
            rustls::Error::InvalidCertificate(rustls::CertificateError::BadEncoding)
        })?;
        if ed25519_pubkey_from_spki(cert.subject_public_key_info().as_ref()).is_none() {
            return Err(rustls::Error::InvalidCertificate(
                rustls::CertificateError::ApplicationVerificationFailure,
            ));
        }
        Ok(rustls::server::danger::ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &ring_default().signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &ring_default().signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        ring_default()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

#[cfg(test)]
mod pinned_verifier_tests {
    use super::*;
    use crate::p2p::registry::PeerRegistry;
    use rustls::client::danger::ServerCertVerifier as _;

    fn test_server_name() -> rustls::pki_types::ServerName<'static> {
        rustls::pki_types::ServerName::try_from("blut-p2p").unwrap()
    }

    /// Direct regression test for the reported bug: `verify_server_cert`
    /// used to do `let _ = (end_entity, self.expected_pubkey); Ok(...)` —
    /// i.e. accept ANY cert regardless of the pin. Prove the fixed version
    /// accepts a cert whose SPKI matches the pin and rejects one that
    /// doesn't, using the exact cert-generation helper (`identity_cert`)
    /// that `P2pServer::make_server_config` ships, so this test can't pass
    /// by exercising a different (and possibly out-of-sync) encoding than
    /// production uses.
    #[test]
    fn verify_server_cert_matches_pin_accepts_and_mismatch_rejects() {
        let coordinator = KeyPair::generate();
        let (cert_der, _key_der) = identity_cert(&coordinator).unwrap();
        let server_name = test_server_name();
        let now = rustls::pki_types::UnixTime::now();

        let correct_pin = PinnedVerifier {
            expected_pubkey: coordinator.verifying.to_bytes(),
            mismatch: Default::default(),
            advertised_x25519: Default::default(),
        };
        assert!(
            correct_pin
                .verify_server_cert(&cert_der, &[], &server_name, &[], now)
                .is_ok(),
            "a cert whose SPKI matches the pinned coordinator pubkey must be accepted"
        );

        let impostor = KeyPair::generate();
        let wrong_pin = PinnedVerifier {
            expected_pubkey: impostor.verifying.to_bytes(),
            mismatch: Default::default(),
            advertised_x25519: Default::default(),
        };
        let result = wrong_pin.verify_server_cert(&cert_der, &[], &server_name, &[], now);
        assert!(
            result.is_err(),
            "a cert whose SPKI does NOT match the pinned coordinator pubkey must be \
             rejected, not silently accepted like the pre-fix stub did"
        );
        assert!(
            matches!(result.unwrap_err(), rustls::Error::InvalidCertificate(_)),
            "rejection must be a hard `InvalidCertificate` handshake failure, not a \
             warning-and-continue"
        );
    }

    /// The accept/reject test above proves generate/verify agreement only
    /// implicitly (through a successful handshake). Assert it explicitly:
    /// the SPKI bytes `ed25519_spki_der` builds for comparison must
    /// byte-for-byte equal what `webpki` (the same parser
    /// `verify_server_cert` uses) actually extracts from a cert
    /// `identity_cert`/rcgen generated for the same key. If a future
    /// rustls-webpki or rcgen upgrade ever changes how either side encodes
    /// or re-serializes SPKI DER, this fails loudly here instead of as a
    /// silent pinning bypass.
    #[test]
    fn spki_encoding_matches_what_webpki_extracts_from_the_generated_cert() {
        let coordinator = KeyPair::generate();
        let (cert_der, _key_der) = identity_cert(&coordinator).unwrap();

        let cert = webpki::EndEntityCert::try_from(&cert_der).unwrap();
        let extracted_spki = cert.subject_public_key_info().as_ref().to_vec();
        let built_spki = ed25519_spki_der(&coordinator.verifying.to_bytes());

        assert_eq!(
            extracted_spki, built_spki,
            "ed25519_spki_der's output must match what webpki actually extracts \
             from a cert generated for the same key, or PinnedVerifier's exact-byte \
             comparison silently stops matching legitimate coordinators"
        );
    }

    /// A1 (mutual TLS): the SPKI extraction helper is the exact inverse of the
    /// builder, so the key the server binds equals the client's identity key.
    #[test]
    fn ed25519_pubkey_from_spki_round_trips() {
        let k = KeyPair::generate();
        let pk = k.verifying.to_bytes();
        let spki = ed25519_spki_der(&pk);
        assert_eq!(ed25519_pubkey_from_spki(&spki), Some(pk));
        // Garbage / wrong-length / wrong-prefix ⇒ None, never a partial key.
        assert_eq!(ed25519_pubkey_from_spki(b"too short"), None);
        assert_eq!(ed25519_pubkey_from_spki(&[0u8; 44]), None); // right len, wrong prefix
        let mut mangled = spki.clone();
        mangled.push(0);
        assert_eq!(ed25519_pubkey_from_spki(&mangled), None); // wrong len
    }

    /// A1: the server-side verifier accepts a real Ed25519 identity cert and
    /// refuses a structurally-valid cert whose key isn't Ed25519.
    #[test]
    fn mesh_client_verifier_requires_ed25519_cert() {
        use rustls::server::danger::ClientCertVerifier as _;
        let peer = KeyPair::generate();
        let (cert_der, _key) = identity_cert(&peer).unwrap();
        let now = rustls::pki_types::UnixTime::now();
        assert!(
            MeshClientVerifier
                .verify_client_cert(&cert_der, &[], now)
                .is_ok(),
            "a well-formed Ed25519 identity cert must be accepted"
        );
        // A non-Ed25519 self-signed cert (RSA/ECDSA) → rejected. Build a P-256
        // cert via rcgen's default (ECDSA) to exercise the non-Ed25519 path.
        let params = rcgen::CertificateParams::new(vec!["blut-p2p".into()]).unwrap();
        let ec_key = rcgen::KeyPair::generate().unwrap(); // ECDSA P-256 by default
        let ec_cert = params.self_signed(&ec_key).unwrap();
        let ec_der = ec_cert.der().clone();
        let res = MeshClientVerifier.verify_client_cert(&ec_der, &[], now);
        assert!(
            matches!(res, Err(rustls::Error::InvalidCertificate(_))),
            "a non-Ed25519 client cert must be a hard InvalidCertificate rejection, got {res:?}"
        );
    }

    /// `InsecureVerifier` (the no-pin, trust-on-first-use fallback used when
    /// `--coordinator-pubkey` is NOT passed) must stay deliberately
    /// permissive — this fix must not change behavior on that path.
    #[test]
    fn insecure_verifier_still_accepts_any_cert() {
        let coordinator = KeyPair::generate();
        let (cert_der, _key_der) = identity_cert(&coordinator).unwrap();
        let server_name = test_server_name();
        let now = rustls::pki_types::UnixTime::now();

        assert!(
            InsecureVerifier
                .verify_server_cert(&cert_der, &[], &server_name, &[], now)
                .is_ok(),
            "InsecureVerifier (no-pin mode) must remain permissive"
        );
    }

    /// A peer that completes TLS but never sends its handshake message holds
    /// a mesh node's handshake slot for up to HANDSHAKE_MESSAGE_TIMEOUT. It
    /// must not hold up anyone else: before the fix the node accepted one
    /// connection at a time, so every other peer waited (or timed out) behind
    /// it.
    #[tokio::test]
    async fn a_stalled_handshake_does_not_block_other_peers_joining_the_mesh() {
        use crate::p2p::node::{MeshNode, NodeCapabilities};
        let node_kp = std::sync::Arc::new(KeyPair::generate());
        let dir = tempfile::tempdir().unwrap();
        let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
        let node = MeshNode::bind(
            "127.0.0.1:0".parse().unwrap(),
            node_kp.clone(),
            peers,
            NodeCapabilities {
                worker: false,
                scheduler: true,
            },
            None,
            false,
        )
        .await
        .unwrap();
        let addr = node.local_addr().unwrap();
        let pin = node_kp.verifying.to_bytes();

        // Stalled peer: TLS completes, then silence.
        let staller = KeyPair::generate();
        let cfg = P2pClient::make_client_config(
            &staller,
            Some(pin),
            std::sync::Arc::new(std::sync::Mutex::new(None)),
            std::sync::Arc::new(std::sync::Mutex::new(None)),
        )
        .unwrap();
        let mut endpoint = Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
        endpoint.set_default_client_config(cfg);
        let _stalled = endpoint
            .connect(addr, "blut-p2p")
            .unwrap()
            .await
            .expect("TLS completes");

        // A well-behaved peer joins promptly regardless.
        let client = P2pClient::with_coordinator_pin(std::sync::Arc::new(KeyPair::generate()), pin);
        let started = std::time::Instant::now();
        tokio::time::timeout(Duration::from_secs(5), client.connect(addr))
            .await
            .expect("the second peer is not queued behind the stalled one")
            .expect("connects");
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    async fn bind_loopback_server() -> (P2pServer, std::sync::Arc<KeyPair>, tempfile::TempDir) {
        let keypair = std::sync::Arc::new(KeyPair::generate());
        let dir = tempfile::tempdir().unwrap();
        let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
        let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let server = P2pServer::bind(addr, keypair.clone(), peers).await.unwrap();
        // The caller holds the directory for the registry's lifetime.
        (server, keypair, dir)
    }

    /// End-to-end companion to the direct unit test above: exercises the
    /// REAL documented flow (`P2pClient::with_coordinator_pin` connecting
    /// to a `P2pServer::bind`-ed coordinator over actual QUIC/TLS), proving
    /// the fix holds through the full handshake, not just in isolation.
    #[tokio::test]
    async fn connect_with_correct_pin_succeeds_end_to_end() {
        let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
        let addr = server.local_addr().unwrap();

        // Drain the app-level handshake so `P2pClient::connect` (which waits
        // for a `HandshakeAck` after the TLS handshake completes) doesn't
        // hang waiting for the coordinator side. Hold the accepted
        // `Connection` open (via `conn.closed()`) rather than letting it
        // drop the instant `accept_peer` returns: dropping the last
        // `Connection` handle tears the QUIC connection down immediately,
        // which can race the just-sent `HandshakeAck` bytes still in
        // flight and flake the test with "closed by peer" — unrelated to
        // the cert-pinning behavior under test.
        tokio::spawn(async move {
            if let Ok((_, conn)) = server.accept_peer().await {
                let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, conn.closed()).await;
            }
        });

        let client_keypair = std::sync::Arc::new(KeyPair::generate());
        let client =
            P2pClient::with_coordinator_pin(client_keypair, server_keypair.verifying.to_bytes());

        let result = tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
            .await
            .expect("connect() must not hang");
        assert!(
            result.is_ok(),
            "connecting with the CORRECT --coordinator-pubkey must succeed: {:?}",
            result.err()
        );
    }

    /// The other half: a wrong pin must fail the QUIC/TLS handshake itself
    /// (before any application-level exchange), and must fail fast rather
    /// than hang — this is what makes the bug exploitable (MITM presents an
    /// unrelated cert and the old code accepted it unconditionally).
    #[tokio::test]
    async fn wrong_sealing_half_of_the_pin_is_refused_before_any_work() {
        // Found on a real WAN run: a --coordinator-pubkey with the right
        // Ed25519 half but a wrong X25519 half connected, ran the task, sealed
        // the result to a key nobody holds, and exited 0.
        let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
        let addr = server.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = server.accept_peer().await;
        });
        let wrong_x25519 = KeyPair::generate().x25519_public.to_bytes();
        let client = P2pClient::with_coordinator_keys(
            std::sync::Arc::new(KeyPair::generate()),
            server_keypair.verifying.to_bytes(),
            wrong_x25519,
        );
        let err = tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
            .await
            .expect("connect() must not hang on a sealing-key mismatch")
            .expect_err("a wrong X25519 half must be refused")
            .to_string();
        assert!(
            err.contains(&faster_hex::hex_string(
                &server_keypair.x25519_public.to_bytes()
            )) && err.contains(&faster_hex::hex_string(&wrong_x25519))
                && err.contains("keys show"),
            "the error must name both sealing keys and the fix: {err}"
        );
    }

    #[tokio::test]
    async fn both_halves_of_the_right_pin_connect() {
        let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
        let addr = server.local_addr().unwrap();
        // Hold the accepted connection open, as in the single-pin test: a
        // dropped handle tears QUIC down under the in-flight HandshakeAck.
        tokio::spawn(async move {
            if let Ok((_, conn)) = server.accept_peer().await {
                let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, conn.closed()).await;
            }
        });
        let client = P2pClient::with_coordinator_keys(
            std::sync::Arc::new(KeyPair::generate()),
            server_keypair.verifying.to_bytes(),
            server_keypair.x25519_public.to_bytes(),
        );
        tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
            .await
            .expect("connect() must not hang")
            .expect("the full, correct pubkey must connect");
    }

    /// The variable must reach the live connection, not just the config.
    // The env lock must span the awaits: both endpoints read the variable while
    // they are built. Other holders are synchronous tests on their own threads,
    // which only wait; this runtime keeps running, so nothing can deadlock.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn bbr_opt_in_reaches_the_connection() {
        let guard = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // SAFETY: serialized by TEST_ENV_LOCK; removed below.
        unsafe { std::env::set_var(CONGESTION_ENV, "bbr") };
        let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
        let addr = server.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((_, conn)) = server.accept_peer().await {
                let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, conn.closed()).await;
            }
        });
        let client = P2pClient::with_coordinator_pin(
            std::sync::Arc::new(KeyPair::generate()),
            server_keypair.verifying.to_bytes(),
        );
        let (conn, _) = client.connect(addr).await.unwrap();
        unsafe { std::env::remove_var(CONGESTION_ENV) };
        drop(guard);
        let state = conn.congestion_state().into_any();
        assert!(
            state.downcast::<quinn::congestion::Bbr>().is_ok(),
            "BLUT_P2P_CONGESTION=bbr must select BBR on the connection"
        );
    }

    #[test]
    fn congestion_env_selects_bbr_and_refuses_typos() {
        let _g = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        // SAFETY: serialized by TEST_ENV_LOCK; removed below.
        unsafe { std::env::remove_var(CONGESTION_ENV) };
        assert_eq!(congestion_from_env().unwrap(), Congestion::Cubic);
        unsafe { std::env::set_var(CONGESTION_ENV, "BBR") };
        assert_eq!(congestion_from_env().unwrap(), Congestion::Bbr);
        unsafe { std::env::set_var(CONGESTION_ENV, "bbr2") };
        let err = congestion_from_env().unwrap_err().to_string();
        assert!(
            err.contains("BLUT_P2P_CONGESTION") && err.contains("bbr"),
            "{err}"
        );
        unsafe { std::env::remove_var(CONGESTION_ENV) };
    }

    #[test]
    fn x25519_dns_name_round_trips_and_ignores_other_names() {
        let key = KeyPair::generate().x25519_public.to_bytes();
        let name = x25519_dns_name(&key);
        assert!(name.split('.').all(|label| label.len() <= 63), "{name}");
        assert_eq!(
            x25519_from_dns_names(["blut-p2p", name.as_str()].into_iter()),
            Some(key)
        );
        // A cert from before the name existed publishes none.
        assert_eq!(x25519_from_dns_names(["blut-p2p"].into_iter()), None);
        assert_eq!(
            x25519_from_dns_names(["x25519-zz.zz.blut-p2p.invalid"].into_iter()),
            None
        );
    }

    #[tokio::test]
    async fn connect_with_wrong_pin_fails_end_to_end() {
        let (server, _server_keypair, _registry_dir) = bind_loopback_server().await;
        let addr = server.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = server.accept_peer().await;
        });

        let client_keypair = std::sync::Arc::new(KeyPair::generate());
        let wrong_pubkey = KeyPair::generate().verifying.to_bytes();
        let client = P2pClient::with_coordinator_pin(client_keypair, wrong_pubkey);

        let result = tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
            .await
            .expect("connect() must not hang even on rejection");
        let err = result
            .expect_err(
                "connecting with the WRONG --coordinator-pubkey must be rejected \
                 (regression test for the PinnedVerifier stub that accepted any cert)",
            )
            .to_string();
        // The error must say what is wrong, not surface a bare TLS alert
        // ("invalid peer certificate: ApplicationVerificationFailure").
        assert!(
            err.contains("is not the one you pinned")
                && err.contains(&faster_hex::hex_string(
                    &_server_keypair.verifying.to_bytes()
                ))
                && err.contains(&faster_hex::hex_string(&wrong_pubkey)),
            "wrong-pin error must name the presented and the pinned key: {err}"
        );
    }

    #[test]
    fn unanswered_dial_error_names_the_bound_and_udp() {
        let addr: SocketAddr = "192.0.2.1:9320".parse().unwrap();
        let msg = describe_dial_error(addr, &quinn::ConnectionError::TimedOut, None, None);
        assert!(
            msg.contains("no QUIC response from 192.0.2.1:9320 within 30s")
                && msg.contains("UDP port 9320"),
            "{msg}"
        );
    }

    #[test]
    fn every_endpoint_gets_keep_alive_and_explicit_idle_timeout() {
        // Without keep-alive an idle worker was torn down after 30 s even
        // though both ends were up, and a session did not recover from a 20 s
        // partition because nothing was sent between the heal and the idle
        // timeout (PTO backoff). Both configs must carry the shared parameters.
        let cfg = format!("{:?}", transport_config());
        assert!(
            cfg.contains(&format!(
                "keep_alive_interval: Some({KEEP_ALIVE_INTERVAL:?})"
            )),
            "{cfg}"
        );
        assert!(KEEP_ALIVE_INTERVAL * 3 < IDLE_TIMEOUT);
        let kp = KeyPair::generate();
        let server = format!("{:?}", P2pServer::make_server_config(&kp, false).unwrap());
        let client = format!(
            "{:?}",
            P2pClient::make_client_config(&kp, None, Default::default(), Default::default())
                .unwrap()
        );
        for (side, dbg) in [("server", server), ("client", client)] {
            assert!(
                dbg.contains(&format!(
                    "keep_alive_interval: Some({KEEP_ALIVE_INTERVAL:?})"
                )),
                "{side} config lacks keep-alive: {dbg}"
            );
        }
    }

    /// A UDP relay for tests: forwards between one client and `upstream`, and
    /// drops everything while `blackhole` is set (a partition).
    async fn spawn_relay(
        upstream: SocketAddr,
        blackhole: Arc<std::sync::atomic::AtomicBool>,
    ) -> SocketAddr {
        let sock = Arc::new(tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap());
        let addr = sock.local_addr().unwrap();
        tokio::spawn(async move {
            let mut client: Option<SocketAddr> = None;
            let mut buf = vec![0u8; 65536];
            while let Ok((n, from)) = sock.recv_from(&mut buf).await {
                if blackhole.load(std::sync::atomic::Ordering::Relaxed) {
                    continue;
                }
                let to = if from == upstream {
                    match client {
                        Some(c) => c,
                        None => continue,
                    }
                } else {
                    client = Some(from);
                    upstream
                };
                let _ = sock.send_to(&buf[..n], to).await;
            }
        });
        addr
    }

    /// An abandoned blob transfer is cancelled, not delivered later. Before the
    /// fix `send_blob` returned as soon as quinn had BUFFERED a chunk, so a
    /// dispatch dropped on its deadline left the data queued: it kept going out
    /// for nobody and, under congestion, held the connection's CLOSE frame
    /// behind it, so the worker waited out the idle timeout.
    #[tokio::test]
    async fn abandoned_blob_send_is_reset_not_delivered() {
        let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
        let blackhole = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let relay = spawn_relay(server.local_addr().unwrap(), blackhole.clone()).await;
        let client = P2pClient::with_coordinator_pin(
            Arc::new(KeyPair::generate()),
            server_keypair.verifying.to_bytes(),
        );
        let (accepted, connected) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
            tokio::join!(server.accept_peer(), client.connect(relay))
        })
        .await
        .expect("connect through the relay must not hang");
        let (_peer, receiver) = accepted.unwrap();
        let (sender, _id) = connected.unwrap();

        // Partition, then send a blob small enough to be buffered at once: it
        // cannot be acknowledged, and the sender gives up after a second.
        blackhole.store(true, std::sync::atomic::Ordering::Relaxed);
        let blob = vec![7u8; 64 * 1024];
        let abandoned = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            send_blob(&sender, "t1", BlobDir::Input, &blob),
        )
        .await;
        assert!(
            abandoned.is_err(),
            "send_blob must wait for the peer to acknowledge the chunk, not just buffer it"
        );

        // Heal. The abandoned chunk must arrive as a reset, not as data.
        blackhole.store(false, std::sync::atomic::Ordering::Relaxed);
        let received = tokio::time::timeout(
            crate::TEST_HANG_GUARD,
            recv_blob(&receiver, "t1", BlobDir::Input, MAX_BLOB_SIZE),
        )
        .await
        .expect("recv_blob must not hang on a reset transfer");
        assert!(
            received.is_err(),
            "an abandoned transfer must not be delivered after the sender gave up"
        );
    }

    /// The coordinator ends a session with `Goodbye`; the worker's loop must
    /// return promptly and cleanly instead of waiting out the idle timeout.
    #[tokio::test]
    async fn end_session_lets_the_worker_exit_promptly() {
        let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
        let addr = server.local_addr().unwrap();
        let client_keypair = std::sync::Arc::new(KeyPair::generate());
        let client =
            P2pClient::with_coordinator_pin(client_keypair, server_keypair.verifying.to_bytes());
        let (accepted, connected) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
            tokio::join!(server.accept_peer(), client.connect(addr))
        })
        .await
        .expect("loopback connect must not hang");
        let (_peer, server_conn) = accepted.unwrap();
        let (client_conn, _id) = connected.unwrap();

        let started = std::time::Instant::now();
        let (_, inbound) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
            tokio::join!(
                end_session(&server_conn, "smoke done"),
                P2pClient::recv_inbound(&client_conn)
            )
        })
        .await
        .expect("goodbye must not hang");
        match inbound {
            Ok(PeerInbound::Goodbye(reason)) => assert_eq!(reason, "smoke done"),
            other => panic!("worker must receive Goodbye, got {other:?}"),
        }
        assert!(
            started.elapsed() < CLOSE_DRAIN_TIMEOUT,
            "the goodbye was acknowledged, so end_session must not wait out the drain bound"
        );
        server.drain(CLOSE_DRAIN_TIMEOUT).await;
        assert!(
            matches!(
                server_conn.close_reason(),
                Some(quinn::ConnectionError::LocallyClosed)
            ),
            "the coordinator closed the connection itself"
        );
    }

    /// A1 end-to-end: a mutual-auth server binds the accepted `PeerId` to the
    /// key TLS actually authenticated. The `PeerId` `accept_peer` returns must
    /// be the client's identity — proving the handshake `pubkey` was checked
    /// against the client cert, not merely trusted as self-asserted.
    #[tokio::test]
    async fn mutual_auth_binds_peer_id_to_tls_identity() {
        let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
        let addr = server.local_addr().unwrap();

        let accept = tokio::spawn(async move {
            let (peer_id, conn) = server.accept_peer().await?;
            // Hold the connection open briefly so the ack lands (see the
            // correct-pin test's rationale).
            let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, conn.closed()).await;
            Ok::<_, TrainError>(peer_id)
        });

        let client_keypair = std::sync::Arc::new(KeyPair::generate());
        let expected = PeerId::from_pubkey(&client_keypair.verifying);
        let client =
            P2pClient::with_coordinator_pin(client_keypair, server_keypair.verifying.to_bytes());
        let (conn, client_side_id) =
            tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
                .await
                .expect("connect must not hang")
                .expect("mutual-auth connect must succeed");
        // Close the client side so the server task's `conn.closed()` returns.
        // (With keep-alive the session no longer idles out on its own.)
        drop(conn);

        let bound = tokio::time::timeout(crate::TEST_HANG_GUARD, accept)
            .await
            .expect("accept must not hang")
            .unwrap()
            .expect("accept_peer must succeed under mutual auth");
        assert_eq!(
            bound, expected,
            "server bound the TLS-authenticated identity"
        );
        assert_eq!(client_side_id, expected, "client's own view agrees");
    }

    /// D1.1: the deduped transfer round-trips a multi-chunk blob over a real
    /// QUIC bi-stream, and a receiver that ALREADY holds the chunks transfers
    /// zero of them (the resend/dedup case) yet still reconstructs the blob.
    #[tokio::test]
    async fn deduped_blob_transfer_round_trips_and_dedups() {
        use crate::p2p::chunkstore::{ChunkIndex, ChunkStore};
        use crate::p2p::transport::{recv_blob_deduped, send_blob_deduped};

        // A 2.5-chunk blob (ragged final chunk).
        let blob: Vec<u8> = (0..(CHUNK_MAX * 2 + 77)).map(|i| (i % 251) as u8).collect();

        for preseed_all in [false, true] {
            let (server, server_kp, _registry_dir) = bind_loopback_server().await;
            let addr = server.local_addr().unwrap();

            let recv_dir = tempfile::tempdir().unwrap();
            let recv_store = ChunkStore::new(recv_dir.path().to_path_buf());
            if preseed_all {
                // Receiver already has every chunk → the resend transfers none.
                recv_store.put_blob(&blob).unwrap();
            }
            let index = ChunkIndex::of(&blob);
            let expected_missing = if preseed_all { 0 } else { index.len() };

            let client_kp = std::sync::Arc::new(KeyPair::generate());
            let client = P2pClient::with_coordinator_pin(client_kp, server_kp.verifying.to_bytes());
            let send_dir = tempfile::tempdir().unwrap();
            let send_store = ChunkStore::new(send_dir.path().to_path_buf());

            // Establish BOTH connections first (accept + connect must overlap —
            // connect() waits for the ack accept_peer() sends).
            let (accept_r, connect_r) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
                tokio::join!(server.accept_peer(), client.connect(addr))
            })
            .await
            .expect("handshake must not hang");
            let (_peer, server_conn) = accept_r.expect("accept_peer");
            let (client_conn, _id) = connect_r.expect("mutual-auth connect");

            let missing_before = recv_store.missing(&index).unwrap().len();
            // Run both transfer halves concurrently, holding BOTH connections
            // alive through the join — so the completion ack can't race a
            // connection teardown.
            let (send_r, recv_r) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
                tokio::join!(
                    send_blob_deduped(&client_conn, &send_store, &blob),
                    recv_blob_deduped(&server_conn, &recv_store, u64::MAX),
                )
            })
            .await
            .expect("transfer must not hang");

            send_r.expect("send_blob_deduped");
            let got = recv_r.expect("recv_blob_deduped");
            assert_eq!(
                got, blob,
                "reassembled blob matches (preseed={preseed_all})"
            );
            assert_eq!(
                missing_before, expected_missing,
                "dedup: preseeded receiver needs 0 chunks (preseed={preseed_all})"
            );
        }
    }
}

/// Insecure TLS cert verifier — accepts any certificate. Used when
/// no coordinator pubkey pin is configured.
#[derive(Debug)]
struct InsecureVerifier;

impl rustls::client::danger::ServerCertVerifier for InsecureVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn verify_tls13_signature(
        &self,
        _message: &[u8],
        _cert: &rustls::pki_types::CertificateDer<'_>,
        _dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        ring_default()
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// The rustls `CryptoProvider` every P2P TLS config is built with: `ring`,
/// the provider the signature verification in this file also uses.
///
/// Passed explicitly rather than read from the process-wide default. rustls
/// picks a default automatically only when EXACTLY ONE of its `ring` and
/// `aws-lc-rs` features is enabled; the `s3` feature pulls `object_store/aws`,
/// which brings `aws-lc-rs` into the same build, and then `builder()` panics
/// with "Could not automatically determine the process-level CryptoProvider".
/// Installing a process default from a library would instead break an
/// embedder that installs its own afterwards, so the engine never does.
fn ring_provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(ring_default())
}

/// rustls's `ring` provider, which rustls 0.23.48 deprecates because it has no post-quantum
/// key exchange. Moving to `aws-lc-rs` (a C build) is its own change; until then every use
/// goes through here, so there is one place to switch.
#[allow(deprecated)]
fn ring_default() -> rustls::crypto::CryptoProvider {
    rustls::crypto::ring::default_provider()
}
