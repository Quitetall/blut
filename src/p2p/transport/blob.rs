// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Bundle blobs over QUIC: plain chunked transfer and the deduped, resumable one.

use std::time::Duration;

use quinn::Connection as QuinnConnection;
// write_all/read_exact are inherent on quinn streams, no trait import needed.

use crate::error::TrainError;
use crate::framework::artifact::ContentHash;
use crate::p2p::bundle::BlobDir;

use super::{CHUNK_MAX, SESSION_DONE, WireMessage, recv_message, send_message};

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
