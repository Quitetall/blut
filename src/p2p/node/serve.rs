// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Serving: accept connections and answer every request stream a peer opens.

use std::sync::Arc;

use crate::p2p::mesh_exec::STAGE_STREAM_TAG;
use crate::p2p::mesh_wire::{MeshFrame, read_frame_after_version, write_frame};
use crate::p2p::objects::OBJECT_STREAM_TAG;
use crate::p2p::peer::PeerId;
use crate::p2p::trust::TrustLevel;

use super::{
    MAX_HANDSHAKES_IN_FLIGHT, MAX_STREAMS_IN_SERVICE, MeshNode, REQUEST_BODY_TIMEOUT,
    REQUEST_HEADER_TIMEOUT, TaskOrigin,
};

impl MeshNode {
    // ── serving ──────────────────────────────────────────────────────────────

    /// Accept connection attempts and complete each handshake in its own task
    /// (at most [`MAX_HANDSHAKES_IN_FLIGHT`] at once), so a slow or stalled
    /// handshake never holds up the next peer.
    pub(super) async fn accept_loop(self: Arc<Self>) {
        let in_flight = Arc::new(tokio::sync::Semaphore::new(MAX_HANDSHAKES_IN_FLIGHT));
        loop {
            let incoming = match self.server.accept_incoming().await {
                Ok(incoming) => incoming,
                Err(e) => {
                    tracing::debug!("mesh node accept loop stopped (endpoint closed): {e}");
                    break;
                }
            };
            let Ok(permit) = in_flight.clone().acquire_owned().await else {
                break;
            };
            let node = self.clone();
            tokio::spawn(async move {
                let _permit = permit;
                match node.server.complete_incoming(incoming).await {
                    Ok((peer_id, conn)) => node.adopt_connection(peer_id, conn).await,
                    // A per-connection failure (bad TLS handshake, a peer that
                    // hung up mid-handshake) must NOT affect the node — log it.
                    Err(e) => tracing::warn!("mesh node: dropped a bad inbound connection: {e}"),
                }
            });
        }
    }

    /// Serve the mesh protocol on one connection until it closes: each
    /// bi-stream the peer opens is served in its own task, at most
    /// [`MAX_STREAMS_IN_SERVICE`] at a time.
    pub(super) async fn serve_connection(self: Arc<Self>, peer: PeerId, conn: quinn::Connection) {
        let in_service = Arc::new(tokio::sync::Semaphore::new(MAX_STREAMS_IN_SERVICE));
        while let Ok((send, recv)) = conn.accept_bi().await {
            let Ok(permit) = in_service.clone().acquire_owned().await else {
                break;
            };
            let node = self.clone();
            let (p, c) = (peer.clone(), conn.clone());
            tokio::spawn(async move {
                let _permit = permit;
                node.serve_stream(p, c, send, recv).await;
            });
        }
        // Only evict the map entry if it is STILL this connection — a peer that
        // reconnected already overwrote it with a live connection, and this
        // (now-dead) task must not remove that.
        let mut conns = self.connections.write().await;
        if conns
            .get(&peer)
            .is_some_and(|c| c.stable_id() == conn.stable_id())
        {
            conns.remove(&peer);
        }
    }

    /// Serve one request stream: route on its first byte (object plane vs a
    /// mesh frame), handle it, reply.
    async fn serve_stream(
        &self,
        peer: PeerId,
        conn: quinn::Connection,
        mut send: quinn::SendStream,
        mut recv: quinn::RecvStream,
    ) {
        let mut first = [0u8; 1];
        match tokio::time::timeout(REQUEST_HEADER_TIMEOUT, recv.read_exact(&mut first)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                tracing::debug!("mesh node: stream from {peer} ended before a request: {e}");
                return;
            }
            Err(_) => {
                tracing::debug!("mesh node: stream from {peer} sent nothing; dropped");
                return;
            }
        }
        if first[0] == OBJECT_STREAM_TAG {
            let result = match self.objects() {
                Some(objects) => objects.serve_stream(&peer, send, recv).await,
                None => crate::p2p::objects::refuse(&mut send, "this node serves no objects").await,
            };
            if let Err(e) = result {
                tracing::debug!("mesh node: object stream for {peer}: {e}");
            }
            return;
        }
        if first[0] == STAGE_STREAM_TAG {
            let score = match self.stage_worker() {
                Some(worker) => worker.serve_stream(&peer, &conn, send, recv).await,
                None => {
                    // Not a stage worker: drop the stream; the submitter
                    // reads the end of it as "does not run stages".
                    let _ = send.finish();
                    None
                }
            };
            if let Some(ok) = score {
                self.server.peers.write().await.update_reputation(&peer, ok);
                self.server.persist_peers();
            }
            return;
        }
        let frame = match tokio::time::timeout(
            REQUEST_BODY_TIMEOUT,
            read_frame_after_version(first[0], &mut recv),
        )
        .await
        {
            Ok(Ok(frame)) => frame,
            // A malformed or too-new frame fails this stream, not the whole
            // connection: the peer gets an error and may keep using it.
            Ok(Err(e)) => {
                let reply = MeshFrame::Error {
                    message: format!("bad request: {e}"),
                };
                let _ = write_frame(&mut send, &reply).await;
                return;
            }
            Err(_) => {
                tracing::debug!("mesh node: request from {peer} did not arrive in time");
                return;
            }
        };
        let (response, score) = self.handle_frame(&peer, &conn, frame).await;
        // Mutual reputation (A6): a worker also scores the SCHEDULER it
        // served, via the same local EMA the scheduler uses on the worker —
        // so "whom to accept work from" uses the same signal as "whom to
        // dispatch to". `score` is None when the outcome isn't the
        // scheduler's doing (e.g. our own missing worker capability).
        // Local-only: no reputation ever crosses the wire (ADR 0079).
        if let Some(ok) = score {
            self.server.peers.write().await.update_reputation(&peer, ok);
            // Saved off this task, like the handshake's registration.
            self.server.persist_peers();
        }
        if let Err(e) = write_frame(&mut send, &response).await {
            tracing::debug!("mesh node: reply to {peer} failed: {e}");
        }
    }

    /// Produce the response frame for one request, plus an optional
    /// scheduler-reputation signal (A6): `Some(true)` = the peer sent us valid
    /// work we served, `Some(false)` = the peer misbehaved, `None` = the
    /// outcome isn't attributable to the peer (our own limitation / a
    /// non-task request). The worker capability gates task execution; a `Task`
    /// to a scheduler-only node is a clean `Error`.
    async fn handle_frame(
        &self,
        peer: &PeerId,
        conn: &quinn::Connection,
        frame: MeshFrame,
    ) -> (MeshFrame, Option<bool>) {
        match frame {
            MeshFrame::Ping { nonce } => (MeshFrame::Pong { nonce }, None),
            MeshFrame::Hello(_) => (
                MeshFrame::HelloAck {
                    peer_id: self.node_id.clone(),
                    // TODO(A4): fold in the registry-derived trust for the
                    // calling peer. Until then the ack reports Anonymous; the
                    // dispatch matrix (fail-closed) is the real gate, so a peer
                    // must NOT treat this as a trust grant.
                    trust: TrustLevel::Anonymous,
                },
                None,
            ),
            MeshFrame::Task(task) => match &self.runner {
                Some(runner) => {
                    let origin = TaskOrigin::new(peer.clone(), conn.clone());
                    match runner.run_from(*task, &origin).await {
                        // Served the scheduler's work → a positive signal for it.
                        // The node grants nothing here: a runner that stores
                        // its output grants it to the dispatcher itself, with
                        // the check that holds it (`SharedCacheRunner` does,
                        // with `with_mesh_objects`). An unchecked grant here
                        // outlived that one, and a result only names an id.
                        Ok(result) => (MeshFrame::Result(Box::new(result)), Some(true)),
                        // A runner error is OUR side (stage crash / resource) — not
                        // the scheduler's fault, so don't score it.
                        Err(e) => (
                            MeshFrame::Error {
                                message: format!("task execution failed: {e}"),
                            },
                            None,
                        ),
                    }
                }
                // Refused for our OWN missing capability — not the scheduler's
                // fault. (Abuse penalties for unauthorized tasks attach at the
                // A4 trust gate.)
                None => (
                    MeshFrame::Error {
                        message: "node lacks the worker capability (task refused)".into(),
                    },
                    None,
                ),
            },
            // The Ack IS the response (sent by serve_stream's write_frame);
            // None here is the reputation signal, not "no reply".
            MeshFrame::PeerExchange(ex) => (self.handle_peer_exchange(peer, conn, *ex).await, None),
            // D5: ingest a forwarded worker lifecycle event into the local hub
            // (if this node is an initiator with one attached).
            MeshFrame::AdvertRequest => match self.advert_for(peer).await {
                Ok(advert) => (MeshFrame::Advert(Box::new(advert)), None),
                Err(message) => (MeshFrame::Error { message }, None),
            },
            MeshFrame::AdvertGossip(adverts) => (self.handle_adverts(peer, adverts).await, None),
            MeshFrame::KeyRotation { chain } => (self.handle_key_rotation(peer, chain).await, None),
            MeshFrame::Status { host, event } => {
                if let Some(hub) = self.status_hub.lock().unwrap().as_ref() {
                    hub.ingest_remote(host, *event);
                }
                (MeshFrame::Ack, None)
            }
            other => (
                MeshFrame::Error {
                    message: format!("unsupported request: {}", other.kind()),
                },
                None,
            ),
        }
    }
}
