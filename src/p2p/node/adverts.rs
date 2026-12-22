// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Gossip of adverts (PARTICIPATION.md P9): sign this node's advert, push it
//! and the adverts this node verified to members, and verify what members
//! push ([`crate::p2p::advert_gossip`]).

use std::sync::atomic::Ordering;
use std::time::Instant;

use crate::error::TrainError;
use crate::p2p::advert_gossip::{
    AdvertRejection, CachedAdvert, MAX_ADVERTS_PER_MESSAGE, SignedAdvert,
};
use crate::p2p::mesh_wire::{MeshFrame, mesh_request};
use crate::p2p::peer::PeerId;

use super::{ADVERT_TRUST, GOSSIP_BURST, GOSSIP_PUSH_TIMEOUT, MeshNode};

impl MeshNode {
    /// Whether `peer` is a member: this node's registry trusts it at
    /// [`ADVERT_TRUST`] or more. Only a member is sent adverts, and only a
    /// member's pushed adverts are taken.
    pub(super) async fn is_member(&self, peer: &PeerId) -> bool {
        self.peer_trust(peer)
            .await
            .is_some_and(|t| t.level() >= ADVERT_TRUST.level())
    }

    /// The lifetime of the adverts this node signs: from its gossip settings,
    /// or the defaults when gossip does not run.
    fn advert_ttl_secs(&self) -> i64 {
        self.gossip
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
            .unwrap_or_default()
            .advert_ttl_secs()
    }

    /// The next advert generation: one more than the last, and at least the
    /// time in microseconds, so it keeps growing across a restart.
    pub(super) fn next_advert_generation(&self) -> u64 {
        let now = u64::try_from(jiff::Timestamp::now().as_microsecond()).unwrap_or(0);
        let mut prev = self.advert_generation.load(Ordering::SeqCst);
        loop {
            let next = prev.saturating_add(1).max(now);
            match self.advert_generation.compare_exchange_weak(
                prev,
                next,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return next,
                Err(seen) => prev = seen,
            }
        }
    }

    /// This node's own advert, signed for gossip; `None` when it does not
    /// advertise (no [`AdvertSource`](super::AdvertSource)).
    pub async fn signed_own_advert(&self) -> Option<SignedAdvert> {
        let source = self
            .advert
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()?;
        let advert = tokio::task::spawn_blocking(move || source.advert())
            .await
            .ok()?;
        let signed = SignedAdvert::sign(
            &self.keypair,
            advert,
            self.next_advert_generation(),
            jiff::Timestamp::now().as_second(),
            self.advert_ttl_secs(),
        );
        match signed {
            Ok(signed) => Some(signed),
            Err(e) => {
                tracing::debug!("advert gossip: sign this node's advert: {e}");
                None
            }
        }
    }

    /// The other nodes' adverts this node verified and has not seen expire,
    /// the most recently signed first, each with the member that relayed it.
    pub fn gossiped_adverts(&self) -> Vec<CachedAdvert> {
        self.adverts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .current(jiff::Timestamp::now().as_second())
    }

    /// The cached adverts to relay to `to`: all but its own and those it
    /// relayed here, at most [`MAX_ADVERTS_PER_MESSAGE`].
    pub(super) fn relayable(&self, to: Option<&PeerId>) -> Vec<SignedAdvert> {
        self.gossiped_adverts()
            .into_iter()
            .filter(|c| to.is_none_or(|to| c.advert.peer != *to && c.via != *to))
            .take(MAX_ADVERTS_PER_MESSAGE)
            .map(|c| c.advert.signed)
            .collect()
    }

    /// Push signed adverts to the peer at the other end of `conn`. It answers
    /// `Ack` when it took them all, or an error naming what it refused (it
    /// keeps the rest).
    pub async fn send_adverts(
        &self,
        conn: &quinn::Connection,
        adverts: Vec<SignedAdvert>,
    ) -> Result<(), TrainError> {
        match mesh_request(conn, &MeshFrame::AdvertGossip(adverts)).await? {
            MeshFrame::Ack => Ok(()),
            MeshFrame::Error { message } => Err(TrainError::other(message)),
            other => Err(TrainError::other(format!(
                "unexpected advert gossip response: {}",
                other.kind()
            ))),
        }
    }

    /// Push `own` (this node's signed advert) and the cached adverts to
    /// `peer`, if it is a member.
    pub(super) async fn push_adverts(
        &self,
        peer: &PeerId,
        conn: &quinn::Connection,
        own: Option<SignedAdvert>,
    ) {
        if !self.is_member(peer).await {
            return;
        }
        let mut adverts: Vec<SignedAdvert> = own.into_iter().collect();
        adverts.extend(self.relayable(Some(peer)));
        adverts.truncate(MAX_ADVERTS_PER_MESSAGE);
        if adverts.is_empty() {
            return;
        }
        match tokio::time::timeout(GOSSIP_PUSH_TIMEOUT, self.send_adverts(conn, adverts)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::debug!("advert gossip to {peer}: {e}"),
            Err(_) => {
                tracing::debug!("advert gossip to {peer}: no ack within {GOSSIP_PUSH_TIMEOUT:?}")
            }
        }
    }

    /// Push this node's advert, signed once, and the cached adverts to every
    /// connected member. Nothing is built when no member is connected.
    pub(super) async fn push_adverts_all(&self) {
        let conns: Vec<(PeerId, quinn::Connection)> = self
            .connections
            .read()
            .await
            .iter()
            .filter(|(_, c)| c.close_reason().is_none())
            .map(|(id, c)| (id.clone(), c.clone()))
            .collect();
        let mut members = Vec::with_capacity(conns.len());
        for (id, conn) in conns {
            if self.is_member(&id).await {
                members.push((id, conn));
            }
        }
        if members.is_empty() {
            return;
        }
        let own = self.signed_own_advert().await;
        let pushes = members
            .iter()
            .map(|(id, conn)| self.push_adverts(id, conn, own.clone()));
        futures::future::join_all(pushes).await;
    }

    /// Take the adverts `peer` pushed: only from a member, at most
    /// [`MAX_ADVERTS_PER_MESSAGE`] at once, within the per-member rate limit.
    /// Each is verified ([`SignedAdvert::verify`]) and offered to the cache,
    /// which refuses a replayed or conflicting generation. This node's own
    /// advert is never taken back. `Ack` when every advert was taken (or
    /// already held), else an error naming what was refused; the rest is
    /// kept.
    pub(super) async fn handle_adverts(
        &self,
        peer: &PeerId,
        adverts: Vec<SignedAdvert>,
    ) -> MeshFrame {
        let reject = |why: String| MeshFrame::Error {
            message: format!("advert gossip {why} (rejected)"),
        };
        if adverts.len() > MAX_ADVERTS_PER_MESSAGE {
            return reject(format!(
                "carries {} adverts, more than {MAX_ADVERTS_PER_MESSAGE}",
                adverts.len()
            ));
        }
        if !self.is_member(peer).await {
            return reject(format!(
                "from {peer}, which this node does not trust at {} or more",
                ADVERT_TRUST.label()
            ));
        }
        {
            let mut rx = self.advert_rx.lock().unwrap_or_else(|p| p.into_inner());
            let (tokens, refilled) = rx
                .entry(peer.clone())
                .or_insert((GOSSIP_BURST, Instant::now()));
            *tokens = (*tokens + refilled.elapsed().as_secs_f64()).min(GOSSIP_BURST);
            *refilled = Instant::now();
            if *tokens < 1.0 {
                return reject(format!("from {peer} arrived too soon (rate limited)"));
            }
            *tokens -= 1.0;
        }
        let now = jiff::Timestamp::now().as_second();
        let total = adverts.len();
        let mut refused: Vec<AdvertRejection> = Vec::new();
        for signed in adverts {
            if self
                .adverts
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .holds(&signed, now)
            {
                continue;
            }
            let verified = match signed.verify(now) {
                Ok(v) => v,
                Err(e) => {
                    refused.push(e);
                    continue;
                }
            };
            if verified.peer == self.node_id {
                continue;
            }
            let offered = self
                .adverts
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .offer(verified, peer.clone(), now);
            if let Err(e) = offered {
                refused.push(e);
            }
        }
        if refused.is_empty() {
            return MeshFrame::Ack;
        }
        let named: Vec<String> = refused.iter().take(3).map(|e| e.to_string()).collect();
        reject(format!(
            "from {peer}: {} of {total} refused: {}",
            refused.len(),
            named.join("; ")
        ))
    }
}
