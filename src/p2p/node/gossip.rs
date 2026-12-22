// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Gossip (A5): push this node's signed view, learn the peers neighbours advertise, dial them.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use ed25519_dalek::VerifyingKey;

use crate::error::TrainError;
use crate::p2p::gossip::{MAX_RECORDS_PER_EXCHANGE, PeerExchange, PeerRecord};
use crate::p2p::mesh_wire::{MeshFrame, mesh_request};
use crate::p2p::peer::PeerId;
use crate::p2p::transport::tls_authenticated_pubkey;

use super::{
    BookEntry, GOSSIP_BURST, GOSSIP_PUSH_TIMEOUT, GossipRx, MAX_ADDR_BOOK, MeshNode, PeerSource,
    dialable,
};

/// How a node runs its gossip (A5). Defaults suit a WAN mesh; tests shorten
/// the interval.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct GossipConfig {
    /// How often to push the node's view to every connected peer (it is also
    /// pushed to each new connection immediately).
    pub interval: Duration,
    /// Stop dialing learned peers once this many are connected (in either
    /// direction).
    pub max_peers: usize,
    /// Bound on one dial (QUIC + mutual TLS + handshake).
    pub dial_timeout: Duration,
    /// Delay before redialing a peer after its first failed dial; doubles per
    /// consecutive failure up to `backoff_max`.
    pub backoff_base: Duration,
    /// Ceiling on the redial delay.
    pub backoff_max: Duration,
    /// Dials in flight at once.
    pub max_concurrent_dials: usize,
    /// How long this node's signed advert counts once pushed. The lifetime
    /// used is at least three intervals and at most
    /// [`MAX_ADVERT_TTL_SECS`](crate::p2p::advert_gossip::MAX_ADVERT_TTL_SECS)
    /// ([`advert_ttl_secs`](Self::advert_ttl_secs)).
    pub advert_ttl: Duration,
    /// Other nodes' adverts the node keeps to relay.
    pub advert_cache: usize,
    /// Of those, the most one member may have relayed: past its share, a
    /// member's new advert only takes the place of one it relayed itself
    /// ([`AdvertCache`](crate::p2p::advert_gossip::AdvertCache)).
    pub advert_cache_per_member: usize,
}

impl Default for GossipConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(30),
            max_peers: 32,
            dial_timeout: Duration::from_secs(10),
            backoff_base: Duration::from_secs(5),
            backoff_max: Duration::from_secs(600),
            max_concurrent_dials: 8,
            advert_ttl: Duration::from_secs(
                crate::p2p::advert_gossip::DEFAULT_ADVERT_TTL_SECS.unsigned_abs(),
            ),
            advert_cache: crate::p2p::advert_gossip::DEFAULT_ADVERT_CACHE,
            advert_cache_per_member: crate::p2p::advert_gossip::DEFAULT_ADVERT_CACHE_PER_MEMBER,
        }
    }
}

impl GossipConfig {
    /// Set [`interval`](Self::interval).
    pub fn with_interval(mut self, interval: Duration) -> Self {
        self.interval = interval;
        self
    }

    /// Set [`max_peers`](Self::max_peers).
    pub fn with_max_peers(mut self, max_peers: usize) -> Self {
        self.max_peers = max_peers;
        self
    }

    /// Set [`dial_timeout`](Self::dial_timeout).
    pub fn with_dial_timeout(mut self, dial_timeout: Duration) -> Self {
        self.dial_timeout = dial_timeout;
        self
    }

    /// Set the redial backoff: `base` after the first failure, doubling, at
    /// most `max`.
    pub fn with_backoff(mut self, base: Duration, max: Duration) -> Self {
        self.backoff_base = base;
        self.backoff_max = max;
        self
    }

    /// Set [`advert_ttl`](Self::advert_ttl).
    pub fn with_advert_ttl(mut self, ttl: Duration) -> Self {
        self.advert_ttl = ttl;
        self
    }

    /// Set [`advert_cache`](Self::advert_cache).
    pub fn with_advert_cache(mut self, nodes: usize) -> Self {
        self.advert_cache = nodes;
        self
    }

    /// Set [`advert_cache_per_member`](Self::advert_cache_per_member).
    pub fn with_advert_cache_per_member(mut self, nodes: usize) -> Self {
        self.advert_cache_per_member = nodes;
        self
    }

    /// The lifetime of the adverts this node signs, in seconds: `advert_ttl`,
    /// at least three push intervals (so one lost push does not age it out),
    /// at most [`MAX_ADVERT_TTL_SECS`](crate::p2p::advert_gossip::MAX_ADVERT_TTL_SECS).
    pub fn advert_ttl_secs(&self) -> i64 {
        let ttl = self
            .advert_ttl
            .max(self.interval.saturating_mul(3))
            .as_secs()
            .max(1);
        i64::try_from(ttl)
            .unwrap_or(i64::MAX)
            .min(crate::p2p::advert_gossip::MAX_ADVERT_TTL_SECS)
    }

    /// The redial delay after `failures` consecutive failed dials.
    pub fn backoff(&self, failures: u32) -> Duration {
        if failures == 0 {
            return Duration::ZERO;
        }
        let factor = 1u32
            .checked_shl(failures.saturating_sub(1))
            .unwrap_or(u32::MAX);
        self.backoff_base
            .checked_mul(factor)
            .unwrap_or(self.backoff_max)
            .min(self.backoff_max)
    }
}

impl MeshNode {
    /// Send a signed peer exchange (A5) to a connected peer. The responder
    /// verifies + learns the advertised addresses and replies `Ack`.
    pub async fn send_gossip(
        &self,
        conn: &quinn::Connection,
        exchange: PeerExchange,
    ) -> Result<(), TrainError> {
        match mesh_request(conn, &MeshFrame::PeerExchange(Box::new(exchange))).await? {
            MeshFrame::Ack => Ok(()),
            MeshFrame::Error { message } => Err(TrainError::other(message)),
            other => Err(TrainError::other(format!(
                "unexpected gossip response: {}",
                other.kind()
            ))),
        }
    }

    /// Build this node's signed peer exchange: its own record, then every
    /// connected peer whose identity TLS verified and whose address is either
    /// confirmed by a dial or the peer's own signed claim. Addresses one
    /// neighbour told us about a third peer are not re-advertised until this
    /// node has reached that peer itself.
    pub async fn build_exchange(&self) -> PeerExchange {
        let mut records = Vec::new();
        if let Some(own) = self.own_record() {
            records.push(own);
        }
        let connected = self.connected_peers().await;
        let book = self.addr_book.read().await;
        for id in connected {
            if records.len() >= MAX_RECORDS_PER_EXCHANGE {
                break;
            }
            if let Some(e) = book.get(&id)
                && (e.confirmed || e.self_advertised)
                && dialable(&e.addr)
            {
                records.push(PeerRecord {
                    pubkey: e.pubkey,
                    addr: e.addr,
                });
            }
        }
        PeerExchange::create(&self.keypair, jiff::Timestamp::now().as_second(), records)
    }

    fn own_record(&self) -> Option<PeerRecord> {
        let addr = (*self.advertise.lock().unwrap_or_else(|p| p.into_inner()))
            .or_else(|| self.local_addr().ok())?;
        (addr.port() != 0).then(|| PeerRecord {
            pubkey: self.keypair.verifying,
            addr,
        })
    }

    // ── gossip (A5) ──────────────────────────────────────────────────────────

    pub(super) fn gossip_running(&self) -> bool {
        self.gossip
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some()
    }

    /// Start gossip: push this node's view to each new connection and every
    /// `cfg.interval`, and dial learned peers within `cfg`'s bounds. Returns
    /// false (and changes nothing) if gossip already runs.
    pub fn start_gossip(&self, cfg: GossipConfig) -> bool {
        {
            let mut g = self.gossip.lock().unwrap_or_else(|p| p.into_inner());
            if g.is_some() {
                return false;
            }
            *g = Some(cfg.clone());
        }
        // Held at most this node's own advert lifetime after a member last
        // relayed it.
        self.adverts
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .set_limits(
                cfg.advert_cache,
                cfg.advert_cache_per_member,
                cfg.advert_ttl_secs(),
                jiff::Timestamp::now().as_second(),
            );
        let weak = self.me.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(cfg.interval.max(Duration::from_millis(50)));
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                let wake = match weak.upgrade() {
                    Some(node) => node,
                    None => break,
                };
                let periodic = tokio::select! {
                    _ = tick.tick() => true,
                    _ = wake.wake.notified() => false,
                };
                if wake.server.is_endpoint_closed() {
                    break;
                }
                wake.dial_candidates(&cfg).await;
                if periodic {
                    wake.push_gossip_all().await;
                    wake.push_adverts_all().await;
                }
            }
        });
        // Push to connections that predate gossip.
        if let Some(node) = self.me.upgrade() {
            tokio::spawn(async move {
                node.push_gossip_all().await;
                node.push_adverts_all().await;
            });
        }
        true
    }

    async fn push_gossip_all(&self) {
        let conns: Vec<(PeerId, quinn::Connection)> = self
            .connections
            .read()
            .await
            .iter()
            .map(|(id, c)| (id.clone(), c.clone()))
            .collect();
        let pushes = conns.iter().map(|(id, conn)| self.push_gossip(id, conn));
        futures::future::join_all(pushes).await;
    }

    pub(super) async fn push_gossip(&self, peer: &PeerId, conn: &quinn::Connection) {
        let ex = self.build_exchange().await;
        match tokio::time::timeout(GOSSIP_PUSH_TIMEOUT, self.send_gossip(conn, ex)).await {
            Ok(Ok(())) => {}
            Ok(Err(e)) => tracing::debug!("gossip to {peer}: {e}"),
            Err(_) => tracing::debug!("gossip to {peer}: no ack within {GOSSIP_PUSH_TIMEOUT:?}"),
        }
    }

    /// Dial address-book peers that are not connected, not backing off, and
    /// not already being dialed — up to `cfg.max_peers` connections and
    /// `cfg.max_concurrent_dials` dials in flight. Seeds go first.
    async fn dial_candidates(&self, cfg: &GossipConfig) {
        let connected: HashSet<PeerId> = self.connected_peers().await.into_iter().collect();
        if connected.len() >= cfg.max_peers {
            return;
        }
        let now = Instant::now();
        let picks: Vec<(PeerId, SocketAddr, [u8; 32])> = {
            let book = self.addr_book.read().await;
            let mut dialing = self.dialing.lock().unwrap_or_else(|p| p.into_inner());
            let room = cfg
                .max_peers
                .saturating_sub(connected.len() + dialing.len())
                .min(cfg.max_concurrent_dials.saturating_sub(dialing.len()));
            let mut cands: Vec<(&PeerId, &BookEntry)> = book
                .iter()
                .filter(|(id, e)| {
                    **id != self.node_id
                        && !connected.contains(*id)
                        && !dialing.contains(*id)
                        && dialable(&e.addr)
                        && e.next_dial.is_none_or(|t| t <= now)
                })
                .collect();
            cands.sort_by_key(|(_, e)| (e.source != PeerSource::Seed, e.failures));
            let picks: Vec<_> = cands
                .into_iter()
                .take(room)
                .map(|(id, e)| (id.clone(), e.addr, e.pubkey.to_bytes()))
                .collect();
            for (id, _, _) in &picks {
                dialing.insert(id.clone());
            }
            picks
        };
        for (id, addr, pubkey) in picks {
            let Some(node) = self.me.upgrade() else {
                return;
            };
            let cfg = cfg.clone();
            tokio::spawn(async move {
                let result = match VerifyingKey::from_bytes(&pubkey) {
                    Ok(key) => {
                        tokio::time::timeout(
                            cfg.dial_timeout,
                            node.dial(addr, id.clone(), key, pubkey),
                        )
                        .await
                    }
                    Err(e) => Ok(Err(TrainError::other(format!("peer pubkey: {e}")))),
                };
                let ok = matches!(result, Ok(Ok(_)));
                match result {
                    Ok(Ok(_)) => tracing::info!("mesh: connected to {id} at {addr}"),
                    Ok(Err(e)) => tracing::debug!("mesh: dial {id} at {addr} failed: {e}"),
                    Err(_) => tracing::debug!("mesh: dial {id} at {addr} timed out"),
                }
                if !ok {
                    let mut book = node.addr_book.write().await;
                    if let Some(e) = book.get_mut(&id) {
                        e.failures = e.failures.saturating_add(1);
                        e.next_dial = Some(Instant::now() + cfg.backoff(e.failures));
                    }
                }
                node.dialing
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(&id);
            });
        }
    }

    /// A5: verify a gossiped peer exchange and learn what it advertises.
    ///
    /// The exchange must come from the peer at the other end of THIS
    /// connection (its `from` equals the TLS-authenticated id) and verify
    /// against that connection's TLS key, so a peer cannot relay or forge
    /// another peer's view. Then: bounded size, fresh, not older than the last
    /// one from the same sender, and within the per-sender rate limit. Gossip
    /// writes only the address book — never the peer registry, never trust.
    pub(super) async fn handle_peer_exchange(
        &self,
        peer: &PeerId,
        conn: &quinn::Connection,
        ex: PeerExchange,
    ) -> MeshFrame {
        let reject = |why: &str| MeshFrame::Error {
            message: format!("peer exchange {why} (rejected)"),
        };
        // Bound the message before any work: a single (authenticated but only
        // Anonymous) peer must not flood us in one exchange.
        if !ex.within_size_limit() {
            return reject("exceeds the record limit");
        }
        // Drop stale replays (issued_at is a finite-window guard).
        let now = jiff::Timestamp::now().as_second();
        if !ex.is_fresh(now) {
            return reject("is stale or future-dated");
        }
        if ex.from != *peer {
            return reject(&format!(
                "claims to be from {}, but this connection is authenticated as {peer}",
                ex.from
            ));
        }
        // The key TLS authenticated on this connection; a legacy peer (no
        // client cert) falls back to its registry entry.
        let sender_key = match tls_authenticated_pubkey(conn) {
            Some(k) => VerifyingKey::from_bytes(&k).ok(),
            None => self.server.peers.read().await.get(peer).map(|p| p.pubkey),
        };
        let Some(sender_key) = sender_key else {
            return reject("from a sender whose key is unknown");
        };
        if !ex.verify(&sender_key) {
            return reject("signature failed to verify");
        }
        {
            let mut rx = self.gossip_rx.lock().unwrap_or_else(|p| p.into_inner());
            let state = rx.entry(peer.clone()).or_insert(GossipRx {
                last_issued_at: i64::MIN,
                tokens: GOSSIP_BURST,
                refilled: Instant::now(),
            });
            let elapsed = state.refilled.elapsed().as_secs_f64();
            state.tokens = (state.tokens + elapsed).min(GOSSIP_BURST);
            state.refilled = Instant::now();
            if ex.issued_at < state.last_issued_at {
                return reject("is older than one already accepted from this peer");
            }
            if state.tokens < 1.0 {
                return reject("arrived too soon after the last one (rate limited)");
            }
            state.tokens -= 1.0;
            state.last_issued_at = ex.issued_at;
        }
        let observed_ip = conn.remote_address().ip();
        let mut changed = false;
        let mut book = self.addr_book.write().await;
        for record in &ex.records {
            let id = record.peer_id();
            // Never learn our own address back from a peer.
            if id == self.node_id {
                continue;
            }
            let own = id == ex.from;
            let mut addr = record.addr;
            if addr.ip().is_unspecified() {
                // A wildcard is only meaningful in the sender's OWN record: it
                // means "my listen port, at whatever IP you see me on".
                if !own {
                    continue;
                }
                addr.set_ip(observed_ip);
            }
            if !dialable(&addr) {
                continue;
            }
            let room = book.len() < MAX_ADDR_BOOK;
            match book.get_mut(&id) {
                Some(e) => {
                    // The peer's own signed claim about where it listens wins;
                    // a third party's claim never overrides an address this
                    // node has confirmed or was given as a seed.
                    let may_update =
                        own || (!e.confirmed && !e.self_advertised && e.source != PeerSource::Seed);
                    if may_update && e.addr != addr {
                        e.addr = addr;
                        e.confirmed = false;
                        e.failures = 0;
                        e.next_dial = None;
                        changed = true;
                    }
                    if own {
                        e.self_advertised = true;
                    }
                }
                // Cap total growth: stop taking NEW ids once the book is full
                // (bounds memory against a flood of distinct keys across many
                // exchanges).
                None if room => {
                    book.insert(
                        id,
                        BookEntry {
                            pubkey: record.pubkey,
                            addr,
                            source: if own {
                                PeerSource::Inbound
                            } else {
                                PeerSource::Gossip
                            },
                            confirmed: false,
                            self_advertised: own,
                            failures: 0,
                            next_dial: None,
                        },
                    );
                    changed = true;
                }
                None => {}
            }
        }
        drop(book);
        if changed {
            self.wake.notify_one();
        }
        MeshFrame::Ack
    }
}
