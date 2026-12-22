// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Gossip of adverts (PARTICIPATION.md P9): signed adverts that members relay,
//! and the bounded cache a node keeps them in.
//!
//! A node answers `AdvertRequest` only for itself, so without gossip `blut
//! cluster status` sees only the nodes its seed is connected to. With gossip
//! each node signs its own [`NodeAdvert`] with its mesh identity key
//! ([`SignedAdvert::sign`]) and pushes it, with the adverts it has verified
//! from others, to the members it is connected to. A member is a peer this
//! node's registry trusts at [`ADVERT_TRUST`](crate::p2p::node::ADVERT_TRUST)
//! or more, the same rule the direct advert follows, so an advert travels only
//! along trust edges at `registered` or more.
//!
//! **What a relayer cannot do.** The signature covers the advert byte for
//! byte, and the advert must name the key that signed it (its `peer_id` and
//! the Ed25519 half of its `pubkey` line), so a relayer can neither change
//! what a node said about itself (its capacity, profile, speed or load) nor
//! speak for a node whose key it does not hold. Each advert carries a
//! generation and an expiry, both signed:
//!
//! - an advert past its expiry, one issued more than
//!   [`ADVERT_FUTURE_SKEW_SECS`] in the future, or one whose lifetime exceeds
//!   [`MAX_ADVERT_TTL_SECS`] is refused;
//! - an advert with an older generation than the one cached for that node
//!   is a replay and is refused, and a different advert under the same
//!   generation is refused as a conflict.
//!
//! **Peer text.** Every string an advert carries is checked where it enters
//! ([`SignedAdvert::verify`], with [`crate::p2p::peer_text`]): its node
//! identity is empty or a node name, and its host, code identity and
//! profiles are bounded free text with no control or text-direction
//! character. A refusal quotes peer text only escaped.
//!
//! An advert that withholds its details ([`NodeAdvert::withheld`]) is never
//! relayed. A relayed advert says nothing about where the node is: its
//! `peers` list is emptied before signing, and gossip never dials, trusts or
//! binds a node identity on the strength of an advert ([`crate::broker::history`]
//! binds only an authenticated peer's own direct advert). The node that takes
//! a pushed advert also asks the one key check of key rotation
//! ([`crate::p2p::rotation::check_key`]) and refuses an advert whose key is
//! retired, or that names a node bound to another key.
//!
//! **The cache** ([`AdvertCache`]) is built so that a flood of adverts signed
//! by throwaway keys cannot push real nodes out:
//!
//! - each signer holds one entry (its newest generation), and each relaying
//!   member at most a share of the cache ([`AdvertCache::per_member`]);
//!   past its share, a member's new advert can only take the place of one
//!   it relayed itself;
//! - an entry is held until its expiry, but at most this node's own advert
//!   lifetime ([`AdvertCache::hold_secs`]) after a member last relayed it,
//!   so a far-future expiry buys nothing, and stale entries age out once no
//!   one relays them;
//! - entries are ranked by [`Standing`] (a signer this node's registry trusts
//!   at `registered` or more, over one it does not), then by how long they
//!   are held. A full cache takes a newcomer only in place of an entry that
//!   ranks strictly below it, so an unknown signer never evicts a vouched
//!   one.

use std::collections::HashMap;

use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::error::TrainError;
use crate::p2p::cluster::{NodeAdvert, pubkey_line};
use crate::p2p::crypto::KeyPair;
use crate::p2p::peer::PeerId;
use crate::p2p::peer_text;

/// Domain-separation tag for an advert signature.
const ADVERT_SIG_DOMAIN: &[u8] = b"blut-node-advert-v1\0";

/// The largest signed advert body accepted, in bytes.
pub const MAX_ADVERT_BODY: usize = 32 * 1024;

/// The most adverts one gossip message (or one advert's relayed list) may
/// carry.
pub const MAX_ADVERTS_PER_MESSAGE: usize = 256;

/// The longest lifetime (expiry minus issue time) an advert may claim.
pub const MAX_ADVERT_TTL_SECS: i64 = 3600;

/// The lifetime of the adverts a node signs by default, and how long a cache
/// holds an advert after a member last relayed it.
pub const DEFAULT_ADVERT_TTL_SECS: i64 = 300;

/// How far into the future an advert's issue time may be (clock skew).
pub const ADVERT_FUTURE_SKEW_SECS: i64 = 60;

/// Nodes a cache holds by default.
pub const DEFAULT_ADVERT_CACHE: usize = 256;

/// Nodes a cache holds by default from one relaying member.
pub const DEFAULT_ADVERT_CACHE_PER_MEMBER: usize = 64;

/// The most profiles an advert may name.
pub const MAX_ADVERT_PROFILES: usize = 64;

/// The most characters of peer text a refusal quotes.
const SHOWN_CHARS: usize = 80;

/// An advert as it travels: the signer's key, the signed claim as JSON, and
/// the signature. A relayer passes it on byte for byte, so a field a newer
/// node adds still verifies on an older one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedAdvert {
    /// The signer's Ed25519 key, 64 hex.
    pub key: String,
    /// The signed [`AdvertClaim`], as JSON.
    pub body: String,
    /// Ed25519 signature by `key` over a domain tag and `body`, 128 hex.
    pub signature: String,
}

/// What a signed advert says: the advert, its generation and its lifetime.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AdvertClaim {
    pub advert: NodeAdvert,
    /// Grows with every advert the node signs, across restarts (it is at
    /// least the signing time in microseconds).
    pub generation: u64,
    /// When it was signed (unix seconds).
    pub issued_at: i64,
    /// When it stops counting (unix seconds).
    pub expires_at: i64,
}

/// Why a gossiped advert was refused. Peer text in it is escaped
/// ([`peer_text::escape`]) and cut short, so it can be logged or sent back.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum AdvertRejection {
    #[error("advert body is {0} bytes, more than {}", MAX_ADVERT_BODY)]
    TooLarge(usize),
    #[error("advert key is not an Ed25519 key: {0}")]
    BadKey(String),
    #[error("advert signature failed to verify")]
    BadSignature,
    #[error("advert does not parse: {0}")]
    Malformed(String),
    #[error("advert names {claimed}, not the key that signed it ({signer})")]
    WrongIdentity { claimed: String, signer: String },
    #[error("advert of {0} withholds its details; it is never relayed")]
    Withheld(String),
    #[error("advert of {peer} has a {field} that is refused: {why}")]
    BadText {
        peer: String,
        field: &'static str,
        why: &'static str,
    },
    #[error("advert of {peer} expired {ago}s ago")]
    Expired { peer: String, ago: i64 },
    #[error("advert of {peer} is issued {ahead}s in the future")]
    FutureDated { peer: String, ahead: i64 },
    #[error(
        "advert of {peer} claims a lifetime of {ttl}s (at most {}s)",
        MAX_ADVERT_TTL_SECS
    )]
    BadLifetime { peer: String, ttl: i64 },
    #[error("advert of {peer} has generation {got}, older than the cached {have} (a replay)")]
    Replayed { peer: String, have: u64, got: u64 },
    #[error("advert of {peer} differs from the cached one under the same generation {generation}")]
    Conflict { peer: String, generation: u64 },
    #[error("advert of {peer} names node {node}, which this node refuses for that key: {why}")]
    KeyRefused {
        peer: String,
        node: String,
        why: String,
    },
    #[error(
        "member {via} already holds its share of {held} adverts here, and the advert of {peer} \
         ranks below each"
    )]
    MemberFull {
        via: String,
        peer: String,
        held: usize,
    },
    #[error("advert cache is full and the advert of {0} ranks below every cached one")]
    CacheFull(String),
}

impl AdvertRejection {
    /// The refusal of `peer`'s advert naming `node`, from the key check of
    /// key rotation ([`crate::p2p::rotation::check_key`]); `None` when the
    /// check does not refuse it.
    pub fn key_refused(
        peer: &PeerId,
        node: &str,
        check: &crate::p2p::rotation::KeyCheck,
    ) -> Option<Self> {
        use crate::p2p::rotation::KeyCheck;
        let why = match check {
            KeyCheck::Retired { successor, seq } => {
                format!("its key was retired here by rotation {seq} to {successor}")
            }
            KeyCheck::Conflict { bound } => {
                format!("the node is bound here to {}", shown(bound))
            }
            _ => return None,
        };
        Some(Self::KeyRefused {
            peer: peer.to_string(),
            node: shown(node),
            why,
        })
    }
}

/// A gossiped advert whose signature, identity, text and lifetime checked
/// out.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct VerifiedAdvert {
    /// The node that signed it.
    pub peer: PeerId,
    /// Its Ed25519 key.
    pub key: VerifyingKey,
    /// What it says about itself (no `peers`, no relayed adverts).
    pub advert: NodeAdvert,
    pub generation: u64,
    pub issued_at: i64,
    pub expires_at: i64,
    /// The advert as received, to relay unchanged.
    pub signed: SignedAdvert,
}

impl VerifiedAdvert {
    /// Seconds since the node signed it at `now` (0 for a clock ahead of
    /// ours).
    pub fn age_secs(&self, now: i64) -> u64 {
        u64::try_from(now.saturating_sub(self.issued_at)).unwrap_or(0)
    }
}

impl SignedAdvert {
    /// Sign `advert` as `keypair`'s, `generation`, issued at `issued_at`
    /// (unix seconds) and good for `ttl_secs`. The advert is made to name
    /// the signer (its `peer_id` and `pubkey` line), and its `peers` and
    /// relayed adverts are dropped: a gossiped advert describes the node,
    /// not where its neighbours are.
    pub fn sign(
        keypair: &KeyPair,
        mut advert: NodeAdvert,
        generation: u64,
        issued_at: i64,
        ttl_secs: i64,
    ) -> Result<Self, TrainError> {
        advert.peer_id = PeerId::from_pubkey(&keypair.verifying).to_string();
        advert.pubkey = pubkey_line(keypair);
        advert.withheld = false;
        advert.peers.clear();
        advert.relayed.clear();
        let claim = AdvertClaim {
            advert,
            generation,
            issued_at,
            expires_at: issued_at.saturating_add(ttl_secs.max(1)),
        };
        let body = serde_json::to_string(&claim)
            .map_err(|e| TrainError::other(format!("encode advert: {e}")))?;
        Ok(Self::sign_body(keypair, body))
    }

    /// Sign `body` as it stands (tests build bodies a correct node never
    /// would).
    pub(crate) fn sign_body(keypair: &KeyPair, body: String) -> Self {
        let signature = keypair.sign(&signed_bytes(&body));
        Self {
            key: faster_hex::hex_string(keypair.verifying.as_bytes()),
            body,
            signature: faster_hex::hex_string(&signature.to_bytes()),
        }
    }

    /// Check the advert at `now` (unix seconds): its size, its signature,
    /// that it names the key that signed it, that it does not withhold,
    /// that every string in it is acceptable peer text ([`check_text`]),
    /// and that it is within its lifetime.
    pub fn verify(&self, now: i64) -> Result<VerifiedAdvert, AdvertRejection> {
        if self.body.len() > MAX_ADVERT_BODY {
            return Err(AdvertRejection::TooLarge(self.body.len()));
        }
        let key = decode_key(&self.key)?;
        let mut sig = [0u8; 64];
        if self.signature.len() != 128
            || faster_hex::hex_decode(self.signature.as_bytes(), &mut sig).is_err()
        {
            return Err(AdvertRejection::BadSignature);
        }
        key.verify_strict(&signed_bytes(&self.body), &Signature::from_bytes(&sig))
            .map_err(|_| AdvertRejection::BadSignature)?;
        let claim: AdvertClaim = serde_json::from_str(&self.body)
            .map_err(|e| AdvertRejection::Malformed(shown(&e.to_string())))?;
        let peer = PeerId::from_pubkey(&key);
        let signer = peer.to_string();
        if !names_key(&claim.advert, &signer, &key) {
            return Err(AdvertRejection::WrongIdentity {
                claimed: shown(&claim.advert.peer_id),
                signer,
            });
        }
        if claim.advert.withheld {
            return Err(AdvertRejection::Withheld(signer));
        }
        check_text(&claim.advert).map_err(|(field, why)| AdvertRejection::BadText {
            peer: signer.clone(),
            field,
            why,
        })?;
        let ttl = claim.expires_at.saturating_sub(claim.issued_at);
        if ttl <= 0 || ttl > MAX_ADVERT_TTL_SECS {
            return Err(AdvertRejection::BadLifetime { peer: signer, ttl });
        }
        let ahead = claim.issued_at.saturating_sub(now);
        if ahead > ADVERT_FUTURE_SKEW_SECS {
            return Err(AdvertRejection::FutureDated {
                peer: signer,
                ahead,
            });
        }
        if claim.expires_at <= now {
            return Err(AdvertRejection::Expired {
                peer: signer,
                ago: now.saturating_sub(claim.expires_at),
            });
        }
        let AdvertClaim {
            mut advert,
            generation,
            issued_at,
            expires_at,
        } = claim;
        advert.peers.clear();
        advert.relayed.clear();
        Ok(VerifiedAdvert {
            peer,
            key,
            advert,
            generation,
            issued_at,
            expires_at,
            signed: self.clone(),
        })
    }

    /// The signer's peer id, if `key` is a valid key (unverified).
    fn signer(&self) -> Option<PeerId> {
        decode_key(&self.key).ok().map(|k| PeerId::from_pubkey(&k))
    }
}

/// Whether `advert` names `key` as its own: its peer id is `signer`, and its
/// `pubkey` line is 128 hex whose Ed25519 half is `key`. The line is checked
/// to be hex before it is cut, so a multi-byte character cannot split it.
fn names_key(advert: &NodeAdvert, signer: &str, key: &VerifyingKey) -> bool {
    let line = advert.pubkey.as_bytes();
    advert.peer_id == signer
        && line.len() == 128
        && line.iter().all(u8::is_ascii_hexdigit)
        && line[..64].eq_ignore_ascii_case(faster_hex::hex_string(key.as_bytes()).as_bytes())
}

/// Every string a gossiped advert carries, checked as peer text
/// ([`peer_text`]): the node identity is empty or a node name; the host, the
/// code identity and each profile are free text of at most
/// [`peer_text::MAX_FREE_TEXT`] bytes with no control or text-direction
/// character; at most [`MAX_ADVERT_PROFILES`] profiles. The first field
/// refused, and why.
pub fn check_text(advert: &NodeAdvert) -> Result<(), (&'static str, &'static str)> {
    let free = |field: &'static str, text: &str| {
        peer_text::check_free_text(text, peer_text::MAX_FREE_TEXT).map_err(|why| (field, why))
    };
    if !advert.node.is_empty() {
        peer_text::check_node_name(&advert.node).map_err(|why| ("node", why))?;
    }
    free("host", &advert.host)?;
    free("code", &advert.code)?;
    if let Some(profile) = &advert.profile {
        free("profile", profile)?;
    }
    if advert.profiles.len() > MAX_ADVERT_PROFILES {
        return Err(("profiles", "it names more than 64 profiles"));
    }
    for profile in &advert.profiles {
        free("profiles", profile)?;
    }
    Ok(())
}

/// Peer text for a refusal: escaped, and cut to [`SHOWN_CHARS`].
fn shown(text: &str) -> String {
    let escaped = peer_text::escape(text);
    if escaped.chars().count() <= SHOWN_CHARS {
        return escaped.into_owned();
    }
    let mut cut: String = escaped.chars().take(SHOWN_CHARS - 1).collect();
    cut.push('~');
    cut
}

fn signed_bytes(body: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(ADVERT_SIG_DOMAIN.len() + body.len());
    bytes.extend_from_slice(ADVERT_SIG_DOMAIN);
    bytes.extend_from_slice(body.as_bytes());
    bytes
}

fn decode_key(hex: &str) -> Result<VerifyingKey, AdvertRejection> {
    let mut key = [0u8; 32];
    if hex.len() != 64 || faster_hex::hex_decode(hex.as_bytes(), &mut key).is_err() {
        return Err(AdvertRejection::BadKey(format!(
            "{} hex characters",
            hex.len()
        )));
    }
    VerifyingKey::from_bytes(&key).map_err(|e| AdvertRejection::BadKey(e.to_string()))
}

/// How far the node holding a cache vouches for an advert's signer itself:
/// the cache's first ranking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Standing {
    /// A key this node's registry does not trust at `registered` or more:
    /// known here only because a member relayed its advert.
    Unknown,
    /// A key this node's registry trusts at `registered` or more: the owner
    /// vouched for it directly. A member pushing its own advert is one.
    Vouched,
}

/// One cached advert, the member that relayed it, and how it ranks.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CachedAdvert {
    pub advert: VerifiedAdvert,
    /// The member that pushed it here.
    pub via: PeerId,
    /// Whether this node vouches for its signer.
    pub standing: Standing,
    /// When this node stops holding it (unix seconds): its expiry, but at
    /// most the cache's hold time after a member last relayed it.
    pub held_until: i64,
}

impl CachedAdvert {
    /// What the cache ranks it by: standing, then how long it is held.
    fn rank(&self) -> (Standing, i64) {
        (self.standing, self.held_until)
    }
}

/// What [`AdvertCache::offer`] did with an advert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Offered {
    /// A node the cache did not hold.
    New,
    /// A newer generation of a node it held.
    Newer,
    /// The advert it already held (now held for longer).
    Same,
}

/// The verified adverts of other nodes: at most `capacity` of them, at most
/// `per_member` from one relaying member, each held until it expires or
/// `hold_secs` after a member last relayed it, whichever comes first.
#[derive(Debug)]
pub struct AdvertCache {
    capacity: usize,
    per_member: usize,
    hold_secs: i64,
    entries: HashMap<PeerId, CachedAdvert>,
}

impl Default for AdvertCache {
    fn default() -> Self {
        Self::new(DEFAULT_ADVERT_CACHE)
    }
}

impl AdvertCache {
    /// An empty cache that holds at most `capacity` nodes, at most
    /// [`DEFAULT_ADVERT_CACHE_PER_MEMBER`] from one member, each at most
    /// [`DEFAULT_ADVERT_TTL_SECS`] after a member last relayed it.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            per_member: DEFAULT_ADVERT_CACHE_PER_MEMBER,
            hold_secs: DEFAULT_ADVERT_TTL_SECS,
            entries: HashMap::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// The most nodes one relaying member may hold here.
    pub fn per_member(&self) -> usize {
        self.per_member
    }

    /// How long an advert is held after a member last relayed it, at most
    /// (seconds).
    pub fn hold_secs(&self) -> i64 {
        self.hold_secs
    }

    /// Nodes held, ones no longer held included until the next prune.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Hold at most `capacity` nodes, `per_member` from one member, each at
    /// most `hold_secs` (at least 1) past `now`, from now on: entries no
    /// longer held at `now` go, then the lowest-ranked of a member over its
    /// share, then the lowest-ranked overall.
    pub fn set_limits(&mut self, capacity: usize, per_member: usize, hold_secs: i64, now: i64) {
        self.capacity = capacity;
        self.per_member = per_member;
        self.hold_secs = hold_secs.max(1);
        let latest = now.saturating_add(self.hold_secs);
        for c in self.entries.values_mut() {
            c.held_until = c.held_until.min(latest);
        }
        self.prune(now);
        let mut members: Vec<PeerId> = self.entries.values().map(|c| c.via.clone()).collect();
        members.sort_by_key(|id| id.0);
        members.dedup();
        for via in members {
            while self.held_from(&via) > self.per_member {
                self.evict_lowest(|c| c.via == via);
            }
        }
        while self.entries.len() > self.capacity {
            self.evict_lowest(|_| true);
        }
    }

    /// The cached advert of `peer`, held or not.
    pub fn get(&self, peer: &PeerId) -> Option<&CachedAdvert> {
        self.entries.get(peer)
    }

    /// Whether `signed` is byte for byte the advert cached for its signer
    /// and still held at `now`, so it need not be verified again.
    pub fn holds(&self, signed: &SignedAdvert, now: i64) -> bool {
        signed
            .signer()
            .and_then(|peer| self.entries.get(&peer))
            .is_some_and(|c| c.advert.signed == *signed && c.held_until > now)
    }

    /// [`holds`](Self::holds), and if so, a member relayed it again at
    /// `now`: hold it for longer (never past its expiry).
    pub fn refresh(&mut self, signed: &SignedAdvert, now: i64) -> bool {
        if !self.holds(signed, now) {
            return false;
        }
        let hold = self.hold_secs;
        if let Some(c) = signed.signer().and_then(|p| self.entries.get_mut(&p)) {
            c.held_until = c.held_until.max(held_until(&c.advert, now, hold));
        }
        true
    }

    /// Take `advert`, relayed by member `via`, whose signer has `standing`
    /// here, at `now`.
    ///
    /// - A newer generation of a node held replaces it, and moves to `via`
    ///   only within `via`'s share. An older generation is a replay, a
    ///   different advert under the same generation a conflict, and the same
    ///   advert is held for longer.
    /// - A node not held: when `via` already holds its share, it takes the
    ///   place of `via`'s own lowest-ranked entry, and only if it ranks above
    ///   it. Otherwise, when the cache is full, it takes the place of the
    ///   lowest-ranked entry, and only if it ranks above it.
    ///
    /// Rank is [`Standing`], then how long the entry is held: an advert's
    /// expiry counts only up to [`hold_secs`](Self::hold_secs) past `now`.
    pub fn offer(
        &mut self,
        advert: VerifiedAdvert,
        via: PeerId,
        standing: Standing,
        now: i64,
    ) -> Result<Offered, AdvertRejection> {
        self.prune(now);
        let peer = advert.peer.clone();
        if advert.expires_at <= now {
            return Err(AdvertRejection::Expired {
                peer: peer.to_string(),
                ago: now.saturating_sub(advert.expires_at),
            });
        }
        let held_until = held_until(&advert, now, self.hold_secs);
        match self.entries.get(&peer) {
            Some(held) if advert.generation < held.advert.generation => {
                Err(AdvertRejection::Replayed {
                    peer: peer.to_string(),
                    have: held.advert.generation,
                    got: advert.generation,
                })
            }
            Some(held) if advert.generation == held.advert.generation => {
                if held.advert.signed.body != advert.signed.body {
                    return Err(AdvertRejection::Conflict {
                        peer: peer.to_string(),
                        generation: advert.generation,
                    });
                }
                if let Some(c) = self.entries.get_mut(&peer) {
                    c.held_until = c.held_until.max(held_until);
                    c.standing = standing;
                }
                Ok(Offered::Same)
            }
            Some(held) => {
                let via = if held.via == via || self.held_from(&via) < self.per_member {
                    via
                } else {
                    held.via.clone()
                };
                self.entries.insert(
                    peer,
                    CachedAdvert {
                        advert,
                        via,
                        standing,
                        held_until,
                    },
                );
                Ok(Offered::Newer)
            }
            None => {
                let rank = (standing, held_until);
                let held = self.held_from(&via);
                if held >= self.per_member {
                    if !self.evict_below(rank, |c| c.via == via) {
                        return Err(AdvertRejection::MemberFull {
                            via: via.to_string(),
                            peer: peer.to_string(),
                            held,
                        });
                    }
                } else if self.entries.len() >= self.capacity && !self.evict_below(rank, |_| true) {
                    return Err(AdvertRejection::CacheFull(peer.to_string()));
                }
                self.entries.insert(
                    peer,
                    CachedAdvert {
                        advert,
                        via,
                        standing,
                        held_until,
                    },
                );
                Ok(Offered::New)
            }
        }
    }

    /// The adverts still held at `now`, the highest-ranked first; the rest
    /// are dropped.
    pub fn current(&mut self, now: i64) -> Vec<CachedAdvert> {
        self.prune(now);
        let mut out: Vec<CachedAdvert> = self.entries.values().cloned().collect();
        out.sort_by(|a, b| {
            b.rank()
                .cmp(&a.rank())
                .then_with(|| b.advert.issued_at.cmp(&a.advert.issued_at))
                .then_with(|| a.advert.peer.0.cmp(&b.advert.peer.0))
        });
        out
    }

    /// Drop every entry no longer held at `now`.
    pub fn prune(&mut self, now: i64) {
        self.entries.retain(|_, c| c.held_until > now);
    }

    /// Drop the adverts signed by `peers` (keys a rotation retired).
    pub fn forget(&mut self, peers: &[PeerId]) {
        for peer in peers {
            self.entries.remove(peer);
        }
    }

    /// Entries relayed by `via`.
    fn held_from(&self, via: &PeerId) -> usize {
        self.entries.values().filter(|c| c.via == *via).count()
    }

    /// The lowest-ranked entry that `keep` selects (ties by peer id).
    fn lowest(&self, keep: impl Fn(&CachedAdvert) -> bool) -> Option<(PeerId, (Standing, i64))> {
        self.entries
            .iter()
            .filter(|(_, c)| keep(c))
            .min_by_key(|(id, c)| (c.rank(), id.0))
            .map(|(id, c)| (id.clone(), c.rank()))
    }

    /// Drop the lowest-ranked entry that `keep` selects, if it ranks below
    /// `rank`; whether one went.
    fn evict_below(&mut self, rank: (Standing, i64), keep: impl Fn(&CachedAdvert) -> bool) -> bool {
        match self.lowest(keep) {
            Some((id, lowest)) if lowest < rank => {
                self.entries.remove(&id);
                true
            }
            _ => false,
        }
    }

    fn evict_lowest(&mut self, keep: impl Fn(&CachedAdvert) -> bool) {
        if let Some((id, _)) = self.lowest(keep) {
            self.entries.remove(&id);
        }
    }
}

/// When a cache that a member relayed `advert` to at `now` stops holding it:
/// its expiry, but at most `hold_secs` (at least 1) past `now`.
fn held_until(advert: &VerifiedAdvert, now: i64, hold_secs: i64) -> i64 {
    advert.expires_at.min(now.saturating_add(hold_secs.max(1)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p::cluster::NodeCapacity;

    const NOW: i64 = 1_800_000_000;

    fn advert(name: &str) -> NodeAdvert {
        NodeAdvert {
            node: name.into(),
            host: format!("{name}-host"),
            worker: true,
            capacity: NodeCapacity::new(8, 16 << 30, 1, 4),
            profile: Some("away".into()),
            speed: Some(1.5),
            ..NodeAdvert::default()
        }
    }

    fn signed(kp: &KeyPair, generation: u64, issued_at: i64, ttl: i64) -> SignedAdvert {
        SignedAdvert::sign(kp, advert("n"), generation, issued_at, ttl).unwrap()
    }

    /// Re-sign `s`'s body after `edit` changes its claim, as `kp`.
    fn resigned(
        kp: &KeyPair,
        s: &SignedAdvert,
        edit: impl FnOnce(&mut AdvertClaim),
    ) -> SignedAdvert {
        let mut claim: AdvertClaim = serde_json::from_str(&s.body).unwrap();
        edit(&mut claim);
        SignedAdvert::sign_body(kp, serde_json::to_string(&claim).unwrap())
    }

    fn member() -> PeerId {
        PeerId::from_pubkey(&KeyPair::generate().verifying)
    }

    /// The verified advert of a new key, issued at `issued` for `ttl`.
    fn fresh(issued: i64, ttl: i64) -> VerifiedAdvert {
        signed(&KeyPair::generate(), 1, issued, ttl)
            .verify(NOW)
            .unwrap()
    }

    #[test]
    fn a_signed_advert_verifies_and_names_its_signer() {
        let kp = KeyPair::generate();
        let mut input = advert("desk");
        input.peers.push(crate::p2p::cluster::AdvertPeer::new(
            &KeyPair::generate().verifying,
            "127.0.0.1:9".parse().unwrap(),
        ));
        input.peer_id = "someone-else".into();
        let s = SignedAdvert::sign(&kp, input, 7, NOW, 300).unwrap();
        let v = s.verify(NOW + 10).unwrap();
        assert_eq!(v.peer, PeerId::from_pubkey(&kp.verifying));
        assert_eq!(
            v.advert.peer_id,
            v.peer.to_string(),
            "sign names the signer"
        );
        assert_eq!(v.advert.pubkey, pubkey_line(&kp));
        assert!(v.advert.peers.is_empty(), "no neighbours travel");
        assert_eq!(
            (v.generation, v.issued_at, v.expires_at),
            (7, NOW, NOW + 300)
        );
        assert_eq!(v.advert.capacity.cpus, 8);
        assert_eq!(v.age_secs(NOW + 10), 10);
        assert_eq!(v.age_secs(NOW - 5), 0);
        // It travels as JSON and still verifies.
        let back: SignedAdvert = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back.verify(NOW).unwrap(), v);
    }

    #[test]
    fn a_tampered_or_resigned_advert_is_refused() {
        let kp = KeyPair::generate();
        let s = signed(&kp, 1, NOW, 300);
        // A relayer raises the capacity it carries.
        let mut tampered = s.clone();
        tampered.body = tampered.body.replace("\"cpus\":8", "\"cpus\":64");
        assert_ne!(tampered.body, s.body);
        assert_eq!(tampered.verify(NOW), Err(AdvertRejection::BadSignature));
        // A relayer swaps in its own key: the signature is not its.
        let mut swapped = s.clone();
        swapped.key = faster_hex::hex_string(KeyPair::generate().verifying.as_bytes());
        assert_eq!(swapped.verify(NOW), Err(AdvertRejection::BadSignature));
        // A relayer signs, with its own key, an advert naming another node.
        let mallory = KeyPair::generate();
        let claims_kp = resigned(&mallory, &s, |_| {});
        assert!(matches!(
            claims_kp.verify(NOW),
            Err(AdvertRejection::WrongIdentity { .. })
        ));
        // Naming the right peer id but another node's key line.
        let other_line = resigned(&mallory, &s, |c| {
            c.advert.peer_id = PeerId::from_pubkey(&mallory.verifying).to_string();
        });
        assert!(matches!(
            other_line.verify(NOW),
            Err(AdvertRejection::WrongIdentity { .. })
        ));
        // No signature, garbage key, garbage body.
        let mut unsigned = s.clone();
        unsigned.signature = "00".repeat(64);
        assert_eq!(unsigned.verify(NOW), Err(AdvertRejection::BadSignature));
        let mut bad_key = s.clone();
        bad_key.key = "zz".into();
        assert!(matches!(
            bad_key.verify(NOW),
            Err(AdvertRejection::BadKey(_))
        ));
        let junk = SignedAdvert::sign_body(&kp, "not json".into());
        assert!(matches!(
            junk.verify(NOW),
            Err(AdvertRejection::Malformed(_))
        ));
        let big = SignedAdvert::sign_body(&kp, "x".repeat(MAX_ADVERT_BODY + 1));
        assert!(matches!(big.verify(NOW), Err(AdvertRejection::TooLarge(_))));
    }

    /// A `pubkey` line of 128 bytes with a character across byte 64 is
    /// refused, not cut inside the character (which panicked).
    #[test]
    fn a_pubkey_line_that_is_not_hex_is_refused_without_a_panic() {
        let kp = KeyPair::generate();
        let base = signed(&kp, 1, NOW, 60);
        let mut line = "a".repeat(63);
        line.push('é');
        line.push_str(&"a".repeat(128 - line.len()));
        assert_eq!(line.len(), 128);
        assert!(!line.is_char_boundary(64));
        let split = resigned(&kp, &base, |c| c.advert.pubkey = line);
        assert!(matches!(
            split.verify(NOW),
            Err(AdvertRejection::WrongIdentity { .. })
        ));
        // The right key half, then 64 characters that are not hex.
        let half = resigned(&kp, &base, |c| {
            c.advert.pubkey = format!("{}{}", &c.advert.pubkey[..64], "zz".repeat(32));
        });
        assert!(matches!(
            half.verify(NOW),
            Err(AdvertRejection::WrongIdentity { .. })
        ));
    }

    /// Every string an advert carries is peer text: an ANSI escape, a
    /// newline, a carriage return, a C1 control or a text-direction mark in
    /// any field, an over-long value, a node identity that is not a node
    /// name, or too many profiles is refused, naming the field.
    #[test]
    fn an_advert_carrying_a_terminal_escape_in_any_field_is_refused() {
        type Edit = fn(&mut NodeAdvert, String);
        let kp = KeyPair::generate();
        let base = signed(&kp, 1, NOW, 60);
        let fields: [(&str, Edit); 5] = [
            ("node", |a, v| a.node = v),
            ("host", |a, v| a.host = v),
            ("code", |a, v| a.code = v),
            ("profile", |a, v| a.profile = Some(v)),
            ("profiles", |a, v| a.profiles = vec!["away".into(), v]),
        ];
        let long = "x".repeat(peer_text::MAX_FREE_TEXT + 1);
        let hostile = [
            "x\u{1b}[2J",
            "x\nfedcba98 forged row",
            "x\r",
            "x\u{9b}31m",
            "x\u{202e}",
            long.as_str(),
        ];
        for (field, edit) in fields {
            for bad in hostile {
                let s = resigned(&kp, &base, |c| edit(&mut c.advert, bad.to_string()));
                match s.verify(NOW) {
                    Err(AdvertRejection::BadText { field: f, .. }) => {
                        assert_eq!(f, field, "{bad:?}")
                    }
                    other => panic!("{field} = {bad:?}: {other:?}"),
                }
            }
        }
        let spaced = resigned(&kp, &base, |c| c.advert.node = "node desk".into());
        assert!(matches!(
            spaced.verify(NOW),
            Err(AdvertRejection::BadText { field: "node", .. })
        ));
        let many = resigned(&kp, &base, |c| {
            c.advert.profiles = (0..=MAX_ADVERT_PROFILES).map(|i| format!("p{i}")).collect();
        });
        assert!(matches!(
            many.verify(NOW),
            Err(AdvertRejection::BadText {
                field: "profiles",
                ..
            })
        ));
        // Text that is not ASCII, and no node identity, is fine.
        let fine = resigned(&kp, &base, |c| {
            c.advert.host = "büro — desk 2".into();
            c.advert.node = String::new();
        });
        assert!(fine.verify(NOW).is_ok());
    }

    /// A refusal quotes what the advert said only escaped and cut short, so
    /// it can be logged and sent back.
    #[test]
    fn a_refusal_never_carries_a_raw_control_character() {
        let kp = KeyPair::generate();
        let base = signed(&kp, 1, NOW, 60);
        let squatter = resigned(&kp, &base, |c| {
            c.advert.peer_id = "peer\u{1b}]0;title\u{7}\nINFO forged".repeat(20);
        });
        let unparsed = SignedAdvert::sign_body(
            &kp,
            "{\"advert\":{\"host\":7},\"generation\":\"\u{1b}[2J\n\"}".into(),
        );
        for s in [squatter, unparsed] {
            let e = s.verify(NOW).unwrap_err().to_string();
            assert!(!e.chars().any(peer_text::is_unsafe), "{e:?}");
            assert!(e.chars().count() < 300, "{e:?}");
        }
    }

    #[test]
    fn an_advert_counts_only_within_its_lifetime() {
        let kp = KeyPair::generate();
        let s = signed(&kp, 1, NOW, 60);
        assert!(s.verify(NOW + 59).is_ok());
        assert!(matches!(
            s.verify(NOW + 60),
            Err(AdvertRejection::Expired { ago: 0, .. })
        ));
        let future = signed(&kp, 1, NOW + ADVERT_FUTURE_SKEW_SECS + 1, 60);
        assert!(matches!(
            future.verify(NOW),
            Err(AdvertRejection::FutureDated { .. })
        ));
        assert!(
            signed(&kp, 1, NOW + 10, 60).verify(NOW).is_ok(),
            "small skew"
        );
        let forever = resigned(&kp, &s, |c| {
            c.expires_at = c.issued_at + MAX_ADVERT_TTL_SECS + 1
        });
        assert!(matches!(
            forever.verify(NOW),
            Err(AdvertRejection::BadLifetime { .. })
        ));
        let backwards = resigned(&kp, &s, |c| c.expires_at = c.issued_at - 1);
        assert!(matches!(
            backwards.verify(NOW),
            Err(AdvertRejection::BadLifetime { .. })
        ));
    }

    #[test]
    fn a_withheld_advert_is_never_relayed() {
        let kp = KeyPair::generate();
        let s = resigned(&kp, &signed(&kp, 1, NOW, 60), |c| c.advert.withheld = true);
        assert!(matches!(s.verify(NOW), Err(AdvertRejection::Withheld(_))));
    }

    #[test]
    fn the_cache_takes_newer_generations_and_refuses_replays() {
        let kp = KeyPair::generate();
        let via = member();
        let mut cache = AdvertCache::new(4);
        let g2 = signed(&kp, 2, NOW, 300).verify(NOW).unwrap();
        let g1 = signed(&kp, 1, NOW - 30, 300).verify(NOW).unwrap();
        let g3 = signed(&kp, 3, NOW + 1, 300).verify(NOW).unwrap();
        let unknown = Standing::Unknown;
        assert_eq!(
            cache.offer(g2.clone(), via.clone(), unknown, NOW),
            Ok(Offered::New)
        );
        assert_eq!(
            cache.offer(g2.clone(), via.clone(), unknown, NOW),
            Ok(Offered::Same)
        );
        assert!(cache.holds(&g2.signed, NOW));
        assert!(!cache.holds(&g2.signed, NOW + 300), "not once expired");
        assert_eq!(
            cache.offer(g1.clone(), via.clone(), unknown, NOW),
            Err(AdvertRejection::Replayed {
                peer: g1.peer.to_string(),
                have: 2,
                got: 1
            })
        );
        // Another advert under generation 2.
        let mut other = advert("n");
        other.speed = Some(9.0);
        let twin = SignedAdvert::sign(&kp, other, 2, NOW, 300)
            .unwrap()
            .verify(NOW)
            .unwrap();
        assert!(matches!(
            cache.offer(twin, via.clone(), unknown, NOW),
            Err(AdvertRejection::Conflict { generation: 2, .. })
        ));
        assert_eq!(
            cache.offer(g3.clone(), via.clone(), unknown, NOW),
            Ok(Offered::Newer)
        );
        assert_eq!(cache.get(&g3.peer).unwrap().advert.generation, 3);
        assert!(!cache.holds(&g2.signed, NOW));
        assert_eq!(cache.len(), 1, "one entry a signer");
        cache.forget(std::slice::from_ref(&g3.peer));
        assert!(cache.is_empty());
    }

    #[test]
    fn the_cache_is_bounded_and_stale_entries_age_out() {
        let via = member();
        let unknown = Standing::Unknown;
        let mut cache = AdvertCache::new(2);
        let (old, mid, new) = (fresh(NOW - 50, 100), fresh(NOW - 20, 100), fresh(NOW, 100));
        assert_eq!(
            cache.offer(old.clone(), via.clone(), unknown, NOW),
            Ok(Offered::New)
        );
        assert_eq!(
            cache.offer(mid.clone(), via.clone(), unknown, NOW),
            Ok(Offered::New)
        );
        // Full: the newcomer takes the place of the entry held the shortest.
        assert_eq!(
            cache.offer(new.clone(), via.clone(), unknown, NOW),
            Ok(Offered::New)
        );
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&old.peer).is_none(), "the stalest left");
        // One that would be held for less than every cached one is refused.
        let older = fresh(NOW - 90, 100);
        assert!(matches!(
            cache.offer(older, via.clone(), unknown, NOW),
            Err(AdvertRejection::CacheFull(_))
        ));
        // Held longest first.
        let ids: Vec<PeerId> = cache
            .current(NOW)
            .into_iter()
            .map(|c| c.advert.peer)
            .collect();
        assert_eq!(ids, [new.peer.clone(), mid.peer.clone()]);
        // `mid` expires at NOW + 80, `new` at NOW + 100.
        assert_eq!(cache.current(NOW + 80).len(), 1);
        assert!(cache.get(&mid.peer).is_none(), "aged out");
        assert!(cache.current(NOW + 100).is_empty());
        assert!(cache.is_empty());
        // An expired advert is not taken, and a capacity of zero holds nothing.
        assert!(matches!(
            cache.offer(new.clone(), via.clone(), unknown, NOW + 100),
            Err(AdvertRejection::Expired { .. })
        ));
        let mut none = AdvertCache::new(0);
        assert!(matches!(
            none.offer(new, via, unknown, NOW),
            Err(AdvertRejection::CacheFull(_))
        ));
    }

    /// The Sybil flood: one member pushes the adverts of a thousand throwaway
    /// keys, each with the longest lifetime, the newest generation and an
    /// issue time as far ahead as the skew allows. The nodes this node
    /// vouches for stay, however soon they expire, and the flood holds no
    /// more than the member's share. Many members flooding at once take no
    /// vouched node's place either; a vouched newcomer takes an unknown's.
    #[test]
    fn a_sybil_flood_cannot_evict_vouched_nodes() {
        let (honest, sybil) = (member(), member());
        let vouched = Standing::Vouched;
        let (soon, later) = (fresh(NOW - 290, 300), fresh(NOW, 300));
        let flood = || {
            signed(
                &KeyPair::generate(),
                u64::MAX,
                NOW + ADVERT_FUTURE_SKEW_SECS,
                MAX_ADVERT_TTL_SECS,
            )
            .verify(NOW)
            .unwrap()
        };

        let mut cache = AdvertCache::new(8);
        cache.set_limits(8, 4, 300, NOW);
        for v in [&soon, &later] {
            cache
                .offer(v.clone(), honest.clone(), vouched, NOW)
                .unwrap();
        }
        let refused = (0..1000)
            .filter(|_| {
                cache
                    .offer(flood(), sybil.clone(), Standing::Unknown, NOW)
                    .is_err()
            })
            .count();
        assert!(cache.get(&soon.peer).is_some() && cache.get(&later.peer).is_some());
        assert_eq!(cache.held_from(&sybil), 4, "the member's share");
        assert_eq!(refused, 996);

        let mut full = AdvertCache::new(4);
        for v in [&soon, &later] {
            full.offer(v.clone(), honest.clone(), vouched, NOW).unwrap();
        }
        for _ in 0..200 {
            let _ = full.offer(flood(), member(), Standing::Unknown, NOW + 5);
        }
        assert_eq!(full.len(), 4);
        assert!(full.get(&soon.peer).is_some() && full.get(&later.peer).is_some());
        let newcomer = fresh(NOW, 300);
        assert_eq!(
            full.offer(newcomer.clone(), member(), vouched, NOW + 5),
            Ok(Offered::New)
        );
        assert!(full.get(&newcomer.peer).is_some());
        let unknowns = full
            .current(NOW + 5)
            .iter()
            .filter(|c| c.standing == Standing::Unknown)
            .count();
        assert_eq!(unknowns, 1, "the vouched newcomer took an unknown's place");
    }

    /// A far-future expiry or issue time buys nothing: the advert is held
    /// at most the cache's hold time, so it ranks no higher than a fresh
    /// advert with the default lifetime, and ages out as soon as one would.
    #[test]
    fn a_far_future_advert_gains_nothing() {
        let unknown = Standing::Unknown;
        let honest = fresh(NOW, DEFAULT_ADVERT_TTL_SECS);
        let far = signed(
            &KeyPair::generate(),
            u64::MAX,
            NOW + ADVERT_FUTURE_SKEW_SECS,
            MAX_ADVERT_TTL_SECS,
        )
        .verify(NOW)
        .unwrap();
        assert_eq!(
            far.expires_at,
            NOW + ADVERT_FUTURE_SKEW_SECS + MAX_ADVERT_TTL_SECS
        );

        let mut cache = AdvertCache::new(1);
        cache.offer(honest.clone(), member(), unknown, NOW).unwrap();
        assert_eq!(cache.get(&honest.peer).unwrap().held_until, NOW + 300);
        assert!(matches!(
            cache.offer(far.clone(), member(), unknown, NOW),
            Err(AdvertRejection::CacheFull(_))
        ));
        assert!(cache.get(&honest.peer).is_some());

        let mut alone = AdvertCache::new(4);
        alone.offer(far.clone(), member(), unknown, NOW).unwrap();
        assert_eq!(alone.get(&far.peer).unwrap().held_until, NOW + 300);
        assert!(
            alone.current(NOW + 300).is_empty(),
            "aged out once no one relays it"
        );
    }

    /// One member holds at most its share: past it, its new adverts can only
    /// take the place of ones it relayed itself, never another member's, and
    /// a newer generation it pushes of another member's node stays counted
    /// under that member.
    #[test]
    fn one_member_holds_at_most_its_share() {
        let (honest, greedy) = (member(), member());
        let unknown = Standing::Unknown;
        let mut cache = AdvertCache::new(16);
        cache.set_limits(16, 3, 300, NOW);
        let theirs_kp = KeyPair::generate();
        let theirs = signed(&theirs_kp, 1, NOW, 300).verify(NOW).unwrap();
        cache
            .offer(theirs.clone(), honest.clone(), unknown, NOW)
            .unwrap();
        for _ in 0..3 {
            assert_eq!(
                cache.offer(fresh(NOW, 300), greedy.clone(), unknown, NOW),
                Ok(Offered::New)
            );
        }
        // A fourth, held no longer: refused, though the cache has room.
        assert!(matches!(
            cache.offer(fresh(NOW, 300), greedy.clone(), unknown, NOW),
            Err(AdvertRejection::MemberFull { held: 3, .. })
        ));
        assert_eq!(cache.len(), 4);
        // Ten seconds on, a fresher one takes the place of the member's own,
        // not of `theirs`, which is held for less.
        let later = fresh(NOW + 10, 300);
        assert_eq!(
            cache.offer(later.clone(), greedy.clone(), unknown, NOW + 10),
            Ok(Offered::New)
        );
        assert_eq!(cache.held_from(&greedy), 3);
        assert!(cache.get(&later.peer).is_some());
        assert_eq!(cache.get(&theirs.peer).unwrap().via, honest);
        // The member pushes a newer generation of `theirs`: it is taken, and
        // stays under the member that holds room for it.
        let newer = signed(&theirs_kp, 2, NOW + 10, 300)
            .verify(NOW + 10)
            .unwrap();
        assert_eq!(
            cache.offer(newer, greedy.clone(), unknown, NOW + 10),
            Ok(Offered::Newer)
        );
        let held = cache.get(&theirs.peer).unwrap();
        assert_eq!((held.advert.generation, &held.via), (2, &honest));
        assert_eq!(cache.held_from(&greedy), 3);
        assert_eq!(cache.len(), 4);
    }

    /// A member relaying an advert again keeps it held, never past its own
    /// expiry; one no member relays any more ages out after the hold time,
    /// though it expires later.
    #[test]
    fn a_relayed_again_advert_stays_and_an_unrelayed_one_ages_out() {
        let mut cache = AdvertCache::new(4);
        cache.set_limits(4, 4, 60, NOW);
        let (kept, dropped) = (fresh(NOW, 600), fresh(NOW, 600));
        for v in [&kept, &dropped] {
            cache
                .offer(v.clone(), member(), Standing::Unknown, NOW)
                .unwrap();
        }
        assert!(cache.refresh(&kept.signed, NOW + 50));
        assert_eq!(cache.get(&kept.peer).unwrap().held_until, NOW + 110);
        let ids: Vec<PeerId> = cache
            .current(NOW + 60)
            .into_iter()
            .map(|c| c.advert.peer)
            .collect();
        assert_eq!(ids, std::slice::from_ref(&kept.peer));
        assert!(!cache.refresh(&dropped.signed, NOW + 60), "gone");
        let mut t = NOW + 100;
        while cache.refresh(&kept.signed, t) {
            assert!(cache.get(&kept.peer).unwrap().held_until <= kept.expires_at);
            t += 50;
        }
        assert_eq!(t, NOW + 600, "held until its expiry, no longer");
    }

    #[test]
    fn lowering_the_limits_drops_the_lowest_ranked() {
        let (a, b) = (member(), member());
        let mut cache = AdvertCache::new(8);
        let mut ids = Vec::new();
        for issued in [NOW - 30, NOW - 20, NOW - 10] {
            let v = fresh(issued, 100);
            ids.push(v.peer.clone());
            cache.offer(v, a.clone(), Standing::Unknown, NOW).unwrap();
        }
        let vouched = fresh(NOW - 40, 100);
        cache
            .offer(vouched.clone(), b.clone(), Standing::Vouched, NOW)
            .unwrap();
        // A member's share of one keeps its freshest.
        cache.set_limits(8, 1, 300, NOW);
        assert_eq!(cache.per_member(), 1);
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&ids[2]).is_some(), "the freshest stays");
        // A capacity of one keeps the vouched one, though it expires first.
        cache.set_limits(1, 1, 300, NOW);
        assert_eq!(cache.capacity(), 1);
        assert!(cache.get(&vouched.peer).is_some());
        // A shorter hold time applies to what is held.
        cache.set_limits(1, 1, 5, NOW);
        assert_eq!(cache.hold_secs(), 5);
        assert_eq!(cache.get(&vouched.peer).unwrap().held_until, NOW + 5);
    }
}
