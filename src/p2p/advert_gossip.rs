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
//! - an advert past its expiry, one issued implausibly far in the future,
//!   or one whose lifetime exceeds [`MAX_ADVERT_TTL_SECS`] is refused;
//! - an advert with an older generation than the one cached for that node
//!   is a replay and is refused, and a different advert under the same
//!   generation is refused as a conflict.
//!
//! An advert that withholds its details ([`NodeAdvert::withheld`]) is never
//! relayed. A relayed advert says nothing about where the node is: its
//! `peers` list is emptied before signing, and gossip never dials, trusts or
//! binds a node identity on the strength of an advert ([`crate::broker::history`]
//! binds only an authenticated peer's own direct advert).
//!
//! **The cache** ([`AdvertCache`]) holds at most a fixed number of nodes. An
//! entry leaves it when its advert expires; when the cache is full, a new node
//! takes the place of the entry that expires soonest, and an advert that would
//! expire before every cached one is refused.

use std::collections::HashMap;

use ed25519_dalek::{Signature, VerifyingKey};
use serde::{Deserialize, Serialize};

use crate::error::TrainError;
use crate::p2p::cluster::{NodeAdvert, pubkey_line};
use crate::p2p::crypto::KeyPair;
use crate::p2p::peer::PeerId;

/// Domain-separation tag for an advert signature.
const ADVERT_SIG_DOMAIN: &[u8] = b"blut-node-advert-v1\0";

/// The largest signed advert body accepted, in bytes.
pub const MAX_ADVERT_BODY: usize = 32 * 1024;

/// The most adverts one gossip message (or one advert's relayed list) may
/// carry.
pub const MAX_ADVERTS_PER_MESSAGE: usize = 256;

/// The longest lifetime (expiry minus issue time) an advert may claim.
pub const MAX_ADVERT_TTL_SECS: i64 = 3600;

/// How far into the future an advert's issue time may be (clock skew).
pub const ADVERT_FUTURE_SKEW_SECS: i64 = 300;

/// Nodes a cache holds by default.
pub const DEFAULT_ADVERT_CACHE: usize = 256;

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

/// Why a gossiped advert was refused.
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
    #[error("advert cache is full and the advert of {0} expires before every cached one")]
    CacheFull(String),
}

/// A gossiped advert whose signature, identity and lifetime checked out.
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
    /// that it names the key that signed it, that it does not withhold, and
    /// that it is within its lifetime.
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
            .map_err(|e| AdvertRejection::Malformed(e.to_string()))?;
        let peer = PeerId::from_pubkey(&key);
        let signer = peer.to_string();
        let key_hex = faster_hex::hex_string(key.as_bytes());
        let names_signer = claim.advert.peer_id == signer
            && claim.advert.pubkey.len() == 128
            && claim.advert.pubkey[..64].eq_ignore_ascii_case(&key_hex);
        if !names_signer {
            return Err(AdvertRejection::WrongIdentity {
                claimed: claim.advert.peer_id.clone(),
                signer,
            });
        }
        if claim.advert.withheld {
            return Err(AdvertRejection::Withheld(signer));
        }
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

/// One cached advert and the member that relayed it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CachedAdvert {
    pub advert: VerifiedAdvert,
    /// The member that pushed it here.
    pub via: PeerId,
}

/// What [`AdvertCache::offer`] did with an advert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Offered {
    /// A node the cache did not hold.
    New,
    /// A newer generation of a node it held.
    Newer,
    /// The advert it already held.
    Same,
}

/// The verified adverts of other nodes, at most `capacity` of them, each
/// until it expires.
#[derive(Debug)]
pub struct AdvertCache {
    capacity: usize,
    entries: HashMap<PeerId, CachedAdvert>,
}

impl Default for AdvertCache {
    fn default() -> Self {
        Self::new(DEFAULT_ADVERT_CACHE)
    }
}

impl AdvertCache {
    /// An empty cache that holds at most `capacity` nodes.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Nodes held, expired ones included until the next prune.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Hold at most `capacity` nodes from now on, dropping expired entries
    /// at `now`, then the soonest to expire.
    pub fn set_capacity(&mut self, capacity: usize, now: i64) {
        self.capacity = capacity;
        self.prune(now);
        while self.entries.len() > self.capacity {
            self.evict_soonest();
        }
    }

    /// The cached advert of `peer`, expired or not.
    pub fn get(&self, peer: &PeerId) -> Option<&CachedAdvert> {
        self.entries.get(peer)
    }

    /// Whether `signed` is byte for byte the advert cached for its signer
    /// and has not expired at `now`, so it need not be verified again.
    pub fn holds(&self, signed: &SignedAdvert, now: i64) -> bool {
        signed
            .signer()
            .and_then(|peer| self.entries.get(&peer))
            .is_some_and(|c| c.advert.signed == *signed && c.advert.expires_at > now)
    }

    /// Take `advert`, relayed by `via`, at `now`: a node not held, or a
    /// newer generation of one that is. An older generation is a replay, a
    /// different advert under the same generation a conflict. When the
    /// cache is full, a new node replaces the entry that expires soonest,
    /// unless it would expire sooner still.
    pub fn offer(
        &mut self,
        advert: VerifiedAdvert,
        via: PeerId,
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
        let offered = match self.entries.get(&peer) {
            Some(held) if advert.generation < held.advert.generation => {
                return Err(AdvertRejection::Replayed {
                    peer: peer.to_string(),
                    have: held.advert.generation,
                    got: advert.generation,
                });
            }
            Some(held) if advert.generation == held.advert.generation => {
                if held.advert.signed.body == advert.signed.body {
                    return Ok(Offered::Same);
                }
                return Err(AdvertRejection::Conflict {
                    peer: peer.to_string(),
                    generation: advert.generation,
                });
            }
            Some(_) => Offered::Newer,
            None => {
                if self.entries.len() >= self.capacity {
                    let soonest = self
                        .entries
                        .values()
                        .map(|c| (c.advert.expires_at, c.advert.issued_at))
                        .min();
                    match soonest {
                        Some(soonest) if soonest < (advert.expires_at, advert.issued_at) => {
                            self.evict_soonest();
                        }
                        _ => return Err(AdvertRejection::CacheFull(peer.to_string())),
                    }
                }
                Offered::New
            }
        };
        self.entries.insert(peer, CachedAdvert { advert, via });
        Ok(offered)
    }

    /// The adverts that have not expired at `now`, the most recently signed
    /// first; expired ones are dropped.
    pub fn current(&mut self, now: i64) -> Vec<CachedAdvert> {
        self.prune(now);
        let mut out: Vec<CachedAdvert> = self.entries.values().cloned().collect();
        out.sort_by(|a, b| {
            b.advert
                .issued_at
                .cmp(&a.advert.issued_at)
                .then_with(|| a.advert.peer.0.cmp(&b.advert.peer.0))
        });
        out
    }

    /// Drop every entry expired at `now`.
    pub fn prune(&mut self, now: i64) {
        self.entries.retain(|_, c| c.advert.expires_at > now);
    }

    fn evict_soonest(&mut self) {
        let soonest = self
            .entries
            .iter()
            .min_by_key(|(id, c)| (c.advert.expires_at, c.advert.issued_at, id.0))
            .map(|(id, _)| id.clone());
        if let Some(id) = soonest {
            self.entries.remove(&id);
        }
    }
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
        let via = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let mut cache = AdvertCache::new(4);
        let g2 = signed(&kp, 2, NOW, 300).verify(NOW).unwrap();
        let g1 = signed(&kp, 1, NOW - 30, 300).verify(NOW).unwrap();
        let g3 = signed(&kp, 3, NOW + 1, 300).verify(NOW).unwrap();
        assert_eq!(cache.offer(g2.clone(), via.clone(), NOW), Ok(Offered::New));
        assert_eq!(cache.offer(g2.clone(), via.clone(), NOW), Ok(Offered::Same));
        assert!(cache.holds(&g2.signed, NOW));
        assert!(!cache.holds(&g2.signed, NOW + 300), "not once expired");
        assert_eq!(
            cache.offer(g1.clone(), via.clone(), NOW),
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
            cache.offer(twin, via.clone(), NOW),
            Err(AdvertRejection::Conflict { generation: 2, .. })
        ));
        assert_eq!(
            cache.offer(g3.clone(), via.clone(), NOW),
            Ok(Offered::Newer)
        );
        assert_eq!(cache.get(&g3.peer).unwrap().advert.generation, 3);
        assert!(!cache.holds(&g2.signed, NOW));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn the_cache_is_bounded_and_stale_entries_age_out() {
        let via = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let mut cache = AdvertCache::new(2);
        let at = |issued: i64| {
            let kp = KeyPair::generate();
            signed(&kp, 1, issued, 100).verify(NOW).unwrap()
        };
        let (old, mid, new) = (at(NOW - 50), at(NOW - 20), at(NOW));
        assert_eq!(cache.offer(old.clone(), via.clone(), NOW), Ok(Offered::New));
        assert_eq!(cache.offer(mid.clone(), via.clone(), NOW), Ok(Offered::New));
        // Full: the newcomer takes the place of the entry that expires first.
        assert_eq!(cache.offer(new.clone(), via.clone(), NOW), Ok(Offered::New));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(&old.peer).is_none(), "the stalest left");
        // One that would expire before every cached one is refused.
        let older = at(NOW - 90);
        assert!(matches!(
            cache.offer(older, via.clone(), NOW),
            Err(AdvertRejection::CacheFull(_))
        ));
        // Freshest first.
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
            cache.offer(new.clone(), via.clone(), NOW + 100),
            Err(AdvertRejection::Expired { .. })
        ));
        let mut none = AdvertCache::new(0);
        assert!(matches!(
            none.offer(new, via, NOW),
            Err(AdvertRejection::CacheFull(_))
        ));
    }

    #[test]
    fn lowering_the_capacity_drops_the_soonest_to_expire() {
        let via = PeerId::from_pubkey(&KeyPair::generate().verifying);
        let mut cache = AdvertCache::new(3);
        let mut ids = Vec::new();
        for issued in [NOW - 30, NOW - 20, NOW - 10] {
            let v = signed(&KeyPair::generate(), 1, issued, 100)
                .verify(NOW)
                .unwrap();
            ids.push(v.peer.clone());
            cache.offer(v, via.clone(), NOW).unwrap();
        }
        cache.set_capacity(1, NOW);
        assert_eq!(cache.capacity(), 1);
        assert_eq!(cache.len(), 1);
        assert!(cache.get(&ids[2]).is_some(), "the freshest stays");
    }
}
