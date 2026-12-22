// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Peer registry — persistent store of known peers.
//!
//! The coordinator maintains a registry of peers that have connected.
//! Each peer's trust level, capabilities, and reputation are tracked.
//! The registry persists to JSON so it survives coordinator restarts.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::TrainError;
use crate::p2p::peer::{PeerId, PeerInfo};
use crate::p2p::trust::TrustLevel;

/// Persistent peer registry. Maps PeerId → PeerInfo.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeerRegistry {
    peers: HashMap<PeerId, PeerInfo>,
    #[serde(skip)]
    path: PathBuf,
    /// Keys retired by an accepted key rotation ([`crate::p2p::rotation`]):
    /// never registered again, and never the old key of another rotation.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    retired: HashMap<PeerId, RetiredKey>,
}

/// A key an accepted rotation retired (PARTICIPATION.md P11): which node it
/// spoke for, the key that replaced it and the rotation's generation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetiredKey {
    /// The node identity the key spoke for, when known.
    #[serde(default)]
    pub node: String,
    /// The key that replaced it.
    pub successor: PeerId,
    /// The rotation's generation ([`KeyRotation::seq`]); 0 for a rotation
    /// accepted by hand (`blut p2p peers rotate`).
    ///
    /// [`KeyRotation::seq`]: crate::p2p::rotation::KeyRotation::seq
    pub seq: u64,
    /// When this registry retired it.
    pub retired_at: jiff::Timestamp,
}

impl RetiredKey {
    /// Whether this record is the one a rotation to `successor` at
    /// generation `seq` leaves: the same successor and generation. A key
    /// retired by hand (generation 0) matches any generation.
    pub fn retired_by(&self, successor: &PeerId, seq: u64) -> bool {
        self.successor == *successor && (self.seq == 0 || self.seq == seq)
    }
}

impl PeerRegistry {
    /// Load the registry from a JSON file, or create an empty one if the
    /// file doesn't exist.
    pub fn load(path: &Path) -> Result<Self, TrainError> {
        if path.exists() {
            let data = std::fs::read_to_string(path).map_err(|e| TrainError::Io {
                path: path.to_path_buf(),
                source: e,
            })?;
            let mut reg: Self = serde_json::from_str(&data).map_err(|e| {
                TrainError::other(format!("corrupt peer registry {}: {e}", path.display()))
            })?;
            reg.path = path.to_path_buf();
            Ok(reg)
        } else {
            Ok(Self {
                peers: HashMap::new(),
                path: path.to_path_buf(),
                retired: HashMap::new(),
            })
        }
    }

    /// Save the registry to disk (atomic write via fsync + rename).
    pub fn save(&self) -> Result<(), TrainError> {
        self.ensure_dir()?;
        self.write_atomic()
    }

    /// Create the directory the registry file lives in.
    pub(crate) fn ensure_dir(&self) -> Result<(), TrainError> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| TrainError::Io {
                path: parent.to_path_buf(),
                source: e,
            })?;
        }
        Ok(())
    }

    /// [`save`](Self::save) into a directory that must already exist. A
    /// background save uses this: running after its directory was removed, it
    /// fails rather than bringing the directory back.
    pub(crate) fn write_atomic(&self) -> Result<(), TrainError> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| TrainError::other(format!("serialize registry: {e}")))?;
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, &json).map_err(|e| TrainError::Io {
            path: tmp.clone(),
            source: e,
        })?;
        // fsync before rename to prevent data loss on crash (ext4 data=writeback,
        // XFS can reorder writes vs rename without fsync).
        let f = std::fs::File::open(&tmp).map_err(|e| TrainError::Io {
            path: tmp.clone(),
            source: e,
        })?;
        f.sync_all().map_err(|e| TrainError::Io {
            path: tmp.clone(),
            source: e,
        })?;
        std::fs::rename(&tmp, &self.path).map_err(|e| TrainError::Io {
            path: self.path.clone(),
            source: e,
        })
    }

    /// Add or update a peer. If the peer already exists, updates its
    /// capabilities and last_seen but preserves trust and reputation. A key
    /// retired by a rotation is not registered again (a handshake or a task
    /// outcome from it changes nothing); only accepting it by hand
    /// (`blut p2p peers rotate`) brings it back.
    pub fn upsert(&mut self, info: PeerInfo) {
        if self.retired.contains_key(&info.id) {
            return;
        }
        if let Some(existing) = self.peers.get_mut(&info.id) {
            existing.capabilities = info.capabilities;
            existing.last_seen = jiff::Timestamp::now();
        } else {
            self.peers.insert(info.id.clone(), info);
        }
    }

    /// Add a new peer. Fails if the peer already exists (use `upsert` to
    /// update), or if a key rotation retired it.
    pub fn add(&mut self, info: PeerInfo) -> Result<(), TrainError> {
        if let Some(r) = self.retired.get(&info.id) {
            return Err(TrainError::other(format!(
                "peer {} was retired by a key rotation to {}",
                info.id, r.successor
            )));
        }
        if self.peers.contains_key(&info.id) {
            return Err(TrainError::other(format!(
                "peer {} already registered",
                info.id
            )));
        }
        self.peers.insert(info.id.clone(), info);
        Ok(())
    }

    /// Remove a peer by ID.
    pub fn remove(&mut self, id: &PeerId) -> bool {
        self.peers.remove(id).is_some()
    }

    /// Get a peer by ID.
    pub fn get(&self, id: &PeerId) -> Option<&PeerInfo> {
        self.peers.get(id)
    }

    /// Get a mutable reference to a peer by ID.
    pub fn get_mut(&mut self, id: &PeerId) -> Option<&mut PeerInfo> {
        self.peers.get_mut(id)
    }

    /// List all peers.
    pub fn list(&self) -> Vec<&PeerInfo> {
        self.peers.values().collect()
    }

    /// List peers with at least the given trust level.
    pub fn by_trust(&self, min_trust: TrustLevel) -> Vec<&PeerInfo> {
        self.peers
            .values()
            .filter(|p| p.trust.level() >= min_trust.level())
            .collect()
    }

    /// List peers that can handle the given resource requirements.
    pub fn by_capability(
        &self,
        cpu_cores: u32,
        memory_gib: u32,
        gpu: bool,
        gpu_vram_gib: Option<u32>,
    ) -> Vec<&PeerInfo> {
        self.peers
            .values()
            .filter(|p| {
                p.capabilities.cpu_cores >= cpu_cores
                    && p.capabilities.memory_gib >= memory_gib
                    && (!gpu || p.capabilities.gpu_model.is_some())
                    && gpu_vram_gib
                        .map(|v| p.capabilities.gpu_vram_gib.unwrap_or(0) >= v)
                        .unwrap_or(true)
            })
            .collect()
    }

    /// Update a peer's reputation after a task outcome.
    pub fn update_reputation(&mut self, id: &PeerId, success: bool) {
        if let Some(peer) = self.peers.get_mut(id) {
            peer.record_outcome(success);
        }
    }

    /// Set a peer's trust level.
    pub fn set_trust(&mut self, id: &PeerId, trust: TrustLevel) -> bool {
        if let Some(peer) = self.peers.get_mut(id) {
            peer.trust = trust;
            true
        } else {
            false
        }
    }

    /// Apply a signed introduction (A4): promote the subject to the trust it
    /// grants, but NEVER demote (an introduction can't lower an operator-set
    /// `Trusted` peer). Both the introducer AND the subject must already be
    /// known — identities are established by mutual TLS on connect (the
    /// gossip→dial→register→promote flow), so an introduction elevates a peer
    /// you've met, it doesn't conjure one from keys alone. Returns the subject's
    /// resulting trust, or an error explaining why nothing changed.
    pub fn apply_introduction(
        &mut self,
        intro: &crate::p2p::introduction::Introduction,
        now: jiff::Timestamp,
    ) -> Result<TrustLevel, TrainError> {
        let introducer = self
            .get(&intro.introducer)
            .ok_or_else(|| TrainError::other("introduction: unknown introducer"))?
            .clone();
        let granted = intro
            .evaluate(&introducer, now)
            .map_err(|e| TrainError::other(format!("introduction rejected: {e}")))?;
        let subject = self.get_mut(&intro.subject).ok_or_else(|| {
            TrainError::other("introduction: subject not yet known (connect first)")
        })?;
        // Promote only — never demote.
        if granted.level() > subject.trust.level() {
            subject.trust = granted;
        }
        Ok(subject.trust)
    }

    /// The file this registry loads from and saves to.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Why `id` is retired, if an accepted rotation retired it.
    pub fn retired(&self, id: &PeerId) -> Option<&RetiredKey> {
        self.retired.get(id)
    }

    /// The retired key whose display id (as adverts and node bindings name a
    /// peer, [`PeerId`]'s `Display`) is `shown`.
    pub fn retired_shown(&self, shown: &str) -> Option<(&PeerId, &RetiredKey)> {
        self.retired.iter().find(|(id, _)| id.to_string() == shown)
    }

    /// Every retired key.
    pub fn retired_keys(&self) -> impl Iterator<Item = (&PeerId, &RetiredKey)> {
        self.retired.iter()
    }

    /// The peer whose display id ([`PeerId`]'s `Display`, as adverts and
    /// node bindings name a peer) is `shown`.
    pub fn get_shown(&self, shown: &str) -> Option<&PeerInfo> {
        self.peers.values().find(|p| p.id.to_string() == shown)
    }

    /// Retire `id`: drop it from the peers and record why. A key already
    /// retired keeps its record when `why` names the same successor, and is
    /// refused, changing nothing, when it names another: an accepted
    /// rotation never rewrites another rotation's record. The refusal gives
    /// back the record kept. Only the owner replaces a record
    /// ([`retire_by_hand`](Self::retire_by_hand)).
    pub(crate) fn retire(&mut self, id: &PeerId, why: RetiredKey) -> Result<(), RetiredKey> {
        match self.retired.get(id) {
            Some(kept) if kept.successor != why.successor => Err(kept.clone()),
            Some(_) => {
                self.peers.remove(id);
                Ok(())
            }
            None => {
                self.peers.remove(id);
                self.retired.insert(id.clone(), why);
                Ok(())
            }
        }
    }

    /// Retire `id` by the owner's hand (`blut p2p peers rotate`): drop it
    /// from the peers and record why, replacing any record it had.
    pub(crate) fn retire_by_hand(&mut self, id: &PeerId, why: RetiredKey) {
        self.peers.remove(id);
        self.retired.insert(id.clone(), why);
    }

    /// Forget that `id` was retired (the owner accepted it again by hand).
    pub(crate) fn unretire(&mut self, id: &PeerId) -> bool {
        self.retired.remove(id).is_some()
    }

    /// Put `info` in place of whatever entry its id has, trust and
    /// reputation included (a rotation hands them to the new key).
    pub(crate) fn replace(&mut self, info: PeerInfo) {
        self.peers.insert(info.id.clone(), info);
    }

    /// Number of registered peers.
    pub fn len(&self) -> usize {
        self.peers.len()
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.peers.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p2p::crypto::KeyPair;
    use crate::p2p::peer::PeerCapabilities;

    fn make_peer(trust: TrustLevel) -> PeerInfo {
        let kp = KeyPair::generate();
        PeerInfo::new(
            kp.verifying,
            kp.x25519_public,
            trust,
            PeerCapabilities::default(),
        )
    }

    fn peer_from(kp: &KeyPair, trust: TrustLevel) -> PeerInfo {
        PeerInfo::new(
            kp.verifying,
            kp.x25519_public,
            trust,
            PeerCapabilities::default(),
        )
    }

    fn empty_registry() -> PeerRegistry {
        PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        }
    }

    #[test]
    fn apply_introduction_promotes_known_anonymous_subject() {
        use crate::p2p::introduction::Introduction;
        let introducer_kp = KeyPair::generate();
        let subject_kp = KeyPair::generate();
        let mut reg = empty_registry();
        reg.upsert(peer_from(&introducer_kp, TrustLevel::Trusted));
        reg.upsert(peer_from(&subject_kp, TrustLevel::Anonymous));

        let intro = Introduction::create(
            &introducer_kp,
            subject_kp.verifying,
            TrustLevel::Registered,
            jiff::Timestamp::now() + std::time::Duration::from_secs(3_600),
        );
        let granted = reg
            .apply_introduction(&intro, jiff::Timestamp::now())
            .unwrap();
        assert_eq!(granted, TrustLevel::Registered);
        assert_eq!(
            reg.get(&intro.subject).unwrap().trust,
            TrustLevel::Registered
        );
    }

    #[test]
    fn apply_introduction_never_demotes() {
        use crate::p2p::introduction::Introduction;
        let introducer_kp = KeyPair::generate();
        let subject_kp = KeyPair::generate();
        let mut reg = empty_registry();
        reg.upsert(peer_from(&introducer_kp, TrustLevel::Trusted));
        // Subject is already operator-set Trusted.
        reg.upsert(peer_from(&subject_kp, TrustLevel::Trusted));

        let intro = Introduction::create(
            &introducer_kp,
            subject_kp.verifying,
            TrustLevel::Registered,
            jiff::Timestamp::now() + std::time::Duration::from_secs(3_600),
        );
        let granted = reg
            .apply_introduction(&intro, jiff::Timestamp::now())
            .unwrap();
        // Stays Trusted — an introduction can't lower it.
        assert_eq!(granted, TrustLevel::Trusted);
    }

    #[test]
    fn apply_introduction_rejects_unknown_subject_and_introducer() {
        use crate::p2p::introduction::Introduction;
        let introducer_kp = KeyPair::generate();
        let subject_kp = KeyPair::generate();
        let intro = Introduction::create(
            &introducer_kp,
            subject_kp.verifying,
            TrustLevel::Registered,
            jiff::Timestamp::now() + std::time::Duration::from_secs(3_600),
        );
        // Neither known.
        let mut reg = empty_registry();
        assert!(
            reg.apply_introduction(&intro, jiff::Timestamp::now())
                .is_err()
        );
        // Introducer known but not Trusted → evaluate rejects.
        reg.upsert(peer_from(&introducer_kp, TrustLevel::Registered));
        reg.upsert(peer_from(&subject_kp, TrustLevel::Anonymous));
        assert!(
            reg.apply_introduction(&intro, jiff::Timestamp::now())
                .is_err()
        );
    }

    #[test]
    fn add_and_get() {
        let mut reg = PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        };
        let peer = make_peer(TrustLevel::Anonymous);
        let id = peer.id.clone();
        reg.add(peer).unwrap();
        assert!(reg.get(&id).is_some());
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn add_duplicate_fails() {
        let mut reg = PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        };
        let peer = make_peer(TrustLevel::Anonymous);
        reg.add(peer.clone()).unwrap();
        assert!(reg.add(peer).is_err());
    }

    #[test]
    fn upsert_updates_existing() {
        let mut reg = PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        };
        let mut peer = make_peer(TrustLevel::Anonymous);
        let id = peer.id.clone();
        reg.add(peer.clone()).unwrap();

        // Update capabilities.
        peer.capabilities.cpu_cores = 32;
        reg.upsert(peer);
        assert_eq!(reg.get(&id).unwrap().capabilities.cpu_cores, 32);
        // Trust preserved.
        assert_eq!(reg.get(&id).unwrap().trust, TrustLevel::Anonymous);
    }

    #[test]
    fn remove_peer() {
        let mut reg = PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        };
        let peer = make_peer(TrustLevel::Registered);
        let id = peer.id.clone();
        reg.add(peer).unwrap();
        assert!(reg.remove(&id));
        assert!(reg.get(&id).is_none());
        assert!(!reg.remove(&id)); // already removed
    }

    #[test]
    fn by_trust_filter() {
        let mut reg = PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        };
        reg.add(make_peer(TrustLevel::Anonymous)).unwrap();
        reg.add(make_peer(TrustLevel::Registered)).unwrap();
        reg.add(make_peer(TrustLevel::Trusted)).unwrap();

        assert_eq!(reg.by_trust(TrustLevel::Anonymous).len(), 3);
        assert_eq!(reg.by_trust(TrustLevel::Registered).len(), 2);
        assert_eq!(reg.by_trust(TrustLevel::Trusted).len(), 1);
    }

    #[test]
    fn by_capability_filter() {
        let mut reg = PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        };
        let mut peer = make_peer(TrustLevel::Registered);
        peer.capabilities.cpu_cores = 16;
        peer.capabilities.memory_gib = 64;
        peer.capabilities.gpu_model = Some("RTX 4090".into());
        peer.capabilities.gpu_vram_gib = Some(24);
        reg.add(peer).unwrap();
        reg.add(make_peer(TrustLevel::Anonymous)).unwrap(); // default: 1 core, 4 GiB

        // Need 8 cores, 32 GiB, GPU with 16 GiB VRAM.
        let capable = reg.by_capability(8, 32, true, Some(16));
        assert_eq!(capable.len(), 1);

        // Need 1 core, 1 GiB, no GPU.
        let any = reg.by_capability(1, 1, false, None);
        assert_eq!(any.len(), 2);
    }

    #[test]
    fn set_trust() {
        let mut reg = PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        };
        let peer = make_peer(TrustLevel::Anonymous);
        let id = peer.id.clone();
        reg.add(peer).unwrap();

        assert!(reg.set_trust(&id, TrustLevel::Trusted));
        assert_eq!(reg.get(&id).unwrap().trust, TrustLevel::Trusted);
    }

    #[test]
    fn persist_and_load_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("peers.json");

        // Write.
        let mut reg = PeerRegistry::load(&path).unwrap();
        reg.add(make_peer(TrustLevel::Trusted)).unwrap();
        reg.add(make_peer(TrustLevel::Anonymous)).unwrap();
        reg.save().unwrap();

        // Read.
        let reg2 = PeerRegistry::load(&path).unwrap();
        assert_eq!(reg2.len(), 2);
    }

    #[test]
    fn reputation_update_persists() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("peers.json");

        let mut reg = PeerRegistry::load(&path).unwrap();
        let peer = make_peer(TrustLevel::Registered);
        let id = peer.id.clone();
        reg.add(peer).unwrap();

        reg.update_reputation(&id, true);
        reg.update_reputation(&id, true);
        reg.update_reputation(&id, false);
        reg.save().unwrap();

        let reg2 = PeerRegistry::load(&path).unwrap();
        let p = reg2.get(&id).unwrap();
        assert_eq!(p.tasks_completed, 2);
        assert_eq!(p.tasks_failed, 1);
        assert!((p.success_rate() - 2.0 / 3.0).abs() < 1e-10);
    }

    /// A retirement record is never overwritten by a rotation that names
    /// another successor (PARTICIPATION.md P11): the attempt is refused and
    /// changes nothing. The same successor keeps the first record. Only the
    /// owner's hand-accept replaces it, and a retired key cannot be added
    /// back.
    #[test]
    fn a_retirement_record_is_not_overwritten() {
        let mut reg = PeerRegistry {
            peers: HashMap::new(),
            path: PathBuf::new(),
            retired: HashMap::new(),
        };
        let (old, first, other) = (
            make_peer(TrustLevel::Registered),
            make_peer(TrustLevel::Anonymous),
            make_peer(TrustLevel::Anonymous),
        );
        reg.add(old.clone()).unwrap();
        let record = |successor: &PeerInfo, seq, at| RetiredKey {
            node: "node-desk".into(),
            successor: successor.id.clone(),
            seq,
            retired_at: jiff::Timestamp::from_second(at).unwrap(),
        };
        let kept = record(&first, 2, 100);
        reg.retire(&old.id, kept.clone()).unwrap();
        assert!(reg.get(&old.id).is_none());

        // Another successor: refused, the record stays.
        assert_eq!(
            reg.retire(&old.id, record(&other, 7, 200)),
            Err(kept.clone())
        );
        assert_eq!(reg.retired(&old.id), Some(&kept));
        // The same successor: no error, the first record stays.
        reg.retire(&old.id, record(&first, 2, 300)).unwrap();
        assert_eq!(reg.retired(&old.id), Some(&kept));
        assert!(kept.retired_by(&first.id, 2) && !kept.retired_by(&first.id, 3));
        assert!(!kept.retired_by(&other.id, 2));
        assert!(
            record(&first, 0, 1).retired_by(&first.id, 9),
            "by hand: any generation"
        );

        // A retired key is not added back.
        assert!(reg.add(old.clone()).is_err());
        assert!(reg.get(&old.id).is_none());

        // The owner's hand replaces it.
        let by_hand = record(&other, 0, 400);
        reg.retire_by_hand(&old.id, by_hand.clone());
        assert_eq!(reg.retired(&old.id), Some(&by_hand));
    }
}
