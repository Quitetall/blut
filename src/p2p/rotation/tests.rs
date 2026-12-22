// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

use super::*;
use crate::p2p::peer::PeerCapabilities;

fn now() -> Timestamp {
    Timestamp::from_second(1_800_000_000).unwrap()
}

fn info(kp: &KeyPair, trust: TrustLevel) -> PeerInfo {
    PeerInfo::new(
        kp.verifying,
        kp.x25519_public,
        trust,
        PeerCapabilities::default(),
    )
}

fn id(kp: &KeyPair) -> PeerId {
    PeerId::from_pubkey(&kp.verifying)
}

fn registry(dir: &Path) -> PeerRegistry {
    PeerRegistry::load(&dir.join("peers.json")).unwrap()
}

/// A→B→C for node `node-desk`.
fn chain_abc() -> (KeyPair, KeyPair, KeyPair, Vec<KeyRotation>) {
    let (a, b, c) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let ab = KeyRotation::create(&a, &b, "node-desk", 1, now());
    let bc = KeyRotation::create(&b, &c, "node-desk", 2, now());
    (a, b, c, vec![ab, bc])
}

/// Node bindings in memory.
#[derive(Default)]
struct MemBindings(std::sync::Mutex<BTreeMap<String, String>>);

impl MemBindings {
    fn with(node: &str, peer: &PeerId) -> Self {
        let b = Self::default();
        b.0.lock()
            .unwrap()
            .insert(node.to_string(), peer.to_string());
        b
    }
    fn holder(&self, node: &str) -> Option<String> {
        self.0.lock().unwrap().get(node).cloned()
    }
}

impl NodeBindings for MemBindings {
    fn bindings(&self) -> Result<BTreeMap<String, String>, TrainError> {
        Ok(self.0.lock().unwrap().clone())
    }
    fn transfer(&self, node: &str, from: &[String], to: &str) -> Result<bool, TrainError> {
        let mut map = self.0.lock().unwrap();
        if let Some(h) = map.get(node)
            && h != to
            && !from.contains(h)
        {
            return Ok(false);
        }
        for holder in map.values_mut() {
            if from.contains(holder) {
                *holder = to.to_string();
            }
        }
        Ok(true)
    }
}

#[test]
fn a_statement_verifies_and_any_change_breaks_it() {
    let (a, b) = (KeyPair::generate(), KeyPair::generate());
    let good = KeyRotation::create(&a, &b, "node-desk", 1, now());
    good.verify().unwrap();
    assert_eq!(good.old_id(), id(&a));
    assert_eq!(good.new_id(), id(&b));
    assert_eq!(good.new_pubkey_line().len(), 128);
    let other = KeyPair::generate();
    type Tamper<'a> = (&'a str, Box<dyn Fn(&mut KeyRotation) + 'a>);
    let tampered: [Tamper; 6] = [
        ("node", Box::new(|r| r.node = "node-lab".into())),
        ("seq", Box::new(|r| r.seq = 2)),
        (
            "new key",
            Box::new(|r| r.new_key = other.verifying.to_bytes()),
        ),
        ("x25519", Box::new(|r| r.new_x25519 = [7; 32])),
        (
            "time",
            Box::new(|r| r.issued_at = now() + jiff::SignedDuration::from_secs(1)),
        ),
        (
            "old key",
            Box::new(|r| r.old_key = other.verifying.to_bytes()),
        ),
    ];
    for (what, change) in tampered {
        let mut r = good.clone();
        change(&mut r);
        assert!(r.verify().is_err(), "a changed {what} still verifies");
    }
    // JSON round trip keeps it valid.
    let back: KeyRotation = serde_json::from_str(&serde_json::to_string(&good).unwrap()).unwrap();
    assert_eq!(back, good);
    back.verify().unwrap();
}

#[test]
fn a_statement_not_signed_by_its_old_key_is_forged() {
    let (a, b, mallory) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    // Mallory signs "A hands node-desk to B" with her own key.
    let mut forged = KeyRotation::create(&mallory, &b, "node-desk", 1, now());
    forged.old_key = a.verifying.to_bytes();
    forged.new_signature = {
        let body = forged.body();
        b.sign(&[NEW_KEY_DOMAIN, &body].concat()).to_bytes()
    };
    assert_eq!(
        forged.verify(),
        Err(RotationError::NotSignedByOldKey { seq: 1 })
    );
    // Signed by the old key but not countersigned by the new one.
    let mut unsigned = KeyRotation::create(&a, &b, "node-desk", 1, now());
    unsigned.new_signature = [0; 64];
    assert_eq!(
        unsigned.verify(),
        Err(RotationError::NotSignedByNewKey { seq: 1 })
    );
    // The two signatures are not interchangeable (domain separation).
    let mut swapped = KeyRotation::create(&a, &b, "node-desk", 1, now());
    std::mem::swap(&mut swapped.old_signature, &mut swapped.new_signature);
    assert!(swapped.verify().is_err());
}

#[test]
fn a_chain_must_follow_on() {
    let (a, b, c, chain) = chain_abc();
    verify_chain(&chain).unwrap();
    assert_eq!(verify_chain(&[]), Err(RotationError::Empty));
    // Out of order.
    let reversed: Vec<_> = chain.iter().rev().cloned().collect();
    assert!(matches!(
        verify_chain(&reversed),
        Err(RotationError::BrokenChain { .. })
    ));
    // A generation skipped.
    let skipped = vec![
        chain[0].clone(),
        KeyRotation::create(&b, &c, "node-desk", 3, now()),
    ];
    assert!(matches!(
        verify_chain(&skipped),
        Err(RotationError::BrokenChain { seq: 3, .. })
    ));
    // Another node half way.
    let renamed = vec![
        chain[0].clone(),
        KeyRotation::create(&b, &c, "node-lab", 2, now()),
    ];
    assert!(matches!(
        verify_chain(&renamed),
        Err(RotationError::BrokenChain { seq: 2, .. })
    ));
    // Back to a key already used.
    let cycle = vec![
        chain[0].clone(),
        KeyRotation::create(&b, &a, "node-desk", 2, now()),
    ];
    assert!(matches!(
        verify_chain(&cycle),
        Err(RotationError::BrokenChain { seq: 2, .. })
    ));
    // Too long.
    let mut long = Vec::new();
    let mut key = KeyPair::generate();
    for seq in 1..=(MAX_CHAIN as u64 + 1) {
        let next = KeyPair::generate();
        long.push(KeyRotation::create(&key, &next, "node-desk", seq, now()));
        key = next;
    }
    assert_eq!(
        verify_chain(&long),
        Err(RotationError::TooLong(MAX_CHAIN + 1))
    );
}

#[test]
fn an_accepted_rotation_hands_on_trust_and_bindings_and_retires_the_old_key() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, _c, chain) = chain_abc();
    let mut reg = registry(dir.path());
    let mut known = info(&a, TrustLevel::Registered);
    known.reputation = 0.9;
    known.tasks_completed = 7;
    reg.upsert(known);
    // B's handshake registered it as a stranger.
    reg.upsert(info(&b, TrustLevel::Anonymous));
    let bindings = MemBindings::with("node-desk", &id(&a));
    let outcome = accept(&mut reg, &chain[..1], &id(&b), Some(&bindings), now()).unwrap();
    let Outcome::Accepted(accepted) = outcome else {
        panic!("{outcome:?}")
    };
    assert_eq!(accepted.current, id(&b));
    assert_eq!(accepted.trust, TrustLevel::Registered);
    assert_eq!(accepted.retired, vec![id(&a)]);
    assert_eq!(accepted.seq, 1);
    let b_now = reg.get(&id(&b)).unwrap();
    assert_eq!(b_now.trust, TrustLevel::Registered);
    assert_eq!((b_now.reputation, b_now.tasks_completed), (0.9, 7));
    assert!(reg.get(&id(&a)).is_none(), "the old key is retired");
    let r = reg.retired(&id(&a)).unwrap().clone();
    assert_eq!(
        (r.successor.clone(), r.seq, r.node.as_str()),
        (id(&b), 1, "node-desk")
    );
    assert_eq!(bindings.holder("node-desk"), Some(id(&b).to_string()));
    // The retired key is never registered again by a handshake.
    reg.upsert(info(&a, TrustLevel::Anonymous));
    assert!(reg.get(&id(&a)).is_none());
    // Presented again: nothing to do.
    assert_eq!(
        accept(&mut reg, &chain[..1], &id(&b), Some(&bindings), now()).unwrap(),
        Outcome::AlreadyCurrent
    );
    // Saved and loaded, the retirement holds.
    reg.save().unwrap();
    let loaded = registry(dir.path());
    assert_eq!(loaded.retired(&id(&a)), Some(&r));
}

#[test]
fn a_chain_is_followed_from_the_first_key_known_here() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, c, chain) = chain_abc();
    // Knows only A: follows A→B→C at once.
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Trusted));
    let Outcome::Accepted(accepted) = accept(&mut reg, &chain, &id(&c), None, now()).unwrap()
    else {
        panic!()
    };
    assert_eq!(accepted.retired, vec![id(&a), id(&b)]);
    assert_eq!(reg.get(&id(&c)).unwrap().trust, TrustLevel::Trusted);
    assert_eq!(reg.retired(&id(&b)).unwrap().successor, id(&c));
    // Knew A, accepted A→B before: follows on from B.
    let mut reg = registry(&dir.path().join("second"));
    reg.upsert(info(&a, TrustLevel::Registered));
    accept(&mut reg, &chain[..1], &id(&b), None, now()).unwrap();
    let Outcome::Accepted(accepted) = accept(&mut reg, &chain, &id(&c), None, now()).unwrap()
    else {
        panic!()
    };
    assert_eq!(accepted.retired, vec![id(&b)]);
    assert_eq!(reg.get(&id(&c)).unwrap().trust, TrustLevel::Registered);
}

#[test]
fn replayed_forked_or_unknown_chains_change_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, c, chain) = chain_abc();
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Registered));
    accept(&mut reg, &chain, &id(&c), None, now()).unwrap();
    let before = serde_json::to_string(&reg).unwrap();
    // B's holder replays A→B.
    assert!(matches!(
        plan(&reg, &chain[..1], &id(&b)),
        Err(RotationError::Retired { ref key, ref successor, seq: 2 }) if *key == id(&b) && *successor == id(&c)
    ));
    // A (compromised) forks: A→M at generation 1.
    let m = KeyPair::generate();
    let fork = KeyRotation::create(&a, &m, "node-desk", 1, now());
    assert!(matches!(
        plan(&reg, &[fork], &id(&m)),
        Err(RotationError::Superseded { ref key, seq: 1, recorded_seq: 1, .. }) if *key == id(&a)
    ));
    // C's chain again: already current.
    assert!(matches!(
        plan(&reg, &chain, &id(&c)),
        Ok(Decision::AlreadyCurrent)
    ));
    // Presented by someone other than its last key.
    assert_eq!(
        plan(&reg, &chain, &id(&m)).unwrap_err(),
        RotationError::NotPresenter
    );
    // A chain from keys nobody here knows.
    let (x, y) = (KeyPair::generate(), KeyPair::generate());
    let stranger = KeyRotation::create(&x, &y, "node-x", 1, now());
    assert_eq!(
        plan(&reg, &[stranger], &id(&y)).unwrap_err(),
        RotationError::UnknownKeys
    );
    assert_eq!(serde_json::to_string(&reg).unwrap(), before);
}

#[test]
fn a_chain_naming_a_node_bound_to_another_key_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (owner, q, z) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&owner, TrustLevel::Registered));
    // The squatter's own old key is registered too.
    reg.upsert(info(&q, TrustLevel::Registered));
    let bindings = MemBindings::with("node-desk", &id(&owner));
    let squat = KeyRotation::create(&q, &z, "node-desk", 1, now());
    let err = accept(&mut reg, &[squat], &id(&z), Some(&bindings), now()).unwrap_err();
    assert_eq!(
        err,
        RotationError::NodeHeldByOther {
            node: "node-desk".into(),
            holder: id(&owner).to_string()
        }
    );
    assert_eq!(bindings.holder("node-desk"), Some(id(&owner).to_string()));
    assert!(reg.get(&id(&z)).is_none() && reg.get(&id(&q)).is_some());
    // A key that speaks for one node cannot hand on another.
    bindings
        .0
        .lock()
        .unwrap()
        .insert("node-q".into(), id(&q).to_string());
    let rename = KeyRotation::create(&q, &z, "node-other", 1, now());
    assert!(matches!(
        accept(&mut reg, &[rename], &id(&z), Some(&bindings), now()),
        Err(RotationError::OtherNode { .. })
    ));
}

#[test]
fn accepting_by_hand_retires_the_old_key_as_generation_zero() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, c) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Trusted));
    let bindings = MemBindings::with("node-desk", &id(&a));
    let accepted = accept_by_hand(
        &mut reg,
        &id(&a),
        info(&b, TrustLevel::Anonymous),
        &b.fingerprint(),
        Some(&bindings),
        now(),
    )
    .unwrap();
    assert_eq!(
        (accepted.node.as_str(), accepted.trust, accepted.seq),
        ("node-desk", TrustLevel::Trusted, 0)
    );
    assert_eq!(bindings.holder("node-desk"), Some(id(&b).to_string()));
    assert_eq!(reg.retired(&id(&a)).unwrap().seq, 0);
    // A chain from B on still follows; one replaying A→B matches the
    // by-hand record at any generation.
    let ab = KeyRotation::create(&a, &b, "node-desk", 1, now());
    let bc = KeyRotation::create(&b, &c, "node-desk", 2, now());
    let Outcome::Accepted(next) =
        accept(&mut reg, &[ab, bc], &id(&c), Some(&bindings), now()).unwrap()
    else {
        panic!()
    };
    assert_eq!(next.retired, vec![id(&b)]);
    assert_eq!(bindings.holder("node-desk"), Some(id(&c).to_string()));
    // An unknown old key is an error.
    assert!(
        accept_by_hand(
            &mut reg,
            &id(&a),
            info(&b, TrustLevel::Anonymous),
            &b.fingerprint(),
            None,
            now()
        )
        .is_err()
    );
}

/// Accepting by hand needs the new key's whole fingerprint, read on the
/// machine itself: none, a short id, or another key's is refused and
/// changes nothing; the right one, in either case, is accepted.
#[test]
fn accepting_by_hand_needs_the_new_keys_whole_fingerprint() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, other) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Trusted));
    let bindings = MemBindings::with("node-desk", &id(&a));
    let before = serde_json::to_string(&reg).unwrap();
    for wrong in [
        String::new(),
        id(&b).short(),
        // The whole peer id hashes the Ed25519 key alone: not the fingerprint.
        faster_hex::hex_string(&id(&b).0),
        other.fingerprint(),
        b.fingerprint()[..63].to_string(),
    ] {
        let err = accept_by_hand(
            &mut reg,
            &id(&a),
            info(&b, TrustLevel::Anonymous),
            &wrong,
            Some(&bindings),
            now(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("--fingerprint does not match"), "{err}");
        assert!(
            !err.contains(&b.fingerprint()),
            "the refusal must not hand out the fingerprint to copy: {err}"
        );
        assert_eq!(serde_json::to_string(&reg).unwrap(), before);
        assert_eq!(bindings.holder("node-desk"), Some(id(&a).to_string()));
    }
    let accepted = accept_by_hand(
        &mut reg,
        &id(&a),
        info(&b, TrustLevel::Anonymous),
        &b.fingerprint().to_uppercase(),
        Some(&bindings),
        now(),
    )
    .unwrap();
    assert_eq!(accepted.current, id(&b));
    assert_eq!(bindings.holder("node-desk"), Some(id(&b).to_string()));
}

/// A key's fingerprint is blake3 over the domain tag, the Ed25519 key and
/// the X25519 key, pinned against a value computed apart from this crate:
/// two keys that share an Ed25519 half and differ in the X25519 half have
/// different fingerprints, and it is never the peer id.
#[test]
fn a_key_fingerprint_covers_both_halves_of_the_pubkey_line() {
    let ed: [u8; 32] = std::array::from_fn(|i| i as u8);
    let x: [u8; 32] = std::array::from_fn(|i| 32 + i as u8);
    // python3: blake3.blake3(b"blut-key-fingerprint-v1\n" + bytes(range(64))).hexdigest()
    assert_eq!(
        key_fingerprint(&ed, &x),
        "ca5b19539ca46e0b4a88b62d41b397531c44756612780757f229bdba04595f60"
    );
    assert_ne!(key_fingerprint(&ed, &x), key_fingerprint(&ed, &[0; 32]));
    let (b, mallory) = (KeyPair::generate(), KeyPair::generate());
    let mixed = PeerInfo::new(
        b.verifying,
        mallory.x25519_public,
        TrustLevel::Anonymous,
        PeerCapabilities::default(),
    );
    assert_eq!(mixed.id, id(&b));
    assert_ne!(mixed.fingerprint(), b.fingerprint());
    assert_ne!(b.fingerprint(), faster_hex::hex_string(&id(&b).0));
    // The three ways to the same key agree.
    let a = KeyPair::generate();
    let statement = KeyRotation::create(&a, &b, "node-desk", 1, now());
    assert_eq!(
        info(&b, TrustLevel::Anonymous).fingerprint(),
        b.fingerprint()
    );
    assert_eq!(statement.new_fingerprint(), b.fingerprint());
}

/// Finding: the fingerprint was the peer id, a hash of the Ed25519 key
/// alone, so a line pairing the new Ed25519 key with another X25519 key
/// passed under the fingerprint read on the machine, and inputs were sealed
/// to a key nobody confirmed. The fingerprint now covers the X25519 key: the
/// line is refused, and nothing changes.
#[test]
fn the_fingerprint_read_on_the_machine_pins_its_x25519_key() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, mallory) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Trusted));
    let bindings = MemBindings::with("node-desk", &id(&a));
    let before = serde_json::to_string(&reg).unwrap();
    // B's Ed25519 key with Mallory's X25519 key, under the fingerprint
    // `blut p2p keys show` prints on B.
    let mixed = PeerInfo::new(
        b.verifying,
        mallory.x25519_public,
        TrustLevel::Anonymous,
        PeerCapabilities::default(),
    );
    let refused = accept_by_hand(
        &mut reg,
        &id(&a),
        mixed,
        &b.fingerprint(),
        Some(&bindings),
        now(),
    );
    assert!(
        refused.is_err(),
        "accepted with Mallory's X25519 key: {:?}",
        reg.get(&id(&b))
            .map(|p| faster_hex::hex_string(p.x25519_pub.as_bytes()))
    );
    let err = refused.unwrap_err().to_string();
    assert!(err.contains("--fingerprint does not match"), "{err}");
    assert_eq!(serde_json::to_string(&reg).unwrap(), before);
    assert_eq!(bindings.holder("node-desk"), Some(id(&a).to_string()));
    // B's own line: accepted, inputs sealed to B's X25519 key.
    accept_by_hand(
        &mut reg,
        &id(&a),
        info(&b, TrustLevel::Anonymous),
        &b.fingerprint(),
        Some(&bindings),
        now(),
    )
    .unwrap();
    assert_eq!(
        reg.get(&id(&b)).unwrap().x25519_pub.as_bytes(),
        b.x25519_public.as_bytes()
    );
}

/// Finding: when the new key was already registered, `accept_by_hand` kept
/// the registry's X25519 key silently and dropped the confirmed line's, so
/// a registry entry with another X25519 key survived the owner's
/// confirmation. A registered new key whose X25519 key differs from the
/// line's is refused, either way round, and nothing changes; when they
/// agree it is accepted.
#[test]
fn a_registered_new_key_with_another_x25519_key_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, mallory) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mixed = PeerInfo::new(
        b.verifying,
        mallory.x25519_public,
        TrustLevel::Anonymous,
        PeerCapabilities::default(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Trusted));
    let bindings = MemBindings::with("node-desk", &id(&a));
    // B registered here with Mallory's X25519 key; the owner gives B's own
    // line and fingerprint.
    reg.upsert(mixed.clone());
    let before = serde_json::to_string(&reg).unwrap();
    let refused = accept_by_hand(
        &mut reg,
        &id(&a),
        info(&b, TrustLevel::Anonymous),
        &b.fingerprint(),
        Some(&bindings),
        now(),
    );
    assert!(
        refused.is_err(),
        "accepted, sealing to the registry's X25519 key {:?}",
        reg.get(&id(&b))
            .map(|p| faster_hex::hex_string(p.x25519_pub.as_bytes()))
    );
    let err = refused.unwrap_err().to_string();
    assert!(err.contains("another X25519 key"), "{err}");
    assert_eq!(serde_json::to_string(&reg).unwrap(), before);
    assert_eq!(bindings.holder("node-desk"), Some(id(&a).to_string()));
    assert!(reg.retired(&id(&a)).is_none());
    // The other way round: B registered with its own X25519 key, a line
    // carrying Mallory's under that line's own fingerprint.
    reg.remove(&id(&b));
    reg.upsert(info(&b, TrustLevel::Anonymous));
    let before = serde_json::to_string(&reg).unwrap();
    let err = accept_by_hand(
        &mut reg,
        &id(&a),
        mixed.clone(),
        &mixed.fingerprint(),
        Some(&bindings),
        now(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("another X25519 key"), "{err}");
    assert_eq!(serde_json::to_string(&reg).unwrap(), before);
    // B's own line and fingerprint, matching the registry: accepted.
    accept_by_hand(
        &mut reg,
        &id(&a),
        info(&b, TrustLevel::Anonymous),
        &b.fingerprint(),
        Some(&bindings),
        now(),
    )
    .unwrap();
    assert_eq!(
        reg.get(&id(&b)).unwrap().x25519_pub.as_bytes(),
        b.x25519_public.as_bytes()
    );
    assert_eq!(reg.get(&id(&b)).unwrap().trust, TrustLevel::Trusted);
}

/// Finding: the offered command carried the new key's fingerprint, so
/// running it as printed passed the check meant to prove the owner read
/// the fingerprint on the machine itself. The command as printed is now
/// refused, and the command, its instructions and the record name the
/// fingerprint nowhere; only the fingerprint read on the machine accepts
/// the key.
#[test]
fn the_offered_command_as_printed_does_not_accept_the_key() {
    let dir = tempfile::tempdir().unwrap();
    let (a, member) = (KeyPair::generate(), KeyPair::generate());
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Trusted));
    reg.upsert(info(&member, TrustLevel::Registered));
    let bindings = MemBindings::with("node-desk", &id(&a));
    let conflict = KeyConflict::assess(
        &reg,
        "node-desk",
        id(&a).to_string(),
        id(&member).to_string(),
        "statement 1: key a was already rotated here; this one is replayed or a fork",
        &[KeyRotation::create(&a, &member, "node-desk", 1, now())],
    );
    let command = conflict.accept_command().expect("offered");
    // Run as printed: `blut p2p peers rotate OLD LINE --fingerprint FP`.
    let words: Vec<&str> = command.split_whitespace().collect();
    assert_eq!(words[..4], ["blut", "p2p", "peers", "rotate"]);
    let line = words[5];
    let (_, printed) = command.split_once("--fingerprint ").expect("--fingerprint");
    let mut keys = [0u8; 64];
    faster_hex::hex_decode(line.as_bytes(), &mut keys).unwrap();
    let new = PeerInfo::new(
        ed25519_dalek::VerifyingKey::from_bytes(&keys[..32].try_into().unwrap()).unwrap(),
        x25519_dalek::PublicKey::from(<[u8; 32]>::try_from(&keys[32..]).unwrap()),
        TrustLevel::Anonymous,
        PeerCapabilities::default(),
    );
    let before = serde_json::to_string(&reg).unwrap();
    assert!(
        accept_by_hand(
            &mut reg,
            &id(&a),
            new.clone(),
            printed,
            Some(&bindings),
            now()
        )
        .is_err(),
        "the command as printed accepted the key: {command}"
    );
    assert_eq!(serde_json::to_string(&reg).unwrap(), before);
    assert_eq!(bindings.holder("node-desk"), Some(id(&a).to_string()));
    for text in [
        command.clone(),
        conflict.how_to_accept(),
        conflict.lines().join("\n"),
        serde_json::to_string(&conflict).unwrap(),
    ] {
        for print in [member.fingerprint(), faster_hex::hex_string(&id(&member).0)] {
            assert!(
                !text.contains(&print),
                "the fingerprint is handed out: {text}"
            );
        }
    }
    // With the fingerprint read on the machine itself: accepted.
    let accepted = accept_by_hand(
        &mut reg,
        &id(&a),
        new,
        &member.fingerprint(),
        Some(&bindings),
        now(),
    )
    .unwrap();
    assert_eq!(accepted.current, id(&member));
    assert_eq!(bindings.holder("node-desk"), Some(id(&member).to_string()));
}

/// Finding (review of K1): an offer was gated on whether one of the
/// chain's old keys was known here, which the presenter writes itself: a
/// registered member's chain with garbage signatures naming the bound key,
/// or its own key, as the old key, or a valid chain from a key that merely
/// connected once, was offered a node bound to another key. Only a valid
/// chain that ends at its presenter and that the bound key, or a key
/// retired here into it, signed is a hand-over the node's key made.
#[test]
fn only_a_hand_over_the_bound_key_signed_counts() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, m, p, x) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Registered));
    reg.upsert(info(&p, TrustLevel::Registered));
    // X connected once: its handshake made it anonymous here.
    reg.upsert(info(&x, TrustLevel::Anonymous));
    let (a_shown, p_shown) = (id(&a).to_string(), id(&p).to_string());
    // A's own hand-over to P: signed by the bound key.
    let a_to_p = KeyRotation::create(&a, &p, "node-desk", 1, now());
    assert!(signed_by_bound(
        &reg,
        std::slice::from_ref(&a_to_p),
        &p_shown,
        &a_shown
    ));
    // Garbage signatures, naming A or P itself as the old key: anyone can
    // write it.
    for old in [a.verifying.to_bytes(), p.verifying.to_bytes()] {
        let mut forged = KeyRotation::create(&m, &p, "node-desk", 1, now());
        forged.old_key = old;
        assert!(!signed_by_bound(&reg, &[forged], &p_shown, &a_shown));
    }
    let mut flipped = a_to_p.clone();
    flipped.old_signature[0] ^= 1;
    assert!(!signed_by_bound(&reg, &[flipped], &p_shown, &a_shown));
    let zero = KeyRotation::create(&a, &p, "node-desk", 0, now());
    assert!(!signed_by_bound(&reg, &[zero], &p_shown, &a_shown));
    // Valid, but signed by a key other than the bound one: X, known here
    // only because it connected.
    let x_to_p = KeyRotation::create(&x, &p, "node-desk", 1, now());
    assert!(!signed_by_bound(&reg, &[x_to_p], &p_shown, &a_shown));
    // A's real statement, replayed by a key it does not end at.
    let a_to_b = KeyRotation::create(&a, &b, "node-desk", 1, now());
    assert!(!signed_by_bound(
        &reg,
        std::slice::from_ref(&a_to_b),
        &p_shown,
        &a_shown
    ));
    // No statement at all.
    assert!(!signed_by_bound(&reg, &[], &p_shown, &a_shown));
    // A fork: A was rotated here to B, so the node is bound to B; a valid
    // A→M signed by A (retired into B) is a hand-over by B's lineage.
    accept(&mut reg, &[a_to_b], &id(&b), None, now()).unwrap();
    let (b_shown, m_shown) = (id(&b).to_string(), id(&m).to_string());
    let fork = KeyRotation::create(&a, &m, "node-desk", 1, now());
    assert!(signed_by_bound(
        &reg,
        std::slice::from_ref(&fork),
        &m_shown,
        &b_shown
    ));
    // ... but not of a node bound to a key A was never retired into.
    assert!(!signed_by_bound(&reg, &[fork], &m_shown, &p_shown));
}

/// Finding: links after the key known here were not checked against the
/// retired keys, and `retire` overwrote their records. A key retired here
/// by another rotation, met again as an intermediate link of a chain, is
/// refused, and its record and everything else stay as they were.
#[test]
fn a_key_retired_by_another_rotation_cannot_be_an_intermediate_link() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, c) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let x = KeyPair::generate();
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Registered));
    // B was retired here by a rotation of its own, B→X at generation 2.
    reg.upsert(info(&b, TrustLevel::Registered));
    let b_to_x = KeyRotation::create(&b, &x, "node-desk", 2, now());
    let Outcome::Accepted(_) = accept(&mut reg, &[b_to_x], &id(&x), None, now()).unwrap() else {
        panic!()
    };
    let record = reg.retired(&id(&b)).unwrap().clone();
    let before = serde_json::to_string(&reg).unwrap();
    // A chain anchored at A passing through B to C.
    let ab = KeyRotation::create(&a, &b, "node-desk", 1, now());
    let bc = KeyRotation::create(&b, &c, "node-desk", 2, now());
    let err = plan(&reg, &[ab.clone(), bc.clone()], &id(&c)).unwrap_err();
    assert!(
        matches!(err, RotationError::Superseded { ref key, ref successor, seq: 2, recorded_seq: 2 } if *key == id(&b) && *successor == id(&x)),
        "{err:?}"
    );
    let bindings = MemBindings::with("node-desk", &id(&a));
    assert!(accept(&mut reg, &[ab, bc], &id(&c), Some(&bindings), now()).is_err());
    assert_eq!(
        reg.retired(&id(&b)),
        Some(&record),
        "the record is not rewritten"
    );
    assert_eq!(serde_json::to_string(&reg).unwrap(), before);
    assert_eq!(bindings.holder("node-desk"), Some(id(&a).to_string()));
}

/// A new key equal to a key retired here (resurrected half way through a
/// chain) is refused: its record would be rewritten to name the chain's
/// next key. The same chain through a key retired by that very link (the
/// same successor and generation) is followed.
#[test]
fn a_new_key_equal_to_a_retired_key_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (a, r, c, y) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Registered));
    reg.upsert(info(&r, TrustLevel::Registered));
    // R was retired here by its own rotation, R→Y at generation 5.
    let r_to_y = KeyRotation::create(&r, &y, "node-lab", 5, now());
    let Outcome::Accepted(_) = accept(&mut reg, &[r_to_y], &id(&y), None, now()).unwrap() else {
        panic!()
    };
    let before = serde_json::to_string(&reg).unwrap();
    // A→R (R the new key), R→C.
    let ar = KeyRotation::create(&a, &r, "node-desk", 1, now());
    let rc = KeyRotation::create(&r, &c, "node-desk", 2, now());
    let err = plan(&reg, &[ar.clone(), rc], &id(&c)).unwrap_err();
    assert!(
        matches!(err, RotationError::Superseded { ref key, .. } if *key == id(&r)),
        "{err:?}"
    );
    // Ending at R: the presenter is retired.
    assert!(matches!(
        plan(&reg, &[ar], &id(&r)),
        Err(RotationError::Retired { .. })
    ));
    assert_eq!(serde_json::to_string(&reg).unwrap(), before);
    assert_eq!(reg.retired(&id(&r)).unwrap().successor, id(&y));

    // Through a key retired by that very link: followed, the record kept.
    let mut reg = registry(&dir.path().join("exact"));
    reg.upsert(info(&a, TrustLevel::Registered));
    let (b, d) = (KeyPair::generate(), KeyPair::generate());
    let ab = KeyRotation::create(&a, &b, "node-desk", 1, now());
    let bd = KeyRotation::create(&b, &d, "node-desk", 2, now());
    let kept = RetiredKey {
        node: "node-desk".into(),
        successor: id(&d),
        seq: 2,
        retired_at: Timestamp::from_second(1).unwrap(),
    };
    reg.retire(&id(&b), kept.clone()).unwrap();
    let Outcome::Accepted(accepted) = accept(&mut reg, &[ab, bd], &id(&d), None, now()).unwrap()
    else {
        panic!()
    };
    assert_eq!(accepted.retired, vec![id(&a), id(&b)]);
    assert_eq!(reg.retired(&id(&b)), Some(&kept), "the first record stays");
}

/// An overwrite attempt through `apply`: a plan made against the registry
/// as it was, applied after another rotation retired one of its keys to
/// another successor, is refused whole; nothing changes.
#[test]
fn a_stale_plan_cannot_overwrite_a_retirement() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, c, chain) = chain_abc();
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Registered));
    let Decision::Apply(stale) = plan(&reg, &chain, &id(&c)).unwrap() else {
        panic!()
    };
    // Meanwhile B is retired to X by another rotation.
    let x = KeyPair::generate();
    reg.retire(
        &id(&b),
        RetiredKey {
            node: "node-desk".into(),
            successor: id(&x),
            seq: 2,
            retired_at: now(),
        },
    )
    .unwrap();
    let before = serde_json::to_string(&reg).unwrap();
    let err = apply(&mut reg, *stale, now()).unwrap_err();
    assert!(
        matches!(err, RotationError::Superseded { ref key, .. } if *key == id(&b)),
        "{err:?}"
    );
    assert_eq!(serde_json::to_string(&reg).unwrap(), before);
    assert!(reg.get(&id(&a)).is_some(), "A is not retired either");
    assert_eq!(reg.retired(&id(&b)).unwrap().successor, id(&x));
}

/// Hand-accept still works after rotations: the owner may take a node back
/// to a key retired by an accepted chain, replacing records the chain left.
#[test]
fn accepting_by_hand_may_replace_a_retirement_record() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, c, chain) = chain_abc();
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Trusted));
    let bindings = MemBindings::with("node-desk", &id(&a));
    accept(&mut reg, &chain, &id(&c), Some(&bindings), now()).unwrap();
    assert_eq!(reg.retired(&id(&b)).unwrap().successor, id(&c));
    // The owner goes back to B by hand.
    let accepted = accept_by_hand(
        &mut reg,
        &id(&c),
        info(&b, TrustLevel::Anonymous),
        &b.fingerprint(),
        Some(&bindings),
        now(),
    )
    .unwrap();
    assert_eq!((accepted.current.clone(), accepted.seq), (id(&b), 0));
    assert!(reg.retired(&id(&b)).is_none(), "B is current again");
    assert_eq!(reg.get(&id(&b)).unwrap().trust, TrustLevel::Trusted);
    let c_record = reg.retired(&id(&c)).unwrap();
    assert_eq!((c_record.successor.clone(), c_record.seq), (id(&b), 0));
    assert_eq!(bindings.holder("node-desk"), Some(id(&b).to_string()));
}

#[test]
fn check_key_names_what_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b, _c, chain) = chain_abc();
    let mut reg = registry(dir.path());
    reg.upsert(info(&a, TrustLevel::Registered));
    let bindings = MemBindings::with("node-desk", &id(&a));
    let map = bindings.bindings().unwrap();
    let shown = |kp: &KeyPair| id(kp).to_string();
    assert_eq!(
        check_key(&reg, &map, "node-desk", &shown(&a)),
        KeyCheck::Current
    );
    assert_eq!(
        check_key(&reg, &map, "node-lab", &shown(&b)),
        KeyCheck::Unbound
    );
    let conflict = check_key(&reg, &map, "node-desk", &shown(&b));
    assert_eq!(conflict, KeyCheck::Conflict { bound: shown(&a) });
    assert!(conflict.refused());
    accept(&mut reg, &chain[..1], &id(&b), Some(&bindings), now()).unwrap();
    let map = bindings.bindings().unwrap();
    assert_eq!(
        check_key(&reg, &map, "node-desk", &shown(&b)),
        KeyCheck::Current
    );
    assert_eq!(
        check_key(&reg, &map, "node-desk", &shown(&a)),
        KeyCheck::Retired {
            successor: id(&b),
            seq: 1
        }
    );
}

#[test]
fn conflicts_are_kept_once_per_key_and_cleared() {
    let dir = tempfile::tempdir().unwrap();
    let reg = registry(dir.path());
    let path = conflicts_path(&dir.path().join("peers.json"));
    assert_eq!(path, dir.path().join(CONFLICTS_FILE));
    assert!(read_conflicts(&path, &reg).unwrap().is_empty());
    let first = KeyConflict::new("node-desk", "aaaa", "bbbb", "first");
    record_conflict(&path, first.clone()).unwrap();
    record_conflict(
        &path,
        KeyConflict::new("node-desk", "aaaa", "bbbb", "second"),
    )
    .unwrap();
    let got = read_conflicts(&path, &reg).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].reason, "second");
    assert_eq!(got[0].first_seen, first.first_seen);
    assert_eq!(got[0].accept_command(), None, "informational");
    for i in 0..(MAX_CONFLICTS + 5) {
        record_conflict(
            &path,
            KeyConflict::new(format!("node-{i}"), "aaaa", "cccc", "many"),
        )
        .unwrap();
    }
    assert_eq!(read_conflicts(&path, &reg).unwrap().len(), MAX_CONFLICTS);
    let cleared = clear_conflicts(&path, |c| c.claimed == "cccc").unwrap();
    assert!(cleared > 0);
    assert!(
        read_conflicts(&path, &reg)
            .unwrap()
            .iter()
            .all(|c| c.claimed != "cccc")
    );
    assert_eq!(
        clear_conflicts(&dir.path().join("absent.json"), |_| true).unwrap(),
        0
    );
}

#[test]
fn rotating_a_key_file_extends_its_chain() {
    let dir = tempfile::tempdir().unwrap();
    let key = dir.path().join("identity.key");
    let first = KeyPair::generate();
    std::fs::write(&key, first.to_bytes()).unwrap();
    assert_eq!(chain_path(&key), dir.path().join("identity.rotations.json"));
    assert!(presented_chain(&key, &first).unwrap().is_empty());

    let one = rotate_key_file(&key, "node-desk", now()).unwrap();
    assert_eq!(one.old, id(&first));
    assert_eq!(
        (one.statement.seq, one.restarted, one.resumed),
        (1, false, false)
    );
    let second = read_key(&key).unwrap();
    assert_eq!(id(&second), one.new);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let mode = std::fs::metadata(&key).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "the new secret is the owner's only");
    }
    let two = rotate_key_file(&key, "node-desk", now()).unwrap();
    assert_eq!(two.statement.seq, 2);
    let third = read_key(&key).unwrap();
    let chain = presented_chain(&key, &third).unwrap();
    assert_eq!(chain.len(), 2);
    verify_chain(&chain).unwrap();
    assert_eq!(chain[0].old_id(), id(&first));
    assert_eq!(chain[1].new_id(), id(&third));
    // Another machine's node identity cannot extend it.
    assert!(rotate_key_file(&key, "node-other", now()).is_err());
    // A key replaced by other means presents nothing, and the next rotation
    // starts a new chain from it.
    let replaced = KeyPair::generate();
    std::fs::write(&key, replaced.to_bytes()).unwrap();
    assert!(presented_chain(&key, &replaced).is_err());
    let fresh = rotate_key_file(&key, "node-desk", now()).unwrap();
    assert!(fresh.restarted);
    assert_eq!(fresh.statement.seq, 1);
    assert_eq!(fresh.old, id(&replaced));
}

#[test]
fn an_interrupted_rotation_is_finished_not_repeated() {
    let dir = tempfile::tempdir().unwrap();
    let key = dir.path().join("identity.key");
    let old = KeyPair::generate();
    std::fs::write(&key, old.to_bytes()).unwrap();
    let done = rotate_key_file(&key, "node-desk", now()).unwrap();
    // Undo the last step: the old key back, the new one pending.
    let new_bytes = std::fs::read(&key).unwrap();
    std::fs::write(pending_path(&key), &new_bytes).unwrap();
    std::fs::write(&key, old.to_bytes()).unwrap();
    let resumed = rotate_key_file(&key, "node-desk", now()).unwrap();
    assert!(resumed.resumed);
    assert_eq!(resumed.new, done.new);
    assert_eq!(std::fs::read(&key).unwrap(), new_bytes);
    assert!(!pending_path(&key).exists());
    assert_eq!(read_chain(&chain_path(&key)).unwrap().len(), 1);
}

/// A statement's node identity is peer text: an ANSI escape, a newline or
/// an over-long name is refused at verify (`p2p::peer_text`), signatures
/// and all, so it never reaches a registry, a log or a terminal.
#[test]
fn a_node_identity_that_is_not_a_node_name_is_refused_at_verify() {
    let (a, b) = (KeyPair::generate(), KeyPair::generate());
    let long = "n".repeat(crate::p2p::peer_text::MAX_NODE_NAME + 1);
    for node in [
        "node-desk\u{1b}[2J",
        "node-desk\nINFO key rotation: accepted",
        long.as_str(),
        "",
        "node desk",
    ] {
        let statement = KeyRotation::create(&a, &b, node, 1, now());
        assert!(
            matches!(
                statement.verify(),
                Err(RotationError::Malformed { seq: 1, .. })
            ),
            "{node:?}"
        );
        assert!(verify_chain(std::slice::from_ref(&statement)).is_err());
        let dir = tempfile::tempdir().unwrap();
        let mut reg = registry(dir.path());
        reg.upsert(info(&a, TrustLevel::Registered));
        assert!(plan(&reg, &[statement], &id(&b)).is_err());
    }
    let longest = "n".repeat(crate::p2p::peer_text::MAX_NODE_NAME);
    KeyRotation::create(&a, &b, &longest, 1, now())
        .verify()
        .unwrap();
    // This machine does not sign one either.
    let dir = tempfile::tempdir().unwrap();
    let key = dir.path().join("identity.key");
    std::fs::write(&key, a.to_bytes()).unwrap();
    assert!(rotate_key_file(&key, "node\u{1b}[31m", now()).is_err());
    assert_eq!(
        read_key(&key).unwrap().to_bytes(),
        a.to_bytes(),
        "unchanged"
    );
    assert!(!chain_path(&key).exists());
}

/// A refusal is offered with the command that accepts it only for a key
/// the registry holds at `registered` or more, from a valid statement the
/// bound key signed; the line comes from the registry, and the fingerprint
/// is left to read on the machine itself. Anything else is informational:
/// no line, no command.
#[test]
fn only_a_registered_presenter_is_offered_a_command() {
    let dir = tempfile::tempdir().unwrap();
    let (a, member, stranger, unregistered, x) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&member, TrustLevel::Registered));
    reg.upsert(info(&stranger, TrustLevel::Anonymous));
    let shown = |kp: &KeyPair| id(kp).to_string();
    let bound = shown(&a);
    let from_a = |kp: &KeyPair| vec![KeyRotation::create(&a, kp, "node-desk", 1, now())];
    let offered = KeyConflict::assess(
        &reg,
        "node-desk",
        &bound,
        shown(&member),
        "a fork",
        &from_a(&member),
    );
    let line = info(&member, TrustLevel::Registered).pubkey_line();
    assert_eq!(offered.pubkey.as_deref(), Some(line.as_str()));
    assert!(offered.offered());
    assert_eq!(
        offered.accept_command(),
        Some(format!(
            "blut p2p peers rotate {bound} {line} --fingerprint <fingerprint read on that machine>"
        ))
    );
    assert!(
        offered
            .how_to_accept()
            .contains("run `blut p2p keys show` on that machine itself"),
        "{}",
        offered.how_to_accept()
    );
    // A line that is not the claimed key's is not offered.
    let mut mismatched = offered.clone();
    mismatched.pubkey = Some(info(&stranger, TrustLevel::Registered).pubkey_line());
    assert!(!mismatched.offered() && mismatched.accept_command().is_none());
    // Not signed by the bound key (`signed_by_bound` false): never offered,
    // even for a member; nor is a key that brought no statement.
    let unsigned = KeyConflict::assess(
        &reg,
        "node-desk",
        &bound,
        shown(&member),
        "held by another",
        &[KeyRotation::create(&x, &member, "node-desk", 1, now())],
    );
    let no_statement = KeyConflict::assess(&reg, "node-desk", &bound, shown(&member), "x", &[]);
    // Anonymous, and a key the registry does not hold at all.
    let anonymous = KeyConflict::assess(
        &reg,
        "node-desk",
        &bound,
        shown(&stranger),
        "x",
        &from_a(&stranger),
    );
    let absent = KeyConflict::assess(
        &reg,
        "node-desk",
        &bound,
        shown(&unregistered),
        "x",
        &from_a(&unregistered),
    );
    for c in [unsigned, no_statement, anonymous, absent] {
        assert_eq!(c.pubkey, None);
        assert_eq!(c.accept_command(), None);
        assert!(!c.offered());
        assert!(
            c.how_to_accept().starts_with("informational"),
            "{}",
            c.how_to_accept()
        );
    }
}

/// Review of K2: a recorded offer was shown as stored, so lowering or
/// removing its key (`blut p2p peers trust`, `peers remove`) left the
/// command that hands it the node in `cluster status` and `doctor` until
/// the key presented again, or forever. Read back, a record is offered only
/// while the registry holds its key at `registered` or more with the line
/// recorded; reading changes nothing on disk.
#[test]
fn a_recorded_offer_is_checked_against_the_registry_when_read() {
    let dir = tempfile::tempdir().unwrap();
    let path = conflicts_path(&dir.path().join("peers.json"));
    let (a, member, other) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&member, TrustLevel::Registered));
    let offered = KeyConflict::assess(
        &reg,
        "node-desk",
        id(&a).to_string(),
        id(&member).to_string(),
        "a fork",
        &[KeyRotation::create(&a, &member, "node-desk", 1, now())],
    );
    assert!(offered.offered());
    record_conflict(&path, offered).unwrap();
    let read = |reg: &PeerRegistry| {
        let mut got = read_conflicts(&path, reg).unwrap();
        assert_eq!(got.len(), 1, "{got:?}");
        got.remove(0)
    };
    assert!(read(&reg).offered());
    // Lowered below `registered`: informational, no line, no command.
    assert!(reg.set_trust(&id(&member), TrustLevel::Anonymous));
    let lowered = read(&reg);
    assert_eq!(lowered.pubkey, None, "{lowered:?}");
    assert_eq!(lowered.accept_command(), None);
    assert!(lowered.how_to_accept().starts_with("informational"));
    // Raised again, with the line recorded: offered again.
    assert!(reg.set_trust(&id(&member), TrustLevel::Trusted));
    assert!(read(&reg).offered());
    // The same Ed25519 key registered with another X25519 key.
    let mut rekeyed = registry(&dir.path().join("rekeyed"));
    rekeyed.upsert(PeerInfo::new(
        member.verifying,
        other.x25519_public,
        TrustLevel::Trusted,
        PeerCapabilities::default(),
    ));
    assert!(!read(&rekeyed).offered());
    // Removed.
    assert!(reg.remove(&id(&member)));
    assert!(!read(&reg).offered());
    // Reading wrote nothing: the record on disk keeps what was assessed.
    assert!(read_recorded(&path).unwrap()[0].pubkey.is_some());
}

/// Review of the advert path: the owner's new key, refused with a chain
/// the node's key signed, is recorded offered; its own advert for the node
/// (no statement, so informational) re-recorded the same node and key and
/// replaced the record, line included, so `cluster status` listed the
/// offer informational in the run that saw the advert, and `doctor` until
/// the key presented its chain again. An informational sighting keeps an
/// offer for the same bound key, with its reason, and marks it seen; one
/// for another bound key replaces it.
#[test]
fn an_informational_sighting_keeps_a_recorded_offer() {
    let dir = tempfile::tempdir().unwrap();
    let path = conflicts_path(&dir.path().join("peers.json"));
    let (a, member, other) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let mut reg = registry(dir.path());
    reg.upsert(info(&member, TrustLevel::Registered));
    let offered = KeyConflict::assess(
        &reg,
        "node-desk",
        id(&a).to_string(),
        id(&member).to_string(),
        "a fork",
        &[KeyRotation::create(&a, &member, "node-desk", 1, now())],
    );
    assert!(offered.offered());
    record_conflict(&path, offered.clone()).unwrap();
    let mut advert = KeyConflict::new(
        "node-desk",
        id(&a).to_string(),
        id(&member).to_string(),
        "it advertises the node with no rotation statement",
    );
    advert.last_seen = offered.last_seen + jiff::SignedDuration::from_secs(60);
    record_conflict(&path, advert.clone()).unwrap();
    let got = read_conflicts(&path, &reg).unwrap();
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(got[0].offered(), "{got:?}");
    assert_eq!(got[0].reason, "a fork");
    assert_eq!(got[0].pubkey, offered.pubkey);
    assert_eq!(got[0].first_seen, offered.first_seen);
    assert_eq!(got[0].last_seen, advert.last_seen);
    // Kept offered, it still outlasts a flood of informational records.
    for i in 0..(2 * MAX_CONFLICTS) {
        record_conflict(
            &path,
            KeyConflict::new("node-desk", "aaaa", format!("{i:016x}"), "x"),
        )
        .unwrap();
    }
    record_conflict(&path, advert).unwrap();
    let got = read_conflicts(&path, &reg).unwrap();
    assert!(
        got.iter()
            .any(|c| c.claimed == id(&member).to_string() && c.offered()),
        "{got:?}"
    );
    // The node bound here to another key since: the new sighting replaces
    // the record.
    record_conflict(
        &path,
        KeyConflict::new(
            "node-desk",
            id(&other).to_string(),
            id(&member).to_string(),
            "rebound",
        ),
    )
    .unwrap();
    let got = read_conflicts(&path, &reg).unwrap();
    let rec = got
        .iter()
        .find(|c| c.claimed == id(&member).to_string())
        .expect("the record is kept");
    assert_eq!(rec.bound, id(&other).to_string());
    assert_eq!(rec.reason, "rebound");
    assert_eq!(rec.pubkey, None, "{rec:?}");
}

/// One record per node and presenter however often it presents; the store
/// holds at most `MAX_CONFLICTS`, and a flood of informational records
/// from strangers cycling keys does not push out an offered one; a node
/// identity that is not a node name is not recorded.
#[test]
fn conflicts_are_deduplicated_and_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let path = conflicts_path(&dir.path().join("peers.json"));
    let (a, member) = (KeyPair::generate(), KeyPair::generate());
    let mut reg = registry(dir.path());
    reg.upsert(info(&member, TrustLevel::Registered));
    let offered = KeyConflict::assess(
        &reg,
        "node-desk",
        id(&a).to_string(),
        id(&member).to_string(),
        "a fork",
        &[KeyRotation::create(&a, &member, "node-desk", 1, now())],
    );
    assert!(offered.offered());
    record_conflict(&path, offered.clone()).unwrap();
    for i in 0..10 {
        let mut again = KeyConflict::new(
            "node-desk",
            id(&a).to_string(),
            id(&member).to_string(),
            "again",
        );
        again.reason = format!("seen {i}");
        again.pubkey = offered.pubkey.clone();
        record_conflict(&path, again).unwrap();
    }
    let got = read_conflicts(&path, &reg).unwrap();
    assert_eq!(got.len(), 1, "{got:?}");
    assert_eq!(got[0].reason, "seen 9");
    assert_eq!(got[0].first_seen, offered.first_seen);
    // A stranger cycling keys.
    for i in 0..(3 * MAX_CONFLICTS) {
        record_conflict(
            &path,
            KeyConflict::new(
                "node-desk",
                "aaaa",
                format!("{i:016x}"),
                "no key known here",
            ),
        )
        .unwrap();
    }
    let got = read_conflicts(&path, &reg).unwrap();
    assert_eq!(got.len(), MAX_CONFLICTS);
    assert!(
        got.iter()
            .any(|c| c.claimed == id(&member).to_string() && c.offered()),
        "the offered record survives the flood"
    );
    // Not a node name: refused, nothing written.
    let before = std::fs::read(&path).unwrap();
    for node in ["node\u{1b}[2J", "node\nforged", ""] {
        assert!(record_conflict(&path, KeyConflict::new(node, "aaaa", "bbbb", "x")).is_err());
    }
    assert_eq!(std::fs::read(&path).unwrap(), before);
    // A reason is cut to a bound.
    record_conflict(
        &path,
        KeyConflict::new("node-long", "aaaa", "bbbb", "r".repeat(10 * MAX_REASON)),
    )
    .unwrap();
    let long = read_conflicts(&path, &reg)
        .unwrap()
        .into_iter()
        .find(|c| c.node == "node-long")
        .expect("the newest record is kept");
    assert!(long.reason.len() <= MAX_REASON);
}
