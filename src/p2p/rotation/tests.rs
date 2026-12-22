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
            None,
            now()
        )
        .is_err()
    );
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
    let path = conflicts_path(&dir.path().join("peers.json"));
    assert_eq!(path, dir.path().join(CONFLICTS_FILE));
    assert!(read_conflicts(&path).unwrap().is_empty());
    let first = KeyConflict::new("node-desk", "aaaa", "bbbb", None, "first");
    record_conflict(&path, first.clone()).unwrap();
    let line = "cd".repeat(64);
    record_conflict(
        &path,
        KeyConflict::new("node-desk", "aaaa", "bbbb", Some(line.clone()), "second"),
    )
    .unwrap();
    let got = read_conflicts(&path).unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].reason, "second");
    assert_eq!(got[0].first_seen, first.first_seen);
    assert_eq!(
        got[0].accept_command(),
        format!("blut p2p peers rotate aaaa {line}")
    );
    for i in 0..(MAX_CONFLICTS + 5) {
        record_conflict(
            &path,
            KeyConflict::new(format!("node-{i}"), "aaaa", "cccc", None, "many"),
        )
        .unwrap();
    }
    assert_eq!(read_conflicts(&path).unwrap().len(), MAX_CONFLICTS);
    let cleared = clear_conflicts(&path, |c| c.claimed == "cccc").unwrap();
    assert!(cleared > 0);
    assert!(
        read_conflicts(&path)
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
