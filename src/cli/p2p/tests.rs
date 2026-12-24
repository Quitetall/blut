// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
#[cfg(feature = "p2p")]
async fn mesh_node(
    keypair: std::sync::Arc<crate::p2p::crypto::KeyPair>,
    worker: bool,
    scheduler: bool,
) -> (
    std::sync::Arc<crate::p2p::node::MeshNode>,
    tempfile::TempDir,
) {
    use crate::p2p::node::{MeshNode, MeshTaskRunner, NodeCapabilities};
    // The registry directory lives as long as the caller holds it; it used
    // to be leaked (`mem::forget`) on every run.
    let dir = tempfile::tempdir().unwrap();
    let peers = crate::p2p::registry::PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
    let runner: Option<std::sync::Arc<dyn MeshTaskRunner>> = worker.then(|| {
        std::sync::Arc::new(SmokeRunner {
            keypair: keypair.clone(),
        }) as std::sync::Arc<dyn MeshTaskRunner>
    });
    let node = MeshNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        keypair,
        peers,
        NodeCapabilities { worker, scheduler },
        runner,
        false,
    )
    .await
    .unwrap();
    (node, dir)
}

#[cfg(feature = "p2p")]
#[tokio::test]
async fn probe_verifies_each_seeds_signed_reply() {
    use crate::p2p::crypto::KeyPair;
    let worker_kp = std::sync::Arc::new(KeyPair::generate());
    let (worker, _worker_dir) = mesh_node(worker_kp.clone(), true, false).await;
    let prober_kp = std::sync::Arc::new(KeyPair::generate());
    let (prober, _prober_dir) = mesh_node(prober_kp.clone(), false, true).await;
    let pin = worker_kp.verifying.to_bytes();
    let conn = prober
        .connect_to(worker.local_addr().unwrap(), pin)
        .await
        .unwrap();
    let peer = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        probe_peer(&prober, &conn, &prober_kp, &pin),
    )
    .await
    .expect("probe must not hang")
    .expect("a healthy worker answers the probe");
    assert_eq!(&peer, worker.node_id());

    // A reply checked against another key is refused, not reported ok.
    let other = KeyPair::generate().verifying.to_bytes();
    let err = probe_peer(&prober, &conn, &prober_kp, &other)
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("not the pinned seed"), "{err}");
}

#[test]
fn seed_accepts_the_whole_keys_show_line() {
    let ed = "ab".repeat(32);
    let full = format!("{ed}{}", "cd".repeat(32));
    let (_, k64) = parse_seed(&format!("1.2.3.4:9320@{ed}")).unwrap();
    let (_, k128) = parse_seed(&format!("1.2.3.4:9320@{full}")).unwrap();
    assert_eq!(k64, k128);
    let err = parse_seed("1.2.3.4:9320@abcd").unwrap_err().to_string();
    assert!(err.contains("64 or 128 hex"), "{err}");
}

use super::*;

#[test]
fn coordinator_pubkey_accepts_both_key_forms() {
    let kp = crate::p2p::crypto::KeyPair::generate();
    let full = p2p_pubkey_hex(&kp);
    let a = parse_ed25519_hex("k", &full).unwrap();
    let b = parse_ed25519_hex("k", &full[..64]).unwrap();
    assert_eq!(a, kp.verifying);
    assert_eq!(b, kp.verifying);
    assert!(parse_ed25519_hex("k", "abcd").is_err());
}

/// The pubkey line `blut p2p keys` prints, read back as `blut p2p peers
/// rotate` reads it, is the same key with the same fingerprint.
#[test]
fn the_printed_pubkey_line_reads_back_with_the_printed_fingerprint() {
    let kp = crate::p2p::crypto::KeyPair::generate();
    let peer = peer_from_pubkey_line(
        &p2p_pubkey_hex(&kp),
        crate::p2p::trust::TrustLevel::Anonymous,
    )
    .unwrap();
    assert_eq!(peer.fingerprint(), kp.fingerprint());
    assert_eq!(
        peer.id,
        crate::p2p::peer::PeerId::from_pubkey(&kp.verifying)
    );
    assert_eq!(peer.x25519_pub.as_bytes(), kp.x25519_public.as_bytes());
}

#[test]
fn shared_store_defaults_to_a_directory_and_gates_urls() {
    assert!(open_node_store(Some("/tmp/x")).is_ok());
    let url = open_node_store(Some("ftp://nope"));
    assert!(url.is_err());
}

#[test]
fn connect_hint_never_names_a_wildcard_bind() {
    // The hint used to read `blut p2p connect 0.0.0.0:9320 …`, which no
    // worker can dial.
    assert_eq!(
        connect_hint("0.0.0.0:9320".parse().unwrap()),
        "<this-host>:9320"
    );
    assert_eq!(
        connect_hint("[::]:9320".parse().unwrap()),
        "<this-host>:9320"
    );
    assert_eq!(
        connect_hint("192.0.2.7:9320".parse().unwrap()),
        "192.0.2.7:9320"
    );
}

#[tokio::test]
async fn coordinator_address_accepts_names_and_literals() {
    assert_eq!(
        resolve_coordinator("192.0.2.7:9320").await.unwrap(),
        "192.0.2.7:9320".parse::<std::net::SocketAddr>().unwrap()
    );
    let local = resolve_coordinator("localhost:9320").await.unwrap();
    assert!(local.ip().is_loopback() && local.port() == 9320, "{local}");
    let err = resolve_coordinator("not-an-addr").await.unwrap_err();
    assert!(format!("{err:#}").contains("not-an-addr"), "{err:#}");
}
