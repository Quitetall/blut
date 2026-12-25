// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

use super::*;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use quinn::Endpoint;

use super::client::describe_dial_error;
use super::tls::{
    InsecureVerifier, MeshClientVerifier, PinnedVerifier, ed25519_pubkey_from_spki,
    ed25519_spki_der, identity_cert, x25519_dns_name, x25519_from_dns_names,
};
use crate::error::TrainError;
use crate::p2p::bundle::BlobDir;
use crate::p2p::crypto::KeyPair;
use crate::p2p::peer::PeerId;
use crate::p2p::registry::PeerRegistry;
use rustls::client::danger::ServerCertVerifier as _;

fn test_server_name() -> rustls::pki_types::ServerName<'static> {
    rustls::pki_types::ServerName::try_from("blut-p2p").unwrap()
}

/// Direct regression test for the reported bug: `verify_server_cert`
/// used to do `let _ = (end_entity, self.expected_pubkey); Ok(...)` —
/// i.e. accept ANY cert regardless of the pin. Prove the fixed version
/// accepts a cert whose SPKI matches the pin and rejects one that
/// doesn't, using the exact cert-generation helper (`identity_cert`)
/// that `P2pServer::make_server_config` ships, so this test can't pass
/// by exercising a different (and possibly out-of-sync) encoding than
/// production uses.
#[test]
fn verify_server_cert_matches_pin_accepts_and_mismatch_rejects() {
    let coordinator = KeyPair::generate();
    let (cert_der, _key_der) = identity_cert(&coordinator).unwrap();
    let server_name = test_server_name();
    let now = rustls::pki_types::UnixTime::now();

    let correct_pin = PinnedVerifier {
        expected_pubkey: coordinator.verifying.to_bytes(),
        mismatch: Default::default(),
        advertised_x25519: Default::default(),
    };
    assert!(
        correct_pin
            .verify_server_cert(&cert_der, &[], &server_name, &[], now)
            .is_ok(),
        "a cert whose SPKI matches the pinned coordinator pubkey must be accepted"
    );

    let impostor = KeyPair::generate();
    let wrong_pin = PinnedVerifier {
        expected_pubkey: impostor.verifying.to_bytes(),
        mismatch: Default::default(),
        advertised_x25519: Default::default(),
    };
    let result = wrong_pin.verify_server_cert(&cert_der, &[], &server_name, &[], now);
    assert!(
        result.is_err(),
        "a cert whose SPKI does NOT match the pinned coordinator pubkey must be \
         rejected, not silently accepted like the pre-fix stub did"
    );
    assert!(
        matches!(result.unwrap_err(), rustls::Error::InvalidCertificate(_)),
        "rejection must be a hard `InvalidCertificate` handshake failure, not a \
         warning-and-continue"
    );
}

/// The accept/reject test above proves generate/verify agreement only
/// implicitly (through a successful handshake). Assert it explicitly:
/// the SPKI bytes `ed25519_spki_der` builds for comparison must
/// byte-for-byte equal what `webpki` (the same parser
/// `verify_server_cert` uses) actually extracts from a cert
/// `identity_cert`/rcgen generated for the same key. If a future
/// rustls-webpki or rcgen upgrade ever changes how either side encodes
/// or re-serializes SPKI DER, this fails loudly here instead of as a
/// silent pinning bypass.
#[test]
fn spki_encoding_matches_what_webpki_extracts_from_the_generated_cert() {
    let coordinator = KeyPair::generate();
    let (cert_der, _key_der) = identity_cert(&coordinator).unwrap();

    let cert = webpki::EndEntityCert::try_from(&cert_der).unwrap();
    let extracted_spki = cert.subject_public_key_info().as_ref().to_vec();
    let built_spki = ed25519_spki_der(&coordinator.verifying.to_bytes());

    assert_eq!(
        extracted_spki, built_spki,
        "ed25519_spki_der's output must match what webpki actually extracts \
         from a cert generated for the same key, or PinnedVerifier's exact-byte \
         comparison silently stops matching legitimate coordinators"
    );
}

/// A1 (mutual TLS): the SPKI extraction helper is the exact inverse of the
/// builder, so the key the server binds equals the client's identity key.
#[test]
fn ed25519_pubkey_from_spki_round_trips() {
    let k = KeyPair::generate();
    let pk = k.verifying.to_bytes();
    let spki = ed25519_spki_der(&pk);
    assert_eq!(ed25519_pubkey_from_spki(&spki), Some(pk));
    // Garbage / wrong-length / wrong-prefix ⇒ None, never a partial key.
    assert_eq!(ed25519_pubkey_from_spki(b"too short"), None);
    assert_eq!(ed25519_pubkey_from_spki(&[0u8; 44]), None); // right len, wrong prefix
    let mut mangled = spki.clone();
    mangled.push(0);
    assert_eq!(ed25519_pubkey_from_spki(&mangled), None); // wrong len
}

/// A1: the server-side verifier accepts a real Ed25519 identity cert and
/// refuses a structurally-valid cert whose key isn't Ed25519.
#[test]
fn mesh_client_verifier_requires_ed25519_cert() {
    use rustls::server::danger::ClientCertVerifier as _;
    let peer = KeyPair::generate();
    let (cert_der, _key) = identity_cert(&peer).unwrap();
    let now = rustls::pki_types::UnixTime::now();
    assert!(
        MeshClientVerifier
            .verify_client_cert(&cert_der, &[], now)
            .is_ok(),
        "a well-formed Ed25519 identity cert must be accepted"
    );
    // A non-Ed25519 self-signed cert (RSA/ECDSA) → rejected. Build a P-256
    // cert via rcgen's default (ECDSA) to exercise the non-Ed25519 path.
    let params = rcgen::CertificateParams::new(vec!["blut-p2p".into()]).unwrap();
    let ec_key = rcgen::KeyPair::generate().unwrap(); // ECDSA P-256 by default
    let ec_cert = params.self_signed(&ec_key).unwrap();
    let ec_der = ec_cert.der().clone();
    let res = MeshClientVerifier.verify_client_cert(&ec_der, &[], now);
    assert!(
        matches!(res, Err(rustls::Error::InvalidCertificate(_))),
        "a non-Ed25519 client cert must be a hard InvalidCertificate rejection, got {res:?}"
    );
}

/// `InsecureVerifier` (the no-pin, trust-on-first-use fallback used when
/// `--coordinator-pubkey` is NOT passed) must stay deliberately
/// permissive — this fix must not change behavior on that path.
#[test]
fn insecure_verifier_still_accepts_any_cert() {
    let coordinator = KeyPair::generate();
    let (cert_der, _key_der) = identity_cert(&coordinator).unwrap();
    let server_name = test_server_name();
    let now = rustls::pki_types::UnixTime::now();

    assert!(
        InsecureVerifier
            .verify_server_cert(&cert_der, &[], &server_name, &[], now)
            .is_ok(),
        "InsecureVerifier (no-pin mode) must remain permissive"
    );
}

/// A peer that completes TLS but never sends its handshake message holds
/// a mesh node's handshake slot for up to HANDSHAKE_MESSAGE_TIMEOUT. It
/// must not hold up anyone else: before the fix the node accepted one
/// connection at a time, so every other peer waited (or timed out) behind
/// it.
#[tokio::test]
async fn a_stalled_handshake_does_not_block_other_peers_joining_the_mesh() {
    use crate::p2p::node::{MeshNode, NodeCapabilities};
    let node_kp = std::sync::Arc::new(KeyPair::generate());
    let dir = tempfile::tempdir().unwrap();
    let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
    let node = MeshNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        node_kp.clone(),
        peers,
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
        false,
    )
    .await
    .unwrap();
    let addr = node.local_addr().unwrap();
    let pin = node_kp.verifying.to_bytes();

    // Stalled peer: TLS completes, then silence.
    let staller = KeyPair::generate();
    let cfg = P2pClient::make_client_config(
        &staller,
        Some(pin),
        std::sync::Arc::new(std::sync::Mutex::new(None)),
        std::sync::Arc::new(std::sync::Mutex::new(None)),
    )
    .unwrap();
    #[expect(clippy::disallowed_methods, reason = "a loopback endpoint of the test")]
    let mut endpoint = Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
    endpoint.set_default_client_config(cfg);
    let _stalled = endpoint
        .connect(addr, "blut-p2p")
        .unwrap()
        .await
        .expect("TLS completes");

    // A well-behaved peer joins promptly regardless.
    let client = P2pClient::with_coordinator_pin(std::sync::Arc::new(KeyPair::generate()), pin);
    let started = std::time::Instant::now();
    tokio::time::timeout(Duration::from_secs(5), client.connect(addr))
        .await
        .expect("the second peer is not queued behind the stalled one")
        .expect("connects");
    assert!(started.elapsed() < Duration::from_secs(5));
}

async fn bind_loopback_server() -> (P2pServer, std::sync::Arc<KeyPair>, tempfile::TempDir) {
    let keypair = std::sync::Arc::new(KeyPair::generate());
    let dir = tempfile::tempdir().unwrap();
    let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
    let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let server = P2pServer::bind(addr, keypair.clone(), peers).await.unwrap();
    // The caller holds the directory for the registry's lifetime.
    (server, keypair, dir)
}

/// End-to-end companion to the direct unit test above: exercises the
/// REAL documented flow (`P2pClient::with_coordinator_pin` connecting
/// to a `P2pServer::bind`-ed coordinator over actual QUIC/TLS), proving
/// the fix holds through the full handshake, not just in isolation.
#[tokio::test]
async fn connect_with_correct_pin_succeeds_end_to_end() {
    let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
    let addr = server.local_addr().unwrap();

    // Drain the app-level handshake so `P2pClient::connect` (which waits
    // for a `HandshakeAck` after the TLS handshake completes) doesn't
    // hang waiting for the coordinator side. Hold the accepted
    // `Connection` open (via `conn.closed()`) rather than letting it
    // drop the instant `accept_peer` returns: dropping the last
    // `Connection` handle tears the QUIC connection down immediately,
    // which can race the just-sent `HandshakeAck` bytes still in
    // flight and flake the test with "closed by peer" — unrelated to
    // the cert-pinning behavior under test.
    tokio::spawn(async move {
        if let Ok((_, conn)) = server.accept_peer().await {
            let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, conn.closed()).await;
        }
    });

    let client_keypair = std::sync::Arc::new(KeyPair::generate());
    let client =
        P2pClient::with_coordinator_pin(client_keypair, server_keypair.verifying.to_bytes());

    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
        .await
        .expect("connect() must not hang");
    assert!(
        result.is_ok(),
        "connecting with the CORRECT --coordinator-pubkey must succeed: {:?}",
        result.err()
    );
}

/// The other half: a wrong pin must fail the QUIC/TLS handshake itself
/// (before any application-level exchange), and must fail fast rather
/// than hang — this is what makes the bug exploitable (MITM presents an
/// unrelated cert and the old code accepted it unconditionally).
#[tokio::test]
async fn wrong_sealing_half_of_the_pin_is_refused_before_any_work() {
    // Found on a real WAN run: a --coordinator-pubkey with the right
    // Ed25519 half but a wrong X25519 half connected, ran the task, sealed
    // the result to a key nobody holds, and exited 0.
    let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
    let addr = server.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = server.accept_peer().await;
    });
    let wrong_x25519 = KeyPair::generate().x25519_public.to_bytes();
    let client = P2pClient::with_coordinator_keys(
        std::sync::Arc::new(KeyPair::generate()),
        server_keypair.verifying.to_bytes(),
        wrong_x25519,
    );
    let err = tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
        .await
        .expect("connect() must not hang on a sealing-key mismatch")
        .expect_err("a wrong X25519 half must be refused")
        .to_string();
    assert!(
        err.contains(&faster_hex::hex_string(
            &server_keypair.x25519_public.to_bytes()
        )) && err.contains(&faster_hex::hex_string(&wrong_x25519))
            && err.contains("keys show"),
        "the error must name both sealing keys and the fix: {err}"
    );
}

#[tokio::test]
async fn both_halves_of_the_right_pin_connect() {
    let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
    let addr = server.local_addr().unwrap();
    // Hold the accepted connection open, as in the single-pin test: a
    // dropped handle tears QUIC down under the in-flight HandshakeAck.
    tokio::spawn(async move {
        if let Ok((_, conn)) = server.accept_peer().await {
            let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, conn.closed()).await;
        }
    });
    let client = P2pClient::with_coordinator_keys(
        std::sync::Arc::new(KeyPair::generate()),
        server_keypair.verifying.to_bytes(),
        server_keypair.x25519_public.to_bytes(),
    );
    tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
        .await
        .expect("connect() must not hang")
        .expect("the full, correct pubkey must connect");
}

/// The variable must reach the live connection, not just the config.
// The env lock must span the awaits: both endpoints read the variable while
// they are built. Other holders are synchronous tests on their own threads,
// which only wait; this runtime keeps running, so nothing can deadlock.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn bbr_opt_in_reaches_the_connection() {
    let guard = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // SAFETY: serialized by TEST_ENV_LOCK; removed below.
    unsafe { std::env::set_var(CONGESTION_ENV, "bbr") };
    let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
    let addr = server.local_addr().unwrap();
    tokio::spawn(async move {
        if let Ok((_, conn)) = server.accept_peer().await {
            let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, conn.closed()).await;
        }
    });
    let client = P2pClient::with_coordinator_pin(
        std::sync::Arc::new(KeyPair::generate()),
        server_keypair.verifying.to_bytes(),
    );
    let (conn, _) = client.connect(addr).await.unwrap();
    unsafe { std::env::remove_var(CONGESTION_ENV) };
    drop(guard);
    let state = conn.congestion_state().into_any();
    assert!(
        state.downcast::<quinn::congestion::Bbr>().is_ok(),
        "BLUT_P2P_CONGESTION=bbr must select BBR on the connection"
    );
}

#[test]
fn congestion_env_selects_bbr_and_refuses_typos() {
    let _g = crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    // SAFETY: serialized by TEST_ENV_LOCK; removed below.
    unsafe { std::env::remove_var(CONGESTION_ENV) };
    assert_eq!(congestion_from_env().unwrap(), Congestion::Cubic);
    unsafe { std::env::set_var(CONGESTION_ENV, "BBR") };
    assert_eq!(congestion_from_env().unwrap(), Congestion::Bbr);
    unsafe { std::env::set_var(CONGESTION_ENV, "bbr2") };
    let err = congestion_from_env().unwrap_err().to_string();
    assert!(
        err.contains("BLUT_P2P_CONGESTION") && err.contains("bbr"),
        "{err}"
    );
    unsafe { std::env::remove_var(CONGESTION_ENV) };
}

#[test]
fn x25519_dns_name_round_trips_and_ignores_other_names() {
    let key = KeyPair::generate().x25519_public.to_bytes();
    let name = x25519_dns_name(&key);
    assert!(name.split('.').all(|label| label.len() <= 63), "{name}");
    assert_eq!(
        x25519_from_dns_names(["blut-p2p", name.as_str()].into_iter()),
        Some(key)
    );
    // A cert from before the name existed publishes none.
    assert_eq!(x25519_from_dns_names(["blut-p2p"].into_iter()), None);
    assert_eq!(
        x25519_from_dns_names(["x25519-zz.zz.blut-p2p.invalid"].into_iter()),
        None
    );
}

#[tokio::test]
async fn connect_with_wrong_pin_fails_end_to_end() {
    let (server, _server_keypair, _registry_dir) = bind_loopback_server().await;
    let addr = server.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = server.accept_peer().await;
    });

    let client_keypair = std::sync::Arc::new(KeyPair::generate());
    let wrong_pubkey = KeyPair::generate().verifying.to_bytes();
    let client = P2pClient::with_coordinator_pin(client_keypair, wrong_pubkey);

    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
        .await
        .expect("connect() must not hang even on rejection");
    let err = result
        .expect_err(
            "connecting with the WRONG --coordinator-pubkey must be rejected \
             (regression test for the PinnedVerifier stub that accepted any cert)",
        )
        .to_string();
    // The error must say what is wrong, not surface a bare TLS alert
    // ("invalid peer certificate: ApplicationVerificationFailure").
    assert!(
        err.contains("is not the one you pinned")
            && err.contains(&faster_hex::hex_string(
                &_server_keypair.verifying.to_bytes()
            ))
            && err.contains(&faster_hex::hex_string(&wrong_pubkey)),
        "wrong-pin error must name the presented and the pinned key: {err}"
    );
}

#[test]
fn unanswered_dial_error_names_the_bound_and_udp() {
    let addr: SocketAddr = "192.0.2.1:9320".parse().unwrap();
    let msg = describe_dial_error(addr, &quinn::ConnectionError::TimedOut, None, None);
    assert!(
        msg.contains("no QUIC response from 192.0.2.1:9320 within 30s")
            && msg.contains("UDP port 9320"),
        "{msg}"
    );
}

#[test]
fn every_endpoint_gets_keep_alive_and_explicit_idle_timeout() {
    // Without keep-alive an idle worker was torn down after 30 s even
    // though both ends were up, and a session did not recover from a 20 s
    // partition because nothing was sent between the heal and the idle
    // timeout (PTO backoff). Both configs must carry the shared parameters.
    let cfg = format!("{:?}", transport_config());
    assert!(
        cfg.contains(&format!(
            "keep_alive_interval: Some({KEEP_ALIVE_INTERVAL:?})"
        )),
        "{cfg}"
    );
    assert!(KEEP_ALIVE_INTERVAL * 3 < IDLE_TIMEOUT);
    let kp = KeyPair::generate();
    let server = format!("{:?}", P2pServer::make_server_config(&kp, false).unwrap());
    let client = format!(
        "{:?}",
        P2pClient::make_client_config(&kp, None, Default::default(), Default::default()).unwrap()
    );
    for (side, dbg) in [("server", server), ("client", client)] {
        assert!(
            dbg.contains(&format!(
                "keep_alive_interval: Some({KEEP_ALIVE_INTERVAL:?})"
            )),
            "{side} config lacks keep-alive: {dbg}"
        );
    }
}

/// A UDP relay for tests: forwards between one client and `upstream`, and
/// drops everything while `blackhole` is set (a partition).
async fn spawn_relay(
    upstream: SocketAddr,
    blackhole: Arc<std::sync::atomic::AtomicBool>,
) -> SocketAddr {
    let sock = Arc::new(tokio::net::UdpSocket::bind("127.0.0.1:0").await.unwrap());
    let addr = sock.local_addr().unwrap();
    tokio::spawn(async move {
        let mut client: Option<SocketAddr> = None;
        let mut buf = vec![0u8; 65536];
        while let Ok((n, from)) = sock.recv_from(&mut buf).await {
            if blackhole.load(std::sync::atomic::Ordering::Relaxed) {
                continue;
            }
            let to = if from == upstream {
                match client {
                    Some(c) => c,
                    None => continue,
                }
            } else {
                client = Some(from);
                upstream
            };
            let _ = sock.send_to(&buf[..n], to).await;
        }
    });
    addr
}

/// An abandoned blob transfer is cancelled, not delivered later. Before the
/// fix `send_blob` returned as soon as quinn had BUFFERED a chunk, so a
/// dispatch dropped on its deadline left the data queued: it kept going out
/// for nobody and, under congestion, held the connection's CLOSE frame
/// behind it, so the worker waited out the idle timeout.
#[tokio::test]
async fn abandoned_blob_send_is_reset_not_delivered() {
    let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
    let blackhole = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let relay = spawn_relay(server.local_addr().unwrap(), blackhole.clone()).await;
    let client = P2pClient::with_coordinator_pin(
        Arc::new(KeyPair::generate()),
        server_keypair.verifying.to_bytes(),
    );
    let (accepted, connected) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
        tokio::join!(server.accept_peer(), client.connect(relay))
    })
    .await
    .expect("connect through the relay must not hang");
    let (_peer, receiver) = accepted.unwrap();
    let (sender, _id) = connected.unwrap();

    // Partition, then send a blob small enough to be buffered at once: it
    // cannot be acknowledged, and the sender gives up after a second.
    blackhole.store(true, std::sync::atomic::Ordering::Relaxed);
    let blob = vec![7u8; 64 * 1024];
    let abandoned = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        send_blob(&sender, "t1", BlobDir::Input, &blob),
    )
    .await;
    assert!(
        abandoned.is_err(),
        "send_blob must wait for the peer to acknowledge the chunk, not just buffer it"
    );

    // Heal. The abandoned chunk must arrive as a reset, not as data.
    blackhole.store(false, std::sync::atomic::Ordering::Relaxed);
    let received = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        recv_blob(&receiver, "t1", BlobDir::Input, MAX_BLOB_SIZE),
    )
    .await
    .expect("recv_blob must not hang on a reset transfer");
    assert!(
        received.is_err(),
        "an abandoned transfer must not be delivered after the sender gave up"
    );
}

/// The coordinator ends a session with `Goodbye`; the worker's loop must
/// return promptly and cleanly instead of waiting out the idle timeout.
#[tokio::test]
async fn end_session_lets_the_worker_exit_promptly() {
    let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
    let addr = server.local_addr().unwrap();
    let client_keypair = std::sync::Arc::new(KeyPair::generate());
    let client =
        P2pClient::with_coordinator_pin(client_keypair, server_keypair.verifying.to_bytes());
    let (accepted, connected) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
        tokio::join!(server.accept_peer(), client.connect(addr))
    })
    .await
    .expect("loopback connect must not hang");
    let (_peer, server_conn) = accepted.unwrap();
    let (client_conn, _id) = connected.unwrap();

    let started = std::time::Instant::now();
    let (_, inbound) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
        tokio::join!(
            end_session(&server_conn, "smoke done"),
            P2pClient::recv_inbound(&client_conn)
        )
    })
    .await
    .expect("goodbye must not hang");
    match inbound {
        Ok(PeerInbound::Goodbye(reason)) => assert_eq!(reason, "smoke done"),
        other => panic!("worker must receive Goodbye, got {other:?}"),
    }
    assert!(
        started.elapsed() < CLOSE_DRAIN_TIMEOUT,
        "the goodbye was acknowledged, so end_session must not wait out the drain bound"
    );
    server.drain(CLOSE_DRAIN_TIMEOUT).await;
    assert!(
        matches!(
            server_conn.close_reason(),
            Some(quinn::ConnectionError::LocallyClosed)
        ),
        "the coordinator closed the connection itself"
    );
}

/// A1 end-to-end: a mutual-auth server binds the accepted `PeerId` to the
/// key TLS actually authenticated. The `PeerId` `accept_peer` returns must
/// be the client's identity — proving the handshake `pubkey` was checked
/// against the client cert, not merely trusted as self-asserted.
#[tokio::test]
async fn mutual_auth_binds_peer_id_to_tls_identity() {
    let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
    let addr = server.local_addr().unwrap();

    let accept = tokio::spawn(async move {
        let (peer_id, conn) = server.accept_peer().await?;
        // Hold the connection open briefly so the ack lands (see the
        // correct-pin test's rationale).
        let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, conn.closed()).await;
        Ok::<_, TrainError>(peer_id)
    });

    let client_keypair = std::sync::Arc::new(KeyPair::generate());
    let expected = PeerId::from_pubkey(&client_keypair.verifying);
    let client =
        P2pClient::with_coordinator_pin(client_keypair, server_keypair.verifying.to_bytes());
    let (conn, client_side_id) = tokio::time::timeout(crate::TEST_HANG_GUARD, client.connect(addr))
        .await
        .expect("connect must not hang")
        .expect("mutual-auth connect must succeed");
    // Close the client side so the server task's `conn.closed()` returns.
    // (With keep-alive the session no longer idles out on its own.)
    drop(conn);

    let bound = tokio::time::timeout(crate::TEST_HANG_GUARD, accept)
        .await
        .expect("accept must not hang")
        .unwrap()
        .expect("accept_peer must succeed under mutual auth");
    assert_eq!(
        bound, expected,
        "server bound the TLS-authenticated identity"
    );
    assert_eq!(client_side_id, expected, "client's own view agrees");
}

/// D1.1: the deduped transfer round-trips a multi-chunk blob over a real
/// QUIC bi-stream, and a receiver that ALREADY holds the chunks transfers
/// zero of them (the resend/dedup case) yet still reconstructs the blob.
#[tokio::test]
async fn deduped_blob_transfer_round_trips_and_dedups() {
    use crate::p2p::chunkstore::{ChunkIndex, ChunkStore};
    use crate::p2p::transport::{recv_blob_deduped, send_blob_deduped};

    // A 2.5-chunk blob (ragged final chunk).
    let blob: Vec<u8> = (0..(CHUNK_MAX * 2 + 77)).map(|i| (i % 251) as u8).collect();

    for preseed_all in [false, true] {
        let (server, server_kp, _registry_dir) = bind_loopback_server().await;
        let addr = server.local_addr().unwrap();

        let recv_dir = tempfile::tempdir().unwrap();
        let recv_store = ChunkStore::new(recv_dir.path().to_path_buf());
        if preseed_all {
            // Receiver already has every chunk → the resend transfers none.
            recv_store.put_blob(&blob).unwrap();
        }
        let index = ChunkIndex::of(&blob);
        let expected_missing = if preseed_all { 0 } else { index.len() };

        let client_kp = std::sync::Arc::new(KeyPair::generate());
        let client = P2pClient::with_coordinator_pin(client_kp, server_kp.verifying.to_bytes());
        let send_dir = tempfile::tempdir().unwrap();
        let send_store = ChunkStore::new(send_dir.path().to_path_buf());

        // Establish BOTH connections first (accept + connect must overlap —
        // connect() waits for the ack accept_peer() sends).
        let (accept_r, connect_r) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
            tokio::join!(server.accept_peer(), client.connect(addr))
        })
        .await
        .expect("handshake must not hang");
        let (_peer, server_conn) = accept_r.expect("accept_peer");
        let (client_conn, _id) = connect_r.expect("mutual-auth connect");

        let missing_before = recv_store.missing(&index).unwrap().len();
        // Run both transfer halves concurrently, holding BOTH connections
        // alive through the join — so the completion ack can't race a
        // connection teardown.
        let (send_r, recv_r) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
            tokio::join!(
                send_blob_deduped(&client_conn, &send_store, &blob),
                recv_blob_deduped(&server_conn, &recv_store, u64::MAX),
            )
        })
        .await
        .expect("transfer must not hang");

        send_r.expect("send_blob_deduped");
        let got = recv_r.expect("recv_blob_deduped");
        assert_eq!(
            got, blob,
            "reassembled blob matches (preseed={preseed_all})"
        );
        assert_eq!(
            missing_before, expected_missing,
            "dedup: preseeded receiver needs 0 chunks (preseed={preseed_all})"
        );
    }
}

/// Peer text is checked where it enters (`p2p::peer_text`): a handshake
/// whose GPU model carries an ANSI escape, or a forged log line, is
/// refused, and the peer is not registered; a plain one is accepted.
#[tokio::test]
async fn a_handshake_with_a_control_character_in_its_text_is_refused() {
    use crate::p2p::peer::PeerCapabilities;
    let (server, server_keypair, _registry_dir) = bind_loopback_server().await;
    let addr = server.local_addr().unwrap();
    for model in ["RTX\u{1b}[2J", "RTX\nINFO forged line"] {
        let client_keypair = std::sync::Arc::new(KeyPair::generate());
        let client = P2pClient::with_coordinator_pin(
            client_keypair.clone(),
            server_keypair.verifying.to_bytes(),
        )
        .with_capabilities(PeerCapabilities {
            gpu_model: Some(model.into()),
            ..PeerCapabilities::default()
        });
        let (accepted, connected) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
            tokio::join!(server.accept_peer(), client.connect(addr))
        })
        .await
        .expect("a refused handshake must not hang");
        let refused = accepted.expect_err("the handshake must be refused");
        assert!(
            refused.to_string().contains("GPU model is refused"),
            "{refused}"
        );
        assert!(connected.is_err(), "the client must not be connected");
        let id = PeerId::from_pubkey(&client_keypair.verifying);
        assert!(
            server.peers.read().await.get(&id).is_none(),
            "a refused peer is not registered"
        );
    }
    let client = P2pClient::with_coordinator_pin(
        std::sync::Arc::new(KeyPair::generate()),
        server_keypair.verifying.to_bytes(),
    )
    .with_capabilities(PeerCapabilities {
        gpu_model: Some("NVIDIA RTX 4090".into()),
        ..PeerCapabilities::default()
    });
    let (accepted, connected) = tokio::time::timeout(crate::TEST_HANG_GUARD, async {
        tokio::join!(server.accept_peer(), client.connect(addr))
    })
    .await
    .expect("handshake must not hang");
    accepted.expect("a plain GPU model is accepted");
    connected.expect("connect");
}
