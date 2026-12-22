// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut p2p serve`, `connect` and the smoke probe: one coordinator, one
//! peer, and the seed and keypair helpers they share.

use super::*;

/// Run as a coordinator: bind the QUIC server, accept peers, hold the registry.
#[cfg(feature = "p2p")]
pub(in crate::cli) async fn run_p2p_serve(
    addr: String,
    keypair: std::sync::Arc<crate::p2p::crypto::KeyPair>,
) -> Result<()> {
    use crate::p2p::Coordinator;
    use crate::p2p::dispatch::{DefaultDispatchPolicy, DispatchPolicy};
    use crate::p2p::registry::PeerRegistry;
    use crate::p2p::trust::DispatchMatrix;

    let sockaddr: std::net::SocketAddr = addr
        .parse()
        .with_context(|| format!("parse listen addr '{addr}'"))?;
    let reg_path = p2p_cli::default_registry_path()?;
    let registry = PeerRegistry::load(&reg_path).map_err(|e| anyhow!("load registry: {e}"))?;
    let dispatch: std::sync::Arc<dyn DispatchPolicy> =
        std::sync::Arc::new(DefaultDispatchPolicy::new(DispatchMatrix::default()));

    let coordinator = Coordinator::start(sockaddr, keypair.clone(), dispatch, registry)
        .await
        .map_err(|e| anyhow!("start coordinator: {e}"))?;
    let bound = coordinator.local_addr().map_err(|e| anyhow!("{e}"))?;
    let pid = crate::p2p::peer::PeerId::from_pubkey(&keypair.verifying);
    eprintln!("coordinator listening on {bound}");
    eprintln!("peer id   {pid}");
    eprintln!("pubkey    {}", p2p_pubkey_hex(&keypair));
    eprintln!(
        "(peers: `blut p2p connect {} --coordinator-pubkey <pubkey>`)",
        connect_hint(bound)
    );
    eprintln!("Ctrl-C to stop.");

    // Persist the registry on shutdown so newly-handshaked peers survive a restart.
    tokio::signal::ctrl_c().await.ok();
    eprintln!("\nshutting down…");
    {
        let peers = coordinator.peers();
        let g = peers.read().await;
        if let Err(e) = g.save() {
            eprintln!("warning: failed to persist peer registry: {e}");
        }
    }
    coordinator.shutdown_gracefully().await;
    Ok(())
}

/// The address a worker should dial, for the hint a coordinator prints. A
/// wildcard bind (`0.0.0.0` / `::`) is not dialable, so name a placeholder.
#[cfg(feature = "p2p")]
pub(in crate::cli) fn connect_hint(bound: std::net::SocketAddr) -> String {
    if bound.ip().is_unspecified() {
        format!("<this-host>:{}", bound.port())
    } else {
        bound.to_string()
    }
}

/// Turnkey smoke serve (ADR 0067 · T2.3): bind a one-shot QUIC server, accept ONE
/// worker, dispatch `stage` to it over the full data plane, print the
/// content-verified output, then exit. Drives a raw `P2pServer` (not the full
/// `Coordinator`) so `dispatch_to_peer`'s `recv_result` doesn't race the
/// `Coordinator`'s background `handle_peer` reader on the same connection.
#[cfg(feature = "p2p")]
pub(in crate::cli) async fn run_p2p_smoke_serve(
    addr: String,
    keypair: std::sync::Arc<crate::p2p::crypto::KeyPair>,
    reg: &crate::framework::Catalog,
    stage: String,
    input: String,
) -> Result<()> {
    use crate::p2p::registry::PeerRegistry;
    use crate::p2p::transport::P2pServer;

    // Fail fast on a bad stage name BEFORE binding / waiting for a worker — a typo
    // would otherwise hang on accept_peer and then fail cryptically on the worker.
    // (smoke_dispatch_once ships a text SmokeText input, so the built-in `p2p-echo`
    // is the dispatchable target here; a real-workload dispatch CLI is future work.)
    if let Err(e) = reg.resolve_stage(&stage) {
        return Err(anyhow!(
            "{}",
            e.describe("stage", || format!(
                "unknown stage '{stage}': not registered. Use `--smoke-stage p2p-echo` \
                 for the built-in connectivity probe."
            ))
        ));
    }

    let sockaddr: std::net::SocketAddr = addr
        .parse()
        .with_context(|| format!("parse listen addr '{addr}'"))?;
    let reg_path = p2p_cli::default_registry_path()?;
    let peers = PeerRegistry::load(&reg_path).map_err(|e| anyhow!("load registry: {e}"))?;
    let server = std::sync::Arc::new(
        P2pServer::bind(sockaddr, keypair.clone(), peers)
            .await
            .map_err(|e| anyhow!("bind smoke server: {e}"))?,
    );
    let bound = server.local_addr().map_err(|e| anyhow!("{e}"))?;
    eprintln!("smoke coordinator listening on {bound}");
    eprintln!("pubkey    {}", p2p_pubkey_hex(&keypair));
    eprintln!(
        "(on the worker: `blut p2p connect {} --coordinator-pubkey <pubkey>`)",
        connect_hint(bound)
    );
    eprintln!("waiting for ONE worker to connect, then dispatching stage '{stage}'…");

    // A failed handshake (a worker with the wrong pin, a port scanner) is not
    // the worker this smoke run is waiting for: report it and keep waiting.
    let (peer_id, conn) = loop {
        match server.accept_peer().await {
            Ok(accepted) => break accepted,
            Err(e) if server.is_endpoint_closed() => return Err(anyhow!("accept worker: {e}")),
            Err(e) => eprintln!("rejected a connection attempt: {e} — still waiting"),
        }
    };
    eprintln!("worker {peer_id} connected — dispatching…");

    let dispatched = crate::p2p::smoke::smoke_dispatch_once(
        &server, &conn, &keypair, reg, &peer_id, &stage, &input, 60,
    )
    .await;
    let lost = crate::p2p::transport::connection_end_reason(&conn);
    // End the session in order either way, so the worker exits promptly
    // instead of waiting out the idle timeout for a close that never arrives.
    crate::p2p::transport::end_session(&conn, "smoke run finished").await;
    server.shutdown();
    server
        .drain(crate::p2p::transport::CLOSE_DRAIN_TIMEOUT)
        .await;
    let out = dispatched.map_err(|e| match lost {
        Some(reason) => anyhow!("smoke dispatch: {e} (connection {reason})"),
        None => anyhow!("smoke dispatch: {e}"),
    })?;

    println!("✔ stage '{stage}' ran on peer {peer_id}; verified output:");
    println!("{out}");
    Ok(())
}

/// Run as a worker peer: connect to the coordinator and execute dispatched tasks.
#[cfg(feature = "p2p")]
pub(in crate::cli) async fn run_p2p_connect(
    reg: &crate::framework::Catalog,
    coordinator: String,
    coordinator_pubkey_hex: String,
    keypair: crate::p2p::crypto::KeyPair,
) -> Result<()> {
    use crate::p2p::dispatch::DefaultDispatchPolicy;
    use crate::p2p::peer_exec::{CoordinatorKeys, run_peer_loop};
    use crate::p2p::transport::P2pClient;
    use crate::p2p::trust::DispatchMatrix;

    let sockaddr = resolve_coordinator(&coordinator).await?;

    // Decode the coordinator's 64-byte public key (Ed25519 ‖ X25519).
    let pubkey_hex = coordinator_pubkey_hex.trim();
    if pubkey_hex.len() != 128 {
        return Err(anyhow!(
            "--coordinator-pubkey must be 128 hex characters (64 bytes: Ed25519 ‖ X25519, \
             the `pubkey` line of `blut p2p keys show` on the coordinator); got {}",
            pubkey_hex.len()
        ));
    }
    let mut pub64 = [0u8; 64];
    faster_hex::hex_decode(pubkey_hex.as_bytes(), &mut pub64)
        .map_err(|e| anyhow!("invalid --coordinator-pubkey hex: {e}"))?;
    let verifying = ed25519_dalek::VerifyingKey::from_bytes(&pub64[..32].try_into().unwrap())
        .map_err(|e| anyhow!("invalid coordinator Ed25519 key: {e}"))?;
    let x_arr: [u8; 32] = pub64[32..].try_into().unwrap();
    let x25519_pub = x25519_dalek::PublicKey::from(x_arr);
    let coord_keys = CoordinatorKeys {
        verifying,
        x25519_pub,
    };

    let policy = DefaultDispatchPolicy::new(DispatchMatrix::default());
    let work_root = crate::p2p::peer_exec::default_work_root();
    std::fs::create_dir_all(&work_root)
        .with_context(|| format!("create peer work root {}", work_root.display()))?;

    let client = P2pClient::with_coordinator_keys(
        std::sync::Arc::new(clone_keypair(&keypair)),
        verifying.to_bytes(),
        x_arr,
    );
    // The dial can take up to its full timeout before it fails, and printed
    // nothing meanwhile.
    eprintln!("connecting to coordinator {coordinator}…");
    let (conn, my_id) = client
        .connect(sockaddr)
        .await
        .map_err(|e| anyhow!("connect to coordinator: {e}"))?;
    eprintln!("connected to coordinator {coordinator} as peer {my_id}");
    eprintln!("waiting for dispatched tasks (Ctrl-C to stop)…");

    run_peer_loop(&conn, &keypair, &coord_keys, reg, &policy, &work_root)
        .await
        .map_err(|e| anyhow!("peer loop: {e}"))?;
    eprintln!("coordinator ended the session.");
    Ok(())
}

/// Resolve `host:port` (an IP literal or a DNS name) to the address to dial.
#[cfg(feature = "p2p")]
pub(in crate::cli) async fn resolve_coordinator(coordinator: &str) -> Result<std::net::SocketAddr> {
    if let Ok(addr) = coordinator.parse() {
        return Ok(addr);
    }
    let lookup = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        tokio::net::lookup_host(coordinator),
    )
    .await
    .map_err(|_| anyhow!("resolve coordinator '{coordinator}': timed out after 10s"))?
    .with_context(|| {
        format!("coordinator address '{coordinator}' is neither host:port nor ip:port")
    })?;
    let addrs: Vec<_> = lookup.collect();
    addrs
        .iter()
        .find(|a| a.is_ipv4())
        .or_else(|| addrs.first())
        .copied()
        .ok_or_else(|| anyhow!("coordinator '{coordinator}' resolved to no addresses"))
}

/// `KeyPair` doesn't derive Clone (it holds secrets); reconstruct from bytes
/// when we need a second owner (the client pin path takes an Arc).
#[cfg(feature = "p2p")]
pub(in crate::cli) fn clone_keypair(
    kp: &crate::p2p::crypto::KeyPair,
) -> crate::p2p::crypto::KeyPair {
    crate::p2p::crypto::KeyPair::from_bytes(&kp.to_bytes())
}

/// Parse a `--seed` spec `addr@ed25519-pubkey-hex` into its parts (the pubkey
/// pins the peer's TLS identity when dialing, A1).
#[cfg(feature = "p2p")]
pub(in crate::cli) fn parse_seed(spec: &str) -> Result<(std::net::SocketAddr, [u8; 32])> {
    let (addr, hex) = spec
        .split_once('@')
        .ok_or_else(|| anyhow!("seed must be 'addr@pubkey-hex', got '{spec}'"))?;
    let addr: std::net::SocketAddr = addr
        .parse()
        .with_context(|| format!("seed address '{addr}'"))?;
    // Accept the Ed25519 key alone (64 hex) or the whole `pubkey` line of
    // `blut p2p keys show` (128 hex, Ed25519 ‖ X25519); the mesh pins the first.
    let hex = hex.trim();
    if hex.len() != 64 && hex.len() != 128 {
        return Err(anyhow!(
            "seed pubkey must be 64 or 128 hex characters (the `pubkey` line of \
             `blut p2p keys show` on that node); got {}",
            hex.len()
        ));
    }
    let mut pubkey = [0u8; 32];
    faster_hex::hex_decode(&hex.as_bytes()[..64], &mut pubkey)
        .map_err(|e| anyhow!("seed pubkey hex: {e}"))?;
    Ok((addr, pubkey))
}

/// Dispatch one signed connectivity task to `conn` and check the reply: signed
/// by the pinned peer, for this task, carrying the expected content identity.
#[cfg(feature = "p2p")]
pub(super) async fn probe_peer(
    node: &crate::p2p::node::MeshNode,
    conn: &quinn::Connection,
    keypair: &crate::p2p::crypto::KeyPair,
    peer_pubkey: &[u8; 32],
) -> Result<crate::p2p::peer::PeerId> {
    use crate::framework::{ArtifactContentId, ContentHash, InvocationKey};
    let nonce = format!("{:x}", rand::random::<u64>());
    let expected = ArtifactContentId::from_digest(ContentHash::of_bytes(nonce.as_bytes()));
    let me = crate::p2p::peer::PeerId::from_pubkey(&keypair.verifying);
    let mut task = crate::p2p::task::TaskManifest {
        protocol_version: crate::p2p::task::TASK_PROTOCOL_VERSION,
        task_id: format!("probe-{nonce}"),
        coordinator_id: me,
        stage_name: "p2p-echo".into(),
        stage_schema: 1,
        input_content_id: ArtifactContentId::from_digest(ContentHash::of_bytes(b"probe")),
        invocation_key: InvocationKey::from_digest(ContentHash::of_bytes(nonce.as_bytes())),
        args_hash: ContentHash::of_bytes(b"{}"),
        expected_content_id: Some(expected),
        args: serde_json::json!({}),
        resources: crate::p2p::task::ResourceRequest::default(),
        data_class: crate::p2p::trust::DataClass::Public,
        timeout_secs: 30,
        deadline: crate::framework::execution::ExecutionDeadline::from_now(
            None,
            std::time::Duration::from_secs(30),
        ),
        encrypted_input: None,
        signature: keypair.sign(b"placeholder"),
        queue_class: None,
    };
    task.signature = keypair.sign(&task.sign_payload());
    let task_id = task.task_id.clone();
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(60),
        node.dispatch(conn, task),
    )
    .await
    .map_err(|_| anyhow!("no reply within 60s"))?
    .map_err(|e| anyhow!("{e}"))?;
    let verifying = ed25519_dalek::VerifyingKey::from_bytes(peer_pubkey)
        .map_err(|e| anyhow!("seed pubkey: {e}"))?;
    if result.peer_id != crate::p2p::peer::PeerId::from_pubkey(&verifying) {
        return Err(anyhow!(
            "reply came from {}, not the pinned seed",
            result.peer_id
        ));
    }
    verifying
        .verify_strict(&result.sign_payload(), &result.signature)
        .map_err(|e| anyhow!("reply signature does not verify against the seed's key: {e}"))?;
    if result.task_id != task_id || result.content_id != expected {
        return Err(anyhow!("reply is for a different task or output"));
    }
    Ok(result.peer_id)
}

/// A connectivity/smoke worker runner (ADR 0079 A3): returns a signed result
/// echoing the task's expected output hash. Proves the mesh dispatch→execute→
/// result round-trip end-to-end. Production stage execution over the mesh
/// (materialize input → run cookbook stage → seal output) rides the chunked
/// blob transfer (D1.1) + the cookbook registry, wired separately.
#[cfg(feature = "p2p")]
pub(super) struct SmokeRunner {
    pub(super) keypair: std::sync::Arc<crate::p2p::crypto::KeyPair>,
}

#[cfg(feature = "p2p")]
#[async_trait::async_trait]
impl crate::p2p::node::MeshTaskRunner for SmokeRunner {
    async fn run(
        &self,
        task: crate::p2p::task::TaskManifest,
    ) -> std::result::Result<crate::p2p::task::TaskResult, crate::error::TrainError> {
        // Build with a zero signature, then sign (sign_payload never reads the
        // signature field — no wasted signing pass).
        let content_id = task.expected_content_id.ok_or_else(|| {
            crate::error::TrainError::other("smoke runner requires an expected content identity")
        })?;
        let mut result = crate::p2p::task::TaskResult {
            protocol_version: crate::p2p::task::TASK_PROTOCOL_VERSION,
            task_id: task.task_id,
            peer_id: crate::p2p::peer::PeerId::from_pubkey(&self.keypair.verifying),
            content_id,
            encrypted_output: None,
            wall_time_ms: 0,
            signature: ed25519_dalek::Signature::from_bytes(&[0u8; 64]),
        };
        result.signature = self.keypair.sign(&result.sign_payload());
        Ok(result)
    }
}
