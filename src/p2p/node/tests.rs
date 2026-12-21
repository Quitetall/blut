// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

use super::*;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;

use crate::error::TrainError;
use crate::framework::artifact::ContentHash;
use crate::p2p::crypto::KeyPair;
use crate::p2p::peer::PeerId;
use crate::p2p::registry::PeerRegistry;
use crate::p2p::task::{ResourceRequest, TaskManifest, TaskResult};
use crate::p2p::trust::{DataClass, TrustLevel};

/// A trivial worker: echoes the task's expected output hash back in a
/// signed result. Enough to prove the node topology + dispatch path.
struct EchoRunner {
    keypair: Arc<KeyPair>,
}

#[async_trait]
impl MeshTaskRunner for EchoRunner {
    async fn run(&self, task: TaskManifest) -> Result<TaskResult, TrainError> {
        let content_id = task
            .expected_content_id
            .ok_or_else(|| TrainError::other("echo runner requires expected content identity"))?;
        let mut result = TaskResult {
            protocol_version: crate::p2p::task::TASK_PROTOCOL_VERSION,
            task_id: task.task_id,
            peer_id: PeerId::from_pubkey(&self.keypair.verifying),
            content_id,
            encrypted_output: None,
            wall_time_ms: 1,
            signature: self.keypair.sign(b"placeholder"),
        };
        result.signature = self.keypair.sign(&result.sign_payload());
        Ok(result)
    }
}

async fn spawn_node(
    caps: NodeCapabilities,
    runner: Option<Arc<dyn MeshTaskRunner>>,
) -> (Arc<MeshNode>, Arc<KeyPair>, tempfile::TempDir) {
    let keypair = Arc::new(KeyPair::generate());
    let dir = tempfile::tempdir().unwrap();
    let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
    let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let node = MeshNode::bind(addr, keypair.clone(), peers, caps, runner, false)
        .await
        .unwrap();
    (node, keypair, dir)
}

fn echo_task(from: &PeerId, signer: &KeyPair) -> TaskManifest {
    let mut task = TaskManifest {
        protocol_version: crate::p2p::task::TASK_PROTOCOL_VERSION,
        task_id: "echo-1".into(),
        coordinator_id: from.clone(),
        stage_name: "p2p-echo".into(),
        stage_schema: 1,
        input_content_id: crate::framework::ArtifactContentId::from_digest(ContentHash::of_bytes(
            b"in",
        )),
        invocation_key: crate::framework::InvocationKey::from_digest(ContentHash::of_bytes(
            b"echo-invocation",
        )),
        args_hash: ContentHash::of_bytes(b"args"),
        expected_content_id: Some(crate::framework::ArtifactContentId::from_digest(
            ContentHash::of_bytes(b"out"),
        )),
        args: serde_json::json!({}),
        resources: ResourceRequest::default(),
        data_class: DataClass::Public,
        timeout_secs: 30,
        deadline: crate::framework::execution::ExecutionDeadline::from_now(
            None,
            std::time::Duration::from_secs(30),
        ),
        encrypted_input: None,
        signature: signer.sign(b"placeholder"),
        queue_class: None,
    };
    task.signature = signer.sign(&task.sign_payload());
    task
}

/// The T4.4 gate (loopback slice): a WORKER-ONLY node runs a task
/// dispatched by a SCHEDULER-ONLY node — any-to-any over the mesh.
#[tokio::test]
async fn scheduler_dispatches_to_worker_only_node() {
    // Worker-only node C.
    let c_keypair = Arc::new(KeyPair::generate());
    let (c, c_id, _c_dir) = {
        let runner: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
            keypair: c_keypair.clone(),
        });
        // Rebind with the shared keypair so the runner's signature matches
        // the node identity.
        let dir = tempfile::tempdir().unwrap();
        let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
        let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let node = MeshNode::bind(
            addr,
            c_keypair.clone(),
            peers,
            NodeCapabilities {
                worker: true,
                scheduler: false,
            },
            Some(runner),
            false,
        )
        .await
        .unwrap();
        let id = node.node_id().clone();
        (node, id, dir)
    };

    // Scheduler-only node A.
    let (a, _a_kp, _dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;

    // A dials C and dispatches the echo task.
    let conn = a
        .connect_to(c.local_addr().unwrap(), c_keypair.verifying.to_bytes())
        .await
        .expect("A connects to C");
    let task = echo_task(a.node_id(), &_a_kp);
    let expected_out = task.expected_content_id.unwrap();
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, a.dispatch(&conn, task))
        .await
        .expect("dispatch must not hang")
        .expect("worker executes the dispatched task");

    assert_eq!(result.content_id, expected_out, "worker echoed the output");
    assert_eq!(result.peer_id, c_id, "result came from worker C");
    // The result is signed by C — verify it.
    assert!(
        crate::p2p::crypto::verify(
            &c_keypair.verifying,
            &result.sign_payload(),
            &result.signature
        ),
        "worker's result signature verifies"
    );
}

/// A scheduler-only node refuses a Task (no worker capability) with a clean
/// error, not a panic or hang.
#[tokio::test]
async fn worker_capability_gates_task_execution() {
    let (server, server_kp, _dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let (client, client_kp, _dir) = spawn_node(NodeCapabilities::default(), {
        let r: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
            keypair: Arc::new(KeyPair::generate()),
        });
        Some(r)
    })
    .await;

    let conn = client
        .connect_to(server.local_addr().unwrap(), server_kp.verifying.to_bytes())
        .await
        .unwrap();
    let task = echo_task(client.node_id(), &client_kp);
    let err = tokio::time::timeout(crate::TEST_HANG_GUARD, client.dispatch(&conn, task))
        .await
        .expect("must not hang")
        .expect_err("scheduler-only server has no worker capability");
    assert!(
        format!("{err}").contains("worker capability"),
        "clean capability error, got: {err}"
    );
}

/// A6: after serving a scheduler's task, the WORKER scores that scheduler
/// (mutual, local-only). C starts A at the 0.5 prior; a served task nudges
/// it up.
#[tokio::test]
async fn worker_scores_scheduler_after_serving() {
    let c_keypair = Arc::new(KeyPair::generate());
    let dir = tempfile::tempdir().unwrap();
    let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
    let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    let runner: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
        keypair: c_keypair.clone(),
    });
    let c = MeshNode::bind(
        addr,
        c_keypair.clone(),
        peers,
        NodeCapabilities {
            worker: true,
            scheduler: false,
        },
        Some(runner),
        false,
    )
    .await
    .unwrap();

    let (a, a_kp, _dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let a_id = a.node_id().clone();

    let conn = a
        .connect_to(c.local_addr().unwrap(), c_keypair.verifying.to_bytes())
        .await
        .unwrap();
    tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        a.dispatch(&conn, echo_task(&a_id, &a_kp)),
    )
    .await
    .expect("no hang")
    .expect("served");

    // Give C's serve loop a moment to record the outcome after replying.
    let mut rep = None;
    for _ in 0..50 {
        rep = c.peer_reputation(&a_id).await;
        if rep.is_some_and(|r| r > 0.5) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(
        rep.is_some_and(|r| r > 0.5),
        "worker C should have scored scheduler A up from the 0.5 prior, got {rep:?}"
    );
}

/// A5: a node verifies a gossiped peer exchange from a KNOWN sender and
/// learns the advertised addresses; a forged/unknown-sender exchange is
/// rejected and teaches nothing.
#[tokio::test]
async fn gossip_learns_addresses_from_known_sender_only() {
    use crate::p2p::gossip::{PeerExchange, PeerRecord};

    let (server, server_kp, _dir) = spawn_node(NodeCapabilities::default(), {
        let r: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
            keypair: Arc::new(KeyPair::generate()),
        });
        Some(r)
    })
    .await;
    // Client A dials the server, so the server registers A (mutual TLS) and
    // can therefore verify A's gossip.
    let (client, client_kp, _dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let conn = client
        .connect_to(server.local_addr().unwrap(), server_kp.verifying.to_bytes())
        .await
        .unwrap();

    // A advertises a (fabricated) peer's address.
    let advertised_kp = KeyPair::generate();
    let advertised_id = PeerId::from_pubkey(&advertised_kp.verifying);
    let record = PeerRecord {
        pubkey: advertised_kp.verifying,
        addr: "203.0.113.7:9100".parse().unwrap(),
    };
    let now = jiff::Timestamp::now().as_second();
    let ex = PeerExchange::create(&client_kp, now, vec![record]);
    client
        .send_gossip(&conn, ex)
        .await
        .expect("valid gossip accepted");
    assert_eq!(
        server.learned_addr(&advertised_id).await,
        Some("203.0.113.7:9100".parse().unwrap()),
        "server learned the gossiped address"
    );

    // A forged exchange (signed by A but CLAIMING to be from a stranger)
    // is rejected — the server verifies `from` against its registry.
    let stranger = KeyPair::generate();
    let mut forged = PeerExchange::create(&client_kp, now, vec![]);
    forged.from = PeerId::from_pubkey(&stranger.verifying); // lie about origin
    let err = client.send_gossip(&conn, forged).await.unwrap_err();
    assert!(
        format!("{err}").contains("claims to be from"),
        "forged-origin gossip rejected, got: {err}"
    );
}

/// D5: a worker forwards a lifecycle event to an initiator over the mesh;
/// the initiator ingests it (host-tagged) into its status hub → its
/// status.jsonl carries the worker's event.
#[tokio::test]
async fn worker_forwards_status_to_initiator() {
    use crate::framework::artifact::ContentHash;
    use crate::framework::status::{StageEvent, StatusHub, spawn_status_writer};

    // Initiator node with a status hub + writer.
    let (initiator, initiator_kp, _dir) = spawn_node(NodeCapabilities::default(), {
        let r: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
            keypair: Arc::new(KeyPair::generate()),
        });
        Some(r)
    })
    .await;
    let (hub, lifecycle_rx) = StatusHub::new();
    let hub = hub.with_host("initiator");
    let td = tempfile::tempdir().unwrap();
    let writer = spawn_status_writer(&hub, lifecycle_rx, td.path()).unwrap();
    initiator.set_status_hub(hub.clone());

    // Worker dials the initiator and forwards a lifecycle event.
    let (worker, _wkp, _dir) = spawn_node(
        NodeCapabilities {
            worker: true,
            scheduler: false,
        },
        {
            let r: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
                keypair: Arc::new(KeyPair::generate()),
            });
            Some(r)
        },
    )
    .await;
    let worker_host = worker.node_id().short();
    let conn = worker
        .connect_to(
            initiator.local_addr().unwrap(),
            initiator_kp.verifying.to_bytes(),
        )
        .await
        .unwrap();
    worker
        .forward_status(
            &conn,
            StageEvent::StageEnd {
                node_idx: 3,
                stage_name: "worker-stage".into(),
                content_id: Some(crate::framework::ArtifactContentId::from_digest(
                    ContentHash::of_bytes(b"o"),
                )),
                legacy_output_hash: None,
                elapsed: std::time::Duration::from_millis(2),
            },
        )
        .await
        .expect("forward_status");

    // Flush the writer (drop the hub) and read the initiator's status.jsonl.
    drop(hub);
    let _ = tokio::time::timeout(crate::TEST_HANG_GUARD, writer).await;
    let body = std::fs::read_to_string(td.path().join("status.jsonl")).unwrap();
    assert!(
        body.contains(&format!("\"host\":\"{worker_host}\"")) && body.contains("worker-stage"),
        "initiator status.jsonl carries the worker's host-tagged event: {body}"
    );
}

#[tokio::test]
async fn ping_pong_over_node() {
    let (server, server_kp, _dir) = spawn_node(NodeCapabilities::default(), {
        let r: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
            keypair: Arc::new(KeyPair::generate()),
        });
        Some(r)
    })
    .await;
    let (client, _kp, _dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let conn = client
        .connect_to(server.local_addr().unwrap(), server_kp.verifying.to_bytes())
        .await
        .unwrap();
    tokio::time::timeout(crate::TEST_HANG_GUARD, client.ping(&conn, 7))
        .await
        .expect("ping must not hang")
        .expect("pong");
}

#[tokio::test]
async fn worker_without_runner_is_rejected() {
    let keypair = Arc::new(KeyPair::generate());
    let dir = tempfile::tempdir().unwrap();
    let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
    let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
    match MeshNode::bind(
        addr,
        keypair,
        peers,
        NodeCapabilities::default(),
        None,
        false,
    )
    .await
    {
        Err(e) => assert!(
            format!("{e}").contains("requires a MeshTaskRunner"),
            "wrong error: {e}"
        ),
        Ok(_) => panic!("worker node without a runner must be refused"),
    }
}

// ── gossip (A5) ──────────────────────────────────────────────────────────

use crate::p2p::gossip::{MAX_RECORDS_PER_EXCHANGE, PeerExchange, PeerRecord};

/// A full node whose echo runner signs with the node's own key, with gossip
/// running on a short interval.
async fn gossip_node(max_peers: usize) -> (Arc<MeshNode>, Arc<KeyPair>, tempfile::TempDir) {
    let kp = Arc::new(KeyPair::generate());
    let dir = tempfile::tempdir().unwrap();
    let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
    let runner: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
        keypair: kp.clone(),
    });
    let node = MeshNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        kp.clone(),
        peers,
        NodeCapabilities::default(),
        Some(runner),
        false,
    )
    .await
    .unwrap();
    let cfg = GossipConfig::default()
        .with_interval(Duration::from_millis(300))
        .with_max_peers(max_peers)
        .with_dial_timeout(Duration::from_secs(3))
        .with_backoff(Duration::from_millis(200), Duration::from_secs(2));
    assert!(node.start_gossip(cfg.clone()));
    assert!(!node.start_gossip(cfg), "second start is a no-op");
    (node, kp, dir)
}

async fn wait_until<F, Fut>(what: &str, mut cond: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if cond().await {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("timed out waiting for: {what}");
}

fn rec(kp: &KeyPair, addr: &str) -> PeerRecord {
    PeerRecord {
        pubkey: kp.verifying,
        addr: addr.parse().unwrap(),
    }
}

fn now() -> i64 {
    jiff::Timestamp::now().as_second()
}

/// Plain (no-gossip) receiver S and a dialer A connected to it.
async fn receiver_and_sender() -> (
    Arc<MeshNode>,
    Arc<KeyPair>,
    Arc<MeshNode>,
    Arc<KeyPair>,
    quinn::Connection,
) {
    let (s, s_kp, _dir) = spawn_node(NodeCapabilities::default(), {
        let r: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
            keypair: Arc::new(KeyPair::generate()),
        });
        Some(r)
    })
    .await;
    let (a, a_kp, _dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let conn = a
        .connect_to(s.local_addr().unwrap(), s_kp.verifying.to_bytes())
        .await
        .unwrap();
    (s, s_kp, a, a_kp, conn)
}

/// The headline: D seeds only A, learns B and C from A's signed exchange,
/// dials them (pinning the advertised keys), and can dispatch to C.
///
/// B and C dial nobody but their seed (`max_peers` 1), so every connection
/// between D and them is D's own dial. They used to gossip at 32 too: B
/// then also learned D from A's next exchange and dialed it, and when B's
/// dial reached D first, D's accept path registered B as `Anonymous`, as
/// it does every inbound peer. The `None` check below then failed whenever
/// that race went B's way (about one run in four with 24 of these
/// scenarios run at once), which a loaded host made likely.
#[tokio::test]
async fn gossip_lets_a_node_seeded_with_one_peer_reach_the_rest() {
    let (a, a_kp, _dir) = gossip_node(32).await;
    let (b, _, _dir) = gossip_node(1).await;
    let (c, c_kp, _dir) = gossip_node(1).await;
    let (d, d_kp, _dir) = gossip_node(32).await;
    let a_addr = a.local_addr().unwrap();
    let a_key = a_kp.verifying.to_bytes();
    for n in [&b, &c, &d] {
        n.add_seed(a_addr, a_key).await.unwrap();
        n.connect_to(a_addr, a_key).await.unwrap();
    }
    let (b_id, c_id) = (b.node_id().clone(), c.node_id().clone());
    wait_until("D connects to B and C", || {
        let d = d.clone();
        let (b_id, c_id) = (b_id.clone(), c_id.clone());
        async move {
            let up = d.connected_peers().await;
            up.contains(&b_id) && up.contains(&c_id)
        }
    })
    .await;
    let view = d.mesh_view().await;
    let c_row = view.iter().find(|p| p.id == c_id).unwrap();
    assert!(c_row.connected);
    assert_eq!(c_row.addr, Some(c.local_addr().unwrap()));
    // Gossip never wrote D's registry: learned peers carry no trust.
    assert_eq!(d.peer_trust(&b_id).await, None);
    assert_eq!(d.peer_trust(&c_id).await, None);
    // The side that ACCEPTS a connection registers the dialer, as
    // Anonymous: B's registry holds D because D dialed B.
    assert_eq!(b.peer_trust(d.node_id()).await, Some(TrustLevel::Anonymous));
    // And D can dispatch to C over the learned connection.
    let conn = d.connection_to(&c_id).await.unwrap();
    let result = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        d.dispatch(&conn, echo_task(d.node_id(), &d_kp)),
    )
    .await
    .expect("no hang")
    .expect("C runs D's task");
    assert_eq!(result.peer_id, c_id);
    assert!(crate::p2p::crypto::verify(
        &c_kp.verifying,
        &result.sign_payload(),
        &result.signature
    ));
}

/// `max_peers` bounds what a node DIALS. B and C don't gossip (so they
/// never dial D themselves); A reaches them, so A advertises them; D learns
/// both but, at max_peers = 1, dials neither.
#[tokio::test]
async fn gossip_respects_max_peers() {
    let (a, a_kp, _dir) = gossip_node(32).await;
    let quiet = || async {
        spawn_node(NodeCapabilities::default(), {
            let r: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
                keypair: Arc::new(KeyPair::generate()),
            });
            Some(r)
        })
        .await
    };
    let (b, b_kp, _dir) = quiet().await;
    let (c, c_kp, _dir) = quiet().await;
    a.connect_to(b.local_addr().unwrap(), b_kp.verifying.to_bytes())
        .await
        .unwrap();
    a.connect_to(c.local_addr().unwrap(), c_kp.verifying.to_bytes())
        .await
        .unwrap();
    let (d, _, _dir) = gossip_node(1).await;
    let a_addr = a.local_addr().unwrap();
    let a_key = a_kp.verifying.to_bytes();
    d.add_seed(a_addr, a_key).await.unwrap();
    d.connect_to(a_addr, a_key).await.unwrap();
    let (b_id, c_id) = (b.node_id().clone(), c.node_id().clone());
    wait_until("D learns B and C", || {
        let d = d.clone();
        let (b_id, c_id) = (b_id.clone(), c_id.clone());
        async move {
            d.learned_addr(&b_id).await.is_some() && d.learned_addr(&c_id).await.is_some()
        }
    })
    .await;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let up = d.connected_peers().await;
    assert_eq!(up.len(), 1, "D dialed beyond max_peers: {up:?}");
}

/// An exchange signed by another (real) peer and relayed over A's
/// connection is refused: `from` must be the connection's TLS identity.
#[tokio::test]
async fn gossip_claiming_another_identity_is_rejected() {
    let (s, _s_kp, a, _a_kp, conn) = receiver_and_sender().await;
    let b_kp = KeyPair::generate();
    let x = KeyPair::generate();
    // Validly signed by B, but sent by A.
    let relayed = PeerExchange::create(&b_kp, now(), vec![rec(&x, "127.0.0.1:4001")]);
    let err = a.send_gossip(&conn, relayed).await.unwrap_err();
    assert!(format!("{err}").contains("claims to be from"), "{err}");
    assert_eq!(
        s.learned_addr(&PeerId::from_pubkey(&x.verifying)).await,
        None
    );
}

#[tokio::test]
async fn gossip_with_a_bad_or_missing_signature_is_rejected() {
    let (s, _s_kp, a, a_kp, conn) = receiver_and_sender().await;
    let x = KeyPair::generate();
    let x_id = PeerId::from_pubkey(&x.verifying);
    // Tampered after signing.
    let mut tampered = PeerExchange::create(&a_kp, now(), vec![rec(&x, "127.0.0.1:4001")]);
    tampered.records[0].addr = "127.0.0.1:4002".parse().unwrap();
    let err = a.send_gossip(&conn, tampered).await.unwrap_err();
    assert!(format!("{err}").contains("signature"), "{err}");
    // "Unsigned": an all-zero signature.
    let mut unsigned = PeerExchange::create(&a_kp, now(), vec![rec(&x, "127.0.0.1:4001")]);
    unsigned.signature = ed25519_dalek::Signature::from_bytes(&[0u8; 64]);
    let err = a.send_gossip(&conn, unsigned).await.unwrap_err();
    assert!(format!("{err}").contains("signature"), "{err}");
    assert_eq!(s.learned_addr(&x_id).await, None);
}

#[tokio::test]
async fn oversized_stale_and_replayed_exchanges_are_rejected() {
    let (s, _s_kp, a, a_kp, conn) = receiver_and_sender().await;
    let big: Vec<_> = (0..MAX_RECORDS_PER_EXCHANGE + 1)
        .map(|_| rec(&KeyPair::generate(), "127.0.0.1:4001"))
        .collect();
    let err = a
        .send_gossip(&conn, PeerExchange::create(&a_kp, now(), big))
        .await
        .unwrap_err();
    assert!(format!("{err}").contains("record limit"), "{err}");

    let stale = PeerExchange::create(&a_kp, now() - 2 * 24 * 3600, vec![]);
    let err = a.send_gossip(&conn, stale).await.unwrap_err();
    assert!(format!("{err}").contains("stale"), "{err}");

    // A newer exchange is accepted, then an older (captured) one is not.
    let older = PeerExchange::create(&a_kp, now() - 60, vec![]);
    let newer = PeerExchange::create(&a_kp, now(), vec![]);
    a.send_gossip(&conn, newer).await.expect("fresh exchange");
    let err = a.send_gossip(&conn, older).await.unwrap_err();
    assert!(format!("{err}").contains("older"), "{err}");
    assert!(
        s.mesh_view().await.iter().all(|p| p.addr.is_none()),
        "nothing was learned"
    );
}

#[tokio::test]
async fn a_flood_of_exchanges_is_rate_limited() {
    let (_s, _s_kp, a, a_kp, conn) = receiver_and_sender().await;
    let mut limited = 0;
    for _ in 0..20 {
        if let Err(e) = a
            .send_gossip(&conn, PeerExchange::create(&a_kp, now(), vec![]))
            .await
        {
            assert!(format!("{e}").contains("rate limited"), "{e}");
            limited += 1;
        }
    }
    assert!(limited >= 10, "only {limited} of 20 were rate limited");
}

/// A wildcard address means "my port, at the IP you see me on" — and only
/// in the sender's own record. A record naming the receiver itself is
/// ignored (no self-dial).
#[tokio::test]
async fn wildcard_only_resolves_in_the_senders_own_record() {
    let (s, s_kp, a, a_kp, conn) = receiver_and_sender().await;
    let x = KeyPair::generate();
    let ex = PeerExchange::create(
        &a_kp,
        now(),
        vec![
            rec(&a_kp, "0.0.0.0:4500"),
            rec(&x, "0.0.0.0:4600"),
            rec(&s_kp, "127.0.0.1:1"),
        ],
    );
    a.send_gossip(&conn, ex).await.unwrap();
    assert_eq!(
        s.learned_addr(a.node_id()).await,
        Some("127.0.0.1:4500".parse().unwrap()),
        "the sender's wildcard took the observed IP"
    );
    assert_eq!(
        s.learned_addr(&PeerId::from_pubkey(&x.verifying)).await,
        None,
        "a third party's wildcard is dropped"
    );
    assert_eq!(s.learned_addr(s.node_id()).await, None, "no self entry");
}

/// A third party cannot redirect a peer this node has reached itself, and
/// gossip does not touch the trust of a registered peer.
#[tokio::test]
async fn gossip_cannot_move_a_confirmed_peer_or_change_trust() {
    let (s, _s_kp, a, a_kp, conn) = receiver_and_sender().await;
    // S dials Y itself → confirmed.
    let (y, y_kp, _dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let y_addr = y.local_addr().unwrap();
    s.connect_to(y_addr, y_kp.verifying.to_bytes())
        .await
        .unwrap();
    let trust_before = s.peer_trust(a.node_id()).await;
    assert_eq!(trust_before, Some(TrustLevel::Anonymous));
    let ex = PeerExchange::create(&a_kp, now(), vec![rec(&y_kp, "127.0.0.1:9")]);
    a.send_gossip(&conn, ex).await.unwrap();
    assert_eq!(s.learned_addr(y.node_id()).await, Some(y_addr));
    assert_eq!(s.peer_trust(a.node_id()).await, trust_before);
    assert_eq!(s.peer_trust(y.node_id()).await, None);
}

/// A record pairing a key with the address of a node that holds a
/// DIFFERENT key: the dial pins the advertised key, fails, and backs off.
#[tokio::test]
async fn a_learned_peer_whose_key_does_not_answer_is_not_connected() {
    let (s, _, _dir) = gossip_node(32).await;
    let (a, a_kp, _dir) = gossip_node(32).await;
    let (y, _, _dir) = gossip_node(32).await; // listens, but under its own key
    let impostor = KeyPair::generate();
    let impostor_id = PeerId::from_pubkey(&impostor.verifying);
    let conn = a
        .connect_to(s.local_addr().unwrap(), s.keypair.verifying.to_bytes())
        .await
        .unwrap();
    let ex = PeerExchange::create(
        &a_kp,
        now(),
        vec![rec(&impostor, &y.local_addr().unwrap().to_string())],
    );
    a.send_gossip(&conn, ex).await.unwrap();
    wait_until("S tries the impostor and fails", || {
        let s = s.clone();
        let id = impostor_id.clone();
        async move {
            s.mesh_view()
                .await
                .iter()
                .any(|p| p.id == id && p.failures > 0)
        }
    })
    .await;
    assert!(!s.connected_peers().await.contains(&impostor_id));
    assert!(!s.connected_peers().await.contains(y.node_id()));
}

#[test]
fn backoff_doubles_and_caps() {
    let cfg = GossipConfig::default().with_backoff(Duration::from_secs(5), Duration::from_secs(60));
    assert_eq!(cfg.backoff(0), Duration::ZERO);
    assert_eq!(cfg.backoff(1), Duration::from_secs(5));
    assert_eq!(cfg.backoff(2), Duration::from_secs(10));
    assert_eq!(cfg.backoff(4), Duration::from_secs(40));
    assert_eq!(cfg.backoff(5), Duration::from_secs(60));
    assert_eq!(cfg.backoff(200), Duration::from_secs(60));
}

#[tokio::test]
async fn a_node_refuses_to_seed_or_dial_itself() {
    let (n, kp, _dir) = gossip_node(32).await;
    let addr = n.local_addr().unwrap();
    assert!(n.add_seed(addr, kp.verifying.to_bytes()).await.is_err());
    assert!(n.connect_to(addr, kp.verifying.to_bytes()).await.is_err());
}

/// A malformed frame fails its stream, not the connection: the peer can
/// keep using the connection afterwards.
#[tokio::test]
async fn a_bad_frame_does_not_end_the_connection() {
    let (_s, _s_kp, a, _a_kp, conn) = receiver_and_sender().await;
    let (mut send, mut recv) = conn.open_bi().await.unwrap();
    send.write_all(&[
        crate::p2p::mesh_wire::PROTOCOL_VERSION,
        3,
        0,
        0,
        0,
        b'x',
        b'y',
        b'z',
    ])
    .await
    .unwrap();
    send.finish().unwrap();
    let reply = crate::p2p::mesh_wire::read_frame(&mut recv).await.unwrap();
    assert_eq!(reply.kind(), "Error");
    tokio::time::timeout(crate::TEST_HANG_GUARD, a.ping(&conn, 11))
        .await
        .unwrap()
        .expect("connection still served");
}

/// An advert source that tells everything about a made-up host, and
/// takes `client` for this machine's own cluster client.
struct FullAdvert {
    client: Option<PeerId>,
}

impl AdvertSource for FullAdvert {
    fn advert(&self) -> crate::p2p::cluster::NodeAdvert {
        crate::p2p::cluster::NodeAdvert {
            node: "node-secret".into(),
            host: "secret-host".into(),
            code: "code-secret".into(),
            worker: true,
            capacity: crate::p2p::cluster::NodeCapacity::new(8, 1 << 34, 1, 2),
            profiles: vec!["present".into(), "away".into()],
            profile: Some("present".into()),
            speed: Some(1.5),
            ..Default::default()
        }
    }

    fn is_local_client(&self, peer: &PeerId) -> bool {
        self.client.as_ref() == Some(peer)
    }
}

/// S advertises and is connected to a third node Y; A is connected to S.
async fn advertiser(
    client: Option<PeerId>,
) -> (
    Arc<MeshNode>,
    Arc<KeyPair>,
    Arc<MeshNode>,
    quinn::Connection,
    Arc<MeshNode>,
) {
    let (s, s_kp, a, _a_kp, conn) = receiver_and_sender().await;
    s.set_advert_source(Arc::new(FullAdvert { client }));
    let (y, y_kp, _dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    s.connect_to(y.local_addr().unwrap(), y_kp.verifying.to_bytes())
        .await
        .unwrap();
    (s, s_kp, a, conn, y)
}

fn assert_withheld(advert: &crate::p2p::cluster::NodeAdvert, s_kp: &KeyPair) {
    let full = crate::p2p::cluster::NodeAdvert::withheld(s_kp);
    assert_eq!(advert, &full, "only identity: {advert:?}");
    assert!(advert.withheld);
    assert_eq!(
        advert.peer_id,
        PeerId::from_pubkey(&s_kp.verifying).to_string()
    );
    assert!(advert.peers.is_empty(), "no peers: {advert:?}");
    assert!(advert.host.is_empty() && advert.node.is_empty() && advert.code.is_empty());
    assert!(advert.profiles.is_empty() && advert.profile.is_none());
    assert_eq!(advert.capacity, Default::default());
    assert!(advert.speed.is_none() && !advert.worker);
}

/// A peer that is only connected (registered `Anonymous` by the
/// handshake) gets no advert: no host, profile, capacity or peers.
#[tokio::test]
async fn an_anonymous_peer_gets_no_advert() {
    let (s, s_kp, a, conn, _y) = advertiser(None).await;
    assert_eq!(s.peer_trust(a.node_id()).await, Some(TrustLevel::Anonymous));
    let advert = a.request_advert(&conn).await.unwrap();
    assert_withheld(&advert, &s_kp);
    let wire = serde_json::to_string(&advert).unwrap();
    assert!(
        !wire.contains("secret") && !wire.contains("present"),
        "{wire}"
    );
}

/// A peer the registry trusts at `registered` (what `blut cluster join` gives a
/// cluster's seed) or more gets the full advert, with S's other peers;
/// lowered back to `anonymous`, it gets nothing again.
#[tokio::test]
async fn a_trusted_member_gets_the_full_advert() {
    let (s, s_kp, a, conn, y) = advertiser(None).await;
    for level in [TrustLevel::Registered, TrustLevel::Trusted] {
        s.server.peers.write().await.set_trust(a.node_id(), level);
        let advert = a.request_advert(&conn).await.unwrap();
        assert!(!advert.withheld, "{level:?}");
        assert_eq!(advert.host, "secret-host");
        assert_eq!(advert.node, "node-secret");
        assert_eq!(advert.profile.as_deref(), Some("present"));
        assert_eq!(advert.capacity.cpus, 8);
        assert_eq!(
            advert
                .peers
                .iter()
                .map(|p| p.peer_id.clone())
                .collect::<Vec<_>>(),
            [y.node_id().to_string()],
            "{level:?}"
        );
    }
    s.server
        .peers
        .write()
        .await
        .set_trust(a.node_id(), TrustLevel::Anonymous);
    assert_withheld(&a.request_advert(&conn).await.unwrap(), &s_kp);
}

/// This machine's own cluster client sees the full advert without a
/// registry entry above `anonymous`.
#[tokio::test]
async fn this_machines_cluster_client_gets_the_full_advert() {
    let (s, s_kp, a, conn, _y) = advertiser(None).await;
    assert_withheld(&a.request_advert(&conn).await.unwrap(), &s_kp);
    s.set_advert_source(Arc::new(FullAdvert {
        client: Some(a.node_id().clone()),
    }));
    let advert = a.request_advert(&conn).await.unwrap();
    assert!(!advert.withheld);
    assert_eq!(advert.host, "secret-host");
}
