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

/// L4: after a runner returned, the node granted the dispatcher its
/// result's content id with no check. That grant replaced nothing while
/// the runner's own checked grant lived, but once that one was evicted (a
/// full per-peer map) or never made, the output was served for hours with
/// no check, and a runner whose result merely names an id (the smoke and
/// echo runners echo the task's expected id) opened whatever this node
/// stores under it. The node grants nothing: a runner that stores its
/// output grants it, checked.
#[tokio::test]
async fn a_task_result_grants_nothing_the_runner_did_not() {
    let c_keypair = Arc::new(KeyPair::generate());
    let runner: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
        keypair: c_keypair.clone(),
    });
    let dir = tempfile::tempdir().unwrap();
    let peers = PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
    let c = MeshNode::bind(
        "127.0.0.1:0".parse::<SocketAddr>().unwrap(),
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
    let objects = Arc::new(crate::p2p::objects::MeshObjects::new(
        crate::framework::object_store::ObjectStore::filesystem(dir.path().join("objects")),
        dir.path().join("chunks"),
    ));
    c.set_objects(objects.clone());
    let (a, a_kp, _a_dir) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let conn = a
        .connect_to(c.local_addr().unwrap(), c_keypair.verifying.to_bytes())
        .await
        .unwrap();
    let task = echo_task(a.node_id(), &a_kp);
    let named = task.expected_content_id.unwrap();
    let result = tokio::time::timeout(crate::TEST_HANG_GUARD, a.dispatch(&conn, task))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(result.content_id, named);
    assert!(
        !objects.is_granted(a.node_id(), named),
        "the node granted the dispatcher an id its runner never checked"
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

// ── gossip of adverts ────────────────────────────────────────────────────────

use crate::p2p::advert_gossip::{AdvertClaim, SignedAdvert};

/// The advert of a made-up node `name`, as `kp`'s: its peer id and `pubkey`
/// line, as a real node's advert names them.
fn named_advert(kp: &KeyPair, name: &str) -> crate::p2p::cluster::NodeAdvert {
    crate::p2p::cluster::NodeAdvert {
        node: name.into(),
        peer_id: PeerId::from_pubkey(&kp.verifying).to_string(),
        pubkey: crate::p2p::cluster::pubkey_line(kp),
        host: format!("{name}-host"),
        worker: true,
        capacity: crate::p2p::cluster::NodeCapacity::new(8, 16 << 30, 0, 2),
        profile: Some("away".into()),
        speed: Some(1.0),
        ..Default::default()
    }
}

/// An advert source that always answers with one advert.
struct NamedAdvert(crate::p2p::cluster::NodeAdvert);

impl AdvertSource for NamedAdvert {
    fn advert(&self) -> crate::p2p::cluster::NodeAdvert {
        self.0.clone()
    }
}

/// A gossiping node that advertises itself as `name`.
async fn advert_node(
    max_peers: usize,
    name: &str,
) -> (Arc<MeshNode>, Arc<KeyPair>, tempfile::TempDir) {
    let (node, kp, dir) = gossip_node(max_peers).await;
    node.set_advert_source(Arc::new(NamedAdvert(named_advert(&kp, name))));
    (node, kp, dir)
}

/// Make `node`'s registry trust `kp` at `level`, registering it if needed.
async fn trust(node: &MeshNode, kp: &KeyPair, level: TrustLevel) {
    let mut peers = node.server.peers.write().await;
    peers.upsert(crate::p2p::peer::PeerInfo::new(
        kp.verifying,
        kp.x25519_public,
        level,
        crate::p2p::peer::PeerCapabilities::default(),
    ));
    peers.set_trust(&PeerId::from_pubkey(&kp.verifying), level);
}

/// `kp`'s advert as `name`, generation `generation`, issued at `issued_at`
/// for `ttl` seconds.
fn advert_of(kp: &KeyPair, name: &str, generation: u64, issued_at: i64, ttl: i64) -> SignedAdvert {
    SignedAdvert::sign(kp, named_advert(kp, name), generation, issued_at, ttl).unwrap()
}

/// Receiver S and a member A connected to it: S trusts A at `registered`.
async fn member_and_receiver() -> (
    Arc<MeshNode>,
    Arc<KeyPair>,
    Arc<MeshNode>,
    Arc<KeyPair>,
    quinn::Connection,
) {
    let (s, s_kp, a, a_kp, conn) = receiver_and_sender().await;
    s.server
        .peers
        .write()
        .await
        .set_trust(a.node_id(), TrustLevel::Registered);
    (s, s_kp, a, a_kp, conn)
}

fn cached_ids(node: &MeshNode) -> Vec<PeerId> {
    node.gossiped_adverts()
        .into_iter()
        .map(|c| c.advert.peer)
        .collect()
}

/// The headline: A knows only B, and B knows C. C pushes its signed advert
/// to B (C trusts B, its seed), B verifies it and relays it to A (B trusts
/// A), and A learns C without ever reaching it. A's own cluster client,
/// asking A, lists C as an indirect node relayed by A, with its age.
#[tokio::test]
async fn a_node_learns_the_advert_of_a_node_it_never_reached() {
    let (a, a_kp, _da) = advert_node(1, "node-a").await;
    let (b, b_kp, _db) = advert_node(32, "node-b").await;
    let (c, c_kp, _dc) = advert_node(1, "node-c").await;
    trust(&b, &a_kp, TrustLevel::Registered).await;
    trust(&b, &c_kp, TrustLevel::Registered).await;
    trust(&a, &b_kp, TrustLevel::Registered).await;
    trust(&c, &b_kp, TrustLevel::Registered).await;
    let (b_addr, b_key) = (b.local_addr().unwrap(), b_kp.verifying.to_bytes());
    for n in [&a, &c] {
        n.add_seed(b_addr, b_key).await.unwrap();
        n.connect_to(b_addr, b_key).await.unwrap();
    }
    let c_id = c.node_id().clone();
    wait_until("A holds C's advert", || {
        let (a, c_id) = (a.clone(), c_id.clone());
        async move { cached_ids(&a).contains(&c_id) }
    })
    .await;
    let held = a
        .gossiped_adverts()
        .into_iter()
        .find(|x| x.advert.peer == c_id)
        .unwrap();
    assert_eq!(held.via, *b.node_id(), "relayed by B");
    assert_eq!(held.advert.key, c_kp.verifying, "signed by C");
    assert_eq!(held.advert.advert.node, "node-c");
    assert_eq!(held.advert.advert.host, "node-c-host");
    assert_eq!(held.advert.advert.peer_id, c_id.to_string());
    assert!(
        !a.connected_peers().await.contains(&c_id),
        "A never reached C"
    );
    assert_eq!(a.peer_trust(&c_id).await, None, "an advert grants no trust");
    assert!(
        !cached_ids(&a).contains(a.node_id()),
        "a node never caches its own advert"
    );

    // `blut cluster status` from A's cluster client, A as the seed.
    let (client, client_kp, _dk) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    trust(&a, &client_kp, TrustLevel::Registered).await;
    let rows = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        crate::p2p::cluster::status(
            &client,
            a.local_addr().unwrap(),
            a_kp.verifying.to_bytes(),
            &a.node_id().to_string(),
            None,
            Duration::from_secs(10),
            &|_: &str, _: &str| crate::p2p::rotation::KeyCheck::Unbound,
        ),
    )
    .await
    .unwrap()
    .unwrap();
    let ids: Vec<&str> = rows.iter().map(|r| r.peer_id.as_str()).collect();
    assert_eq!(rows[0].peer_id, a.node_id().to_string(), "{ids:?}");
    assert!(rows[0].seed && rows[0].local && !rows[0].indirect);
    let c_row = rows
        .iter()
        .find(|r| r.peer_id == c_id.to_string())
        .unwrap_or_else(|| panic!("no row for C: {ids:?}"));
    assert!(c_row.indirect, "{c_row:?}");
    assert_eq!(c_row.via.as_deref(), Some(a.node_id().to_string().as_str()));
    assert!(c_row.age_secs.is_some_and(|age| age < 60), "{c_row:?}");
    assert_eq!(c_row.addr, None, "A names no address for C");
    assert_eq!(c_row.advert.as_ref().unwrap().node, "node-c");
    // B is named by A, but withholds from the client (it does not trust
    // it); A relays B's advert, signed by the key the client dialed.
    let b_row = rows
        .iter()
        .find(|r| r.peer_id == b.node_id().to_string())
        .unwrap();
    assert_eq!(b_row.addr, Some(b_addr));
    assert!(b_row.indirect, "{b_row:?}");
    assert_eq!(b_row.advert.as_ref().unwrap().node, "node-b");
    let text = crate::p2p::cluster::status_text(&rows);
    assert!(text.contains("indirect via"), "{text}");
    assert!(text.contains("node-c"), "{text}");
}

/// A forged advert is refused and never cached: a body changed after
/// signing, a key swapped in, or an advert a member signed naming another
/// node. The node's own advert pushed back is not cached either.
#[tokio::test]
async fn a_forged_advert_is_refused() {
    let (s, s_kp, a, a_kp, conn) = member_and_receiver().await;
    let x = KeyPair::generate();
    let honest = advert_of(&x, "node-x", 1, now(), 300);
    let mut raised = honest.clone();
    raised.body = raised.body.replace("\"cpus\":8", "\"cpus\":512");
    assert_ne!(raised.body, honest.body);
    let err = a.send_adverts(&conn, vec![raised]).await.unwrap_err();
    assert!(format!("{err}").contains("signature"), "{err}");
    let mut swapped = honest.clone();
    swapped.key = faster_hex::hex_string(a_kp.verifying.as_bytes());
    let err = a.send_adverts(&conn, vec![swapped]).await.unwrap_err();
    assert!(format!("{err}").contains("signature"), "{err}");
    // A signs X's advert with its own key: it may not speak for X.
    let posing = SignedAdvert::sign_body(&a_kp, honest.body.clone());
    let err = a.send_adverts(&conn, vec![posing]).await.unwrap_err();
    assert!(
        format!("{err}").contains("not the key that signed it"),
        "{err}"
    );
    assert!(s.gossiped_adverts().is_empty(), "nothing forged was kept");
    // The honest one is kept, relayed by A; S's own is not.
    let own = advert_of(&s_kp, "node-s", 1, now(), 300);
    a.send_adverts(&conn, vec![honest, own]).await.unwrap();
    let held = s.gossiped_adverts();
    assert_eq!(held.len(), 1, "{held:?}");
    assert_eq!(held[0].advert.peer, PeerId::from_pubkey(&x.verifying));
    assert_eq!(held[0].via, *a.node_id());
    assert_eq!(held[0].advert.advert.capacity.cpus, 8);
}

#[tokio::test]
async fn an_expired_advert_is_refused() {
    let (s, _s_kp, a, _a_kp, conn) = member_and_receiver().await;
    let x = KeyPair::generate();
    let expired = advert_of(&x, "node-x", 1, now() - 1000, 60);
    let err = a.send_adverts(&conn, vec![expired]).await.unwrap_err();
    assert!(format!("{err}").contains("expired"), "{err}");
    // A lifetime past the ceiling, re-signed by X itself, is refused too.
    let mut claim: AdvertClaim =
        serde_json::from_str(&advert_of(&x, "node-x", 2, now(), 60).body).unwrap();
    claim.expires_at = claim.issued_at + 10 * 24 * 3600;
    let forever = SignedAdvert::sign_body(&x, serde_json::to_string(&claim).unwrap());
    let err = a.send_adverts(&conn, vec![forever]).await.unwrap_err();
    assert!(format!("{err}").contains("lifetime"), "{err}");
    assert!(s.gossiped_adverts().is_empty());
}

/// A captured advert of an older generation is refused once a newer one is
/// held; the newer one stays.
#[tokio::test]
async fn a_replayed_old_generation_is_refused() {
    let (s, _s_kp, a, _a_kp, conn) = member_and_receiver().await;
    let x = KeyPair::generate();
    let older = advert_of(&x, "node-x", 4, now() - 10, 300);
    let newer = advert_of(&x, "node-x", 5, now(), 300);
    a.send_adverts(&conn, vec![newer.clone()]).await.unwrap();
    let err = a.send_adverts(&conn, vec![older]).await.unwrap_err();
    assert!(
        format!("{err}").contains("older than the cached 5"),
        "{err}"
    );
    // The same advert again is fine (a relay over a second path).
    a.send_adverts(&conn, vec![newer]).await.unwrap();
    let held = s.gossiped_adverts();
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].advert.generation, 5);
}

/// The cache holds at most its capacity, keeping the freshest; a stale entry
/// ages out on its own; one message carries a bounded number of adverts.
#[tokio::test]
async fn the_advert_cache_is_bounded_and_ages_out() {
    let (s, _s_kp, a, _a_kp, conn) = member_and_receiver().await;
    s.adverts.lock().unwrap().set_limits(2, 64, 300, now());
    let keys: Vec<KeyPair> = (0..3).map(|_| KeyPair::generate()).collect();
    let batch: Vec<SignedAdvert> = keys
        .iter()
        .zip([30, 20, 10])
        .map(|(kp, ago)| advert_of(kp, "n", 1, now() - ago, 300))
        .collect();
    a.send_adverts(&conn, batch).await.unwrap();
    let mut held = cached_ids(&s);
    held.sort_by_key(|id| id.0);
    let mut want: Vec<PeerId> = keys[1..]
        .iter()
        .map(|kp| PeerId::from_pubkey(&kp.verifying))
        .collect();
    want.sort_by_key(|id| id.0);
    assert_eq!(held, want, "the two freshest stay");

    s.adverts.lock().unwrap().set_limits(4, 64, 300, now());
    let brief = KeyPair::generate();
    let brief_id = PeerId::from_pubkey(&brief.verifying);
    a.send_adverts(&conn, vec![advert_of(&brief, "brief", 1, now() - 297, 300)])
        .await
        .unwrap();
    assert!(cached_ids(&s).contains(&brief_id));
    wait_until("the brief advert ages out", || {
        let (s, brief_id) = (s.clone(), brief_id.clone());
        async move { !cached_ids(&s).contains(&brief_id) }
    })
    .await;
    assert_eq!(cached_ids(&s).len(), 2, "the others stay");

    let flood: Vec<SignedAdvert> = (0..crate::p2p::advert_gossip::MAX_ADVERTS_PER_MESSAGE + 1)
        .map(|_| advert_of(&keys[0], "n", 9, now(), 300))
        .collect();
    let err = a.send_adverts(&conn, flood).await.unwrap_err();
    assert!(format!("{err}").contains("more than"), "{err}");
}

/// Adverts move only between members: a peer S does not trust cannot push
/// any, and gets none of S's cache in its answer; a member gets them.
#[tokio::test]
async fn relayed_adverts_move_only_between_members() {
    let (s, s_kp, a, _a_kp, conn) = receiver_and_sender().await;
    s.set_advert_source(Arc::new(NamedAdvert(named_advert(&s_kp, "node-s"))));
    let x = KeyPair::generate();
    let err = a
        .send_adverts(&conn, vec![advert_of(&x, "node-x", 1, now(), 300)])
        .await
        .unwrap_err();
    assert!(format!("{err}").contains("does not trust"), "{err}");
    assert!(s.gossiped_adverts().is_empty());

    s.server
        .peers
        .write()
        .await
        .set_trust(a.node_id(), TrustLevel::Registered);
    a.send_adverts(&conn, vec![advert_of(&x, "node-x", 1, now(), 300)])
        .await
        .unwrap();
    // A relayed X here, so S does not send it back to A.
    assert!(a.request_advert(&conn).await.unwrap().relayed.is_empty());
    // Another member sees X; an anonymous peer sees nothing.
    let (m, _m_kp, _dm) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let m_conn = m
        .connect_to(s.local_addr().unwrap(), s_kp.verifying.to_bytes())
        .await
        .unwrap();
    let anon = m.request_advert(&m_conn).await.unwrap();
    assert!(anon.withheld && anon.relayed.is_empty(), "{anon:?}");
    s.server
        .peers
        .write()
        .await
        .set_trust(m.node_id(), TrustLevel::Registered);
    let full = m.request_advert(&m_conn).await.unwrap();
    assert_eq!(full.relayed.len(), 1);
    let v = full.relayed[0].verify(now()).unwrap();
    assert_eq!(v.peer, PeerId::from_pubkey(&x.verifying));
}

#[tokio::test]
async fn a_member_pushing_too_often_is_rate_limited() {
    let (_s, _s_kp, a, _a_kp, conn) = member_and_receiver().await;
    let x = KeyPair::generate();
    let mut limited = 0;
    for generation in 1..=20 {
        let advert = advert_of(&x, "node-x", generation, now(), 300);
        if let Err(e) = a.send_adverts(&conn, vec![advert]).await {
            assert!(format!("{e}").contains("rate limited"), "{e}");
            limited += 1;
        }
    }
    assert!(limited >= 10, "only {limited} of 20 limited");
}

#[tokio::test]
async fn advert_generations_only_grow() {
    let (s, s_kp, _dir) = spawn_node(NodeCapabilities::default(), {
        let r: Arc<dyn MeshTaskRunner> = Arc::new(EchoRunner {
            keypair: Arc::new(KeyPair::generate()),
        });
        Some(r)
    })
    .await;
    let start = u64::try_from(jiff::Timestamp::now().as_microsecond()).unwrap();
    let first = s.next_advert_generation();
    let second = s.next_advert_generation();
    assert!(first >= start, "at least the time: {first} < {start}");
    assert!(second > first);
    assert!(
        s.signed_own_advert().await.is_none(),
        "no source, no advert"
    );
    s.set_advert_source(Arc::new(NamedAdvert(named_advert(&s_kp, "node-s"))));
    let own = s.signed_own_advert().await.unwrap().verify(now()).unwrap();
    assert!(own.generation > second);
    assert_eq!(own.peer, *s.node_id());
    assert_eq!(
        own.expires_at - own.issued_at,
        GossipConfig::default().advert_ttl_secs()
    );
}

#[test]
fn the_advert_lifetime_covers_three_pushes_within_the_ceiling() {
    let cfg = GossipConfig::default();
    assert_eq!(cfg.advert_ttl_secs(), 300);
    assert_eq!(
        cfg.clone()
            .with_interval(Duration::from_secs(200))
            .advert_ttl_secs(),
        600
    );
    assert_eq!(
        cfg.clone()
            .with_advert_ttl(Duration::from_secs(10 * 3600))
            .advert_ttl_secs(),
        crate::p2p::advert_gossip::MAX_ADVERT_TTL_SECS
    );
    assert_eq!(
        cfg.with_interval(Duration::from_millis(1))
            .with_advert_ttl(Duration::ZERO)
            .advert_ttl_secs(),
        1
    );
}

/// A member A connected to receiver S, and a second member B: S trusts both
/// at `registered`.
async fn two_members() -> (
    Arc<MeshNode>,
    Arc<KeyPair>,
    Arc<MeshNode>,
    quinn::Connection,
    Arc<MeshNode>,
    quinn::Connection,
) {
    let (s, s_kp, a, _a_kp, a_conn) = member_and_receiver().await;
    let (b, b_kp, _db) = spawn_node(
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
    )
    .await;
    let b_conn = b
        .connect_to(s.local_addr().unwrap(), s_kp.verifying.to_bytes())
        .await
        .unwrap();
    trust(&s, &b_kp, TrustLevel::Registered).await;
    (s, s_kp, a, a_conn, b, b_conn)
}

/// The Sybil flood over the wire. Member B relays the adverts of two nodes
/// S's registry trusts, both near their expiry. Member A then pushes the
/// adverts of 200 throwaway keys, each with the longest lifetime, the
/// newest generation and an issue time as far ahead as the skew allows.
/// A holds only its share; the trusted nodes stay, even when S's cache is
/// made smaller than what it holds.
#[tokio::test]
async fn a_sybil_flood_cannot_evict_registered_nodes() {
    use crate::p2p::advert_gossip::{ADVERT_FUTURE_SKEW_SECS, MAX_ADVERT_TTL_SECS, Standing};
    let (s, _s_kp, a, a_conn, b, b_conn) = two_members().await;
    s.adverts.lock().unwrap().set_limits(6, 3, 300, now());
    let real: Vec<KeyPair> = (0..2).map(|_| KeyPair::generate()).collect();
    for kp in &real {
        trust(&s, kp, TrustLevel::Registered).await;
    }
    let theirs: Vec<SignedAdvert> = real
        .iter()
        .enumerate()
        .map(|(i, kp)| advert_of(kp, &format!("node-real-{i}"), 1, now() - 250, 300))
        .collect();
    b.send_adverts(&b_conn, theirs).await.unwrap();
    let flood: Vec<SignedAdvert> = (0..200)
        .map(|i| {
            advert_of(
                &KeyPair::generate(),
                &format!("sybil-{i}"),
                u64::MAX,
                now() + ADVERT_FUTURE_SKEW_SECS,
                MAX_ADVERT_TTL_SECS,
            )
        })
        .collect();
    let err = a.send_adverts(&a_conn, flood).await.unwrap_err();
    assert!(format!("{err}").contains("share of 3"), "{err}");
    let held = s.gossiped_adverts();
    let from_a = held.iter().filter(|c| c.via == *a.node_id()).count();
    assert_eq!((held.len(), from_a), (5, 3), "{held:?}");
    // Smaller than what it holds: the flood's entries go, not the nodes S
    // vouches for, though they expire first.
    s.adverts.lock().unwrap().set_limits(3, 3, 300, now());
    let held = s.gossiped_adverts();
    assert_eq!(held.len(), 3);
    for kp in &real {
        let id = PeerId::from_pubkey(&kp.verifying);
        let kept = held.iter().find(|c| c.advert.peer == id).expect("kept");
        assert_eq!(kept.standing, Standing::Vouched);
        assert_eq!(kept.via, *b.node_id());
    }
}

/// An advert whose text could drive a terminal is refused where it enters,
/// whichever field carries it, and the refusal carries no raw control
/// character.
#[tokio::test]
async fn an_advert_carrying_a_terminal_escape_is_refused() {
    type Edit = fn(&mut crate::p2p::cluster::NodeAdvert);
    let (s, _s_kp, a, _a_kp, conn) = member_and_receiver().await;
    let x = KeyPair::generate();
    let edits: [(&str, Edit); 4] = [
        ("host", |ad| ad.host = "desk\u{1b}[2J".into()),
        ("node", |ad| ad.node = "node\nINFO forged".into()),
        ("profile", |ad| ad.profile = Some("away\u{9b}31m".into())),
        ("code", |ad| ad.code = "blut\r\u{1b}]0;title\u{7}".into()),
    ];
    for (field, edit) in edits {
        let mut advert = named_advert(&x, "node-x");
        edit(&mut advert);
        let signed = SignedAdvert::sign(&x, advert, 1, now(), 300).unwrap();
        let err = a.send_adverts(&conn, vec![signed]).await.unwrap_err();
        let err = err.to_string();
        assert!(
            err.contains(&format!("has a {field} that is refused")),
            "{err}"
        );
        assert!(
            !err.chars().any(crate::p2p::peer_text::is_unsafe),
            "{err:?}"
        );
    }
    assert!(s.gossiped_adverts().is_empty());
}

/// A pushed advert's key goes through the key check of key rotation: an
/// advert naming a node bound here to another key is refused. When S
/// accepts the node's rotation, the old key's cached advert leaves the
/// cache, a new advert by the old key is refused, and the new key's is
/// taken.
#[tokio::test]
async fn an_advert_is_refused_when_its_key_is_not_the_nodes_here() {
    let (s, s_kp, a, _a_kp, conn) = member_and_receiver().await;
    let history = tempfile::tempdir().unwrap();
    let (old, new, squatter) = (
        KeyPair::generate(),
        KeyPair::generate(),
        KeyPair::generate(),
    );
    let (old_id, new_id) = (
        PeerId::from_pubkey(&old.verifying),
        PeerId::from_pubkey(&new.verifying),
    );
    assert!(
        crate::broker::history::bind_node_peer_in(
            history.path(),
            "node-desk",
            &old_id.to_string(),
            &|| true
        )
        .unwrap()
    );
    s.set_node_bindings(Arc::new(crate::p2p::rotation::HistoryBindings::at(
        history.path().to_path_buf(),
    )));
    trust(&s, &old, TrustLevel::Registered).await;

    let err = a
        .send_adverts(
            &conn,
            vec![advert_of(&squatter, "node-desk", 1, now(), 300)],
        )
        .await
        .unwrap_err();
    assert!(format!("{err}").contains("bound here to"), "{err}");
    a.send_adverts(&conn, vec![advert_of(&old, "node-desk", 1, now(), 300)])
        .await
        .unwrap();
    assert_eq!(cached_ids(&s), std::slice::from_ref(&old_id));

    // The node rotates its key and connects to S with the new one.
    let n_dir = tempfile::tempdir().unwrap();
    let n = MeshNode::bind(
        "127.0.0.1:0".parse().unwrap(),
        Arc::new(KeyPair::from_bytes(&new.to_bytes())),
        PeerRegistry::load(&n_dir.path().join("peers.json")).unwrap(),
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
        false,
    )
    .await
    .unwrap();
    n.set_key_rotations(vec![crate::p2p::rotation::KeyRotation::create(
        &old,
        &new,
        "node-desk",
        1,
        jiff::Timestamp::now(),
    )]);
    n.connect_to(s.local_addr().unwrap(), s_kp.verifying.to_bytes())
        .await
        .unwrap();
    wait_until("S drops the retired key's advert", || {
        let s = s.clone();
        async move { s.gossiped_adverts().is_empty() }
    })
    .await;
    let err = a
        .send_adverts(&conn, vec![advert_of(&old, "node-desk", 2, now(), 300)])
        .await
        .unwrap_err();
    assert!(
        format!("{err}").contains("retired here by rotation 1"),
        "{err}"
    );
    a.send_adverts(&conn, vec![advert_of(&new, "node-desk", 1, now(), 300)])
        .await
        .unwrap();
    assert_eq!(cached_ids(&s), [new_id]);
}
