// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut p2p node`: run a mesh node, discover peers and dispatch work to
//! one of them.

use super::*;

/// `p2p node --dispatch-stage` parameters.
#[cfg(feature = "p2p")]
#[derive(Debug)]
pub(in crate::cli) struct NodeDispatch {
    pub(super) stage: String,
    pub(super) input: std::path::PathBuf,
    pub(super) to: String,
    pub(super) out: Option<std::path::PathBuf>,
    pub(super) timeout: std::time::Duration,
}

/// Everything `p2p node` was asked to do.
#[cfg(feature = "p2p")]
#[derive(Debug)]
pub(in crate::cli) struct NodeOptions {
    pub(super) listen: String,
    pub(super) seeds: Vec<String>,
    pub(super) worker: bool,
    pub(super) scheduler: bool,
    pub(super) allow_legacy: bool,
    pub(super) coordinator_pubkey: Option<String>,
    pub(super) max_tasks: Option<usize>,
    pub(super) probe: bool,
    pub(super) advertise: Option<String>,
    pub(super) gossip: bool,
    pub(super) gossip_interval: std::time::Duration,
    pub(super) max_peers: usize,
    pub(super) discover: std::time::Duration,
    pub(super) shared_store: Option<String>,
    pub(super) max_object_bytes: u64,
    pub(super) dispatch: Option<NodeDispatch>,
    /// This node's key rotation chain, presented to every peer it connects
    /// to (PARTICIPATION.md P11); empty when its key was never rotated.
    pub(super) key_rotations: Vec<crate::p2p::rotation::KeyRotation>,
}

/// Decode an Ed25519 key given as 64 hex, or as the whole 128-hex `pubkey`
/// line of `blut p2p keys show` (Ed25519 ‖ X25519; the first half is used).
#[cfg(feature = "p2p")]
pub(super) fn parse_ed25519_hex(what: &str, hex: &str) -> Result<ed25519_dalek::VerifyingKey> {
    let hex = hex.trim();
    if hex.len() != 64 && hex.len() != 128 {
        return Err(anyhow!(
            "{what} must be 64 or 128 hex characters (the `pubkey` line of \
             `blut p2p keys show`); got {}",
            hex.len()
        ));
    }
    let mut kbytes = [0u8; 32];
    faster_hex::hex_decode(&hex.as_bytes()[..64], &mut kbytes)
        .map_err(|e| anyhow!("{what} hex: {e}"))?;
    ed25519_dalek::VerifyingKey::from_bytes(&kbytes)
        .map_err(|e| anyhow!("{what}: invalid Ed25519 key: {e}"))
}

/// Open the store `--shared-store` names (default: a local directory).
#[cfg(feature = "p2p")]
pub(in crate::cli) fn open_node_store(
    spec: Option<&str>,
) -> Result<crate::framework::object_store::ObjectStore> {
    use crate::framework::object_store::ObjectStore;
    let Some(spec) = spec else {
        return Ok(ObjectStore::filesystem(
            paths::data_dir()?.join("p2p").join("shared-cache"),
        ));
    };
    if spec.contains("://") {
        #[cfg(feature = "s3")]
        {
            return ObjectStore::from_url(spec, "").map_err(|e| anyhow!("--shared-store: {e}"));
        }
        #[cfg(not(feature = "s3"))]
        {
            return Err(anyhow!(
                "--shared-store URLs need a build with the `s3` feature; give a directory instead"
            ));
        }
    }
    Ok(ObjectStore::filesystem(std::path::PathBuf::from(spec)))
}

/// Resolve `--advertise host:port` (an IP literal or a DNS name).
#[cfg(feature = "p2p")]
pub(in crate::cli) async fn resolve_advertise(spec: &str) -> Result<std::net::SocketAddr> {
    resolve_coordinator(spec)
        .await
        .with_context(|| format!("--advertise '{spec}'"))
}

/// One line describing the mesh view, for the status log.
#[cfg(feature = "p2p")]
pub(in crate::cli) fn mesh_view_line(view: &[crate::p2p::node::MeshPeerView]) -> String {
    let connected = view.iter().filter(|p| p.connected).count();
    let peers: Vec<String> = view
        .iter()
        .map(|p| {
            format!(
                "{}@{}({}{})",
                p.id.short(),
                p.addr.map_or_else(|| "?".to_string(), |a| a.to_string()),
                p.source.label(),
                if p.connected { ",up" } else { "" }
            )
        })
        .collect();
    format!(
        "mesh: {connected} connected, {} known: {}",
        view.len(),
        peers.join(" ")
    )
}

/// Wait up to `window` for gossip to settle: return early once at least one
/// peer is connected and every known, dialable peer is connected.
#[cfg(feature = "p2p")]
pub(in crate::cli) async fn discover(
    node: &crate::p2p::node::MeshNode,
    window: std::time::Duration,
) {
    let deadline = tokio::time::Instant::now() + window;
    // Give the first exchanges a moment even when everything is already up.
    let settle = tokio::time::Instant::now() + window.min(std::time::Duration::from_secs(1));
    loop {
        let view = node.mesh_view().await;
        let all_up = !view.is_empty() && view.iter().all(|p| p.connected || p.failures > 0);
        let now = tokio::time::Instant::now();
        if now >= deadline || (all_up && now >= settle) {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
}

/// Run a symmetric mesh node until Ctrl-C (ADR 0079 A3), or probe the mesh /
/// dispatch one stage over it and exit.
#[cfg(feature = "p2p")]
pub(in crate::cli) async fn run_p2p_node(
    reg: crate::framework::Catalog,
    opts: NodeOptions,
    keypair: std::sync::Arc<crate::p2p::crypto::KeyPair>,
) -> Result<()> {
    use crate::p2p::node::{GossipConfig, MeshNode, MeshTaskRunner, NodeCapabilities};
    use crate::p2p::objects::MeshObjects;
    use crate::p2p::registry::PeerRegistry;
    use std::sync::Arc;

    let sockaddr: std::net::SocketAddr = opts
        .listen
        .parse()
        .with_context(|| format!("parse listen addr '{}'", opts.listen))?;
    let reg_path = p2p_cli::default_registry_path()?;
    let peers = PeerRegistry::load(&reg_path).map_err(|e| anyhow!("load peer registry: {e}"))?;
    let reg = Arc::new(reg);

    // Every node has an object plane: a worker fetches inputs into it and
    // serves outputs from it; a dispatcher publishes inputs into it.
    let store = open_node_store(opts.shared_store.as_deref())?;
    let objects = Arc::new(
        MeshObjects::new(store.clone(), paths::data_dir()?.join("p2p").join("chunks"))
            .with_max_object_bytes(opts.max_object_bytes),
    );

    let caps = NodeCapabilities {
        worker: opts.worker,
        scheduler: opts.scheduler,
    };
    let runner: Option<Arc<dyn MeshTaskRunner>> = if opts.worker {
        match &opts.coordinator_pubkey {
            // Real stage execution: inputs from the store, or fetched from the
            // dispatching peer over the mesh.
            Some(hex) => {
                use crate::p2p::dispatch::{DefaultDispatchPolicy, DispatchPolicy};
                use crate::p2p::mesh_runner::SharedCacheRunner;
                use crate::p2p::trust::DispatchMatrix;

                let coord = parse_ed25519_hex("--coordinator-pubkey", hex)?;
                let work_root = paths::data_dir()?.join("p2p").join("work");
                let policy: Arc<dyn DispatchPolicy> =
                    Arc::new(DefaultDispatchPolicy::new(DispatchMatrix::default()));
                Some(Arc::new(
                    SharedCacheRunner::new(
                        reg.clone(),
                        store.clone(),
                        work_root,
                        keypair.clone(),
                        policy,
                        coord,
                    )
                    .with_mesh_objects(objects.clone()),
                ))
            }
            // No scheduler pinned → the connectivity smoke runner.
            None => Some(Arc::new(SmokeRunner {
                keypair: keypair.clone(),
            })),
        }
    } else {
        None
    };

    let node = MeshNode::bind(
        sockaddr,
        keypair.clone(),
        peers,
        caps,
        runner,
        opts.allow_legacy,
    )
    .await
    .map_err(|e| anyhow!("bind mesh node: {e}"))?;
    node.set_objects(objects.clone());
    // Key rotation (P11): present this node's chain to each peer, and move
    // this machine's node bindings when a peer's rotation is accepted.
    node.set_node_bindings(Arc::new(crate::p2p::rotation::HistoryBindings::default()));
    if !opts.key_rotations.is_empty() {
        eprintln!(
            "rotation     presents generation {} (node {})",
            opts.key_rotations.len(),
            opts.key_rotations[0].node
        );
    }
    node.set_key_rotations(opts.key_rotations.clone());
    // The stage plane: `recipe run --launcher p2p` sends a run's eligible
    // stages here. Every worker answers on it (so a submitter can say why it
    // passed this node over); only `--coordinator-pubkey` lets one run them.
    let mut stage_worker = None;
    let stage_plane = if opts.worker {
        let mut worker = crate::p2p::mesh_exec::MeshStageWorker::new(
            reg.clone(),
            objects.clone(),
            keypair.clone(),
            paths::data_dir()?.join("p2p").join("stage-work"),
        );
        if let Some(hex) = &opts.coordinator_pubkey {
            worker = worker.accept_from(parse_ed25519_hex("--coordinator-pubkey", hex)?);
        }
        if let Some(n) = opts.max_tasks {
            worker = worker.with_max_tasks(n);
        }
        let worker = Arc::new(worker);
        stage_worker = Some(worker.clone());
        node.set_stage_worker(worker);
        if opts.coordinator_pubkey.is_some() {
            "runs `recipe run --launcher p2p` stages for the --coordinator-pubkey submitter"
        } else {
            "answers, runs no stages (no --coordinator-pubkey)"
        }
    } else {
        "off (--no-worker)"
    };
    // Answer `blut cluster status` (PARTICIPATION.md P9): capacity, profiles,
    // speed and load, to peers the registry trusts and to this machine's own
    // cluster client. It describes this machine; it grants nothing.
    let runs_stages = opts.worker && opts.coordinator_pubkey.is_some();
    let client_key = paths::data_dir()?
        .join("p2p")
        .join(crate::p2p::cluster::CLIENT_KEY_FILE);
    let advert = tokio::task::spawn_blocking({
        let keypair = keypair.clone();
        move || {
            crate::p2p::cluster::LocalAdvert::probe(&keypair, stage_worker, runs_stages)
                .with_client_key(client_key)
        }
    })
    .await?;
    node.set_advert_source(Arc::new(advert));
    if let Some(spec) = &opts.advertise {
        node.set_advertise_addr(resolve_advertise(spec).await?);
    }
    let bound = node.local_addr().map_err(|e| anyhow!("{e}"))?;
    eprintln!("mesh node {} listening on {bound}", node.node_id());
    eprintln!("pubkey       {}", p2p_pubkey_hex(&keypair));
    let runner_mode = if !opts.worker {
        "none"
    } else if opts.coordinator_pubkey.is_some() {
        "stages (inputs from the store or fetched over the mesh)"
    } else {
        "smoke (echo only)"
    };
    eprintln!(
        "capabilities worker={} scheduler={} allow_legacy={} gossip={}",
        opts.worker, opts.scheduler, opts.allow_legacy, opts.gossip
    );
    eprintln!("worker runner {runner_mode}");
    eprintln!("stage plane  {stage_plane}");
    eprintln!(
        "code         {}",
        crate::framework::code_identity::current()
    );
    if opts.gossip {
        node.start_gossip(
            GossipConfig::default()
                .with_interval(opts.gossip_interval)
                .with_max_peers(opts.max_peers),
        );
    }

    // Dial seeds (best-effort — a down/hung seed must not block the others, so
    // each dial is time-bounded).
    let mut seed_failures = 0usize;
    for spec in &opts.seeds {
        match parse_seed(spec) {
            Ok((addr, pubkey)) => {
                if let Err(e) = node.add_seed(addr, pubkey).await {
                    seed_failures += 1;
                    eprintln!("seed {addr}: {e}");
                    continue;
                }
                let dial = node.connect_to(addr, pubkey);
                match tokio::time::timeout(std::time::Duration::from_secs(10), dial).await {
                    Ok(Ok(_)) => eprintln!("connected to seed {addr}"),
                    Ok(Err(e)) => {
                        seed_failures += 1;
                        eprintln!("seed {addr}: {e}");
                    }
                    Err(_) => {
                        seed_failures += 1;
                        eprintln!("seed {addr}: dial timed out");
                    }
                }
            }
            Err(e) => {
                seed_failures += 1;
                eprintln!("bad --seed '{spec}': {e}");
            }
        }
    }

    if opts.probe {
        if opts.seeds.is_empty() {
            return Err(anyhow!("--probe needs at least one --seed to probe"));
        }
        if opts.gossip {
            discover(&node, opts.discover).await;
        }
        let view = node.mesh_view().await;
        eprintln!("{}", mesh_view_line(&view));
        let mut failures = seed_failures;
        let mut probed = 0usize;
        for peer in view.iter().filter(|p| p.connected) {
            let (Some(conn), Some(key)) = (
                node.connection_to(&peer.id).await,
                node.peer_pubkey(&peer.id).await,
            ) else {
                continue;
            };
            probed += 1;
            let addr = peer.addr.map_or_else(|| "?".to_string(), |a| a.to_string());
            let started = std::time::Instant::now();
            match probe_peer(&node, &conn, &keypair, &key.to_bytes()).await {
                Ok(id) => println!(
                    "probe {addr} ({}): ok, peer {id} ran a signed task in {} ms",
                    peer.source.label(),
                    started.elapsed().as_millis()
                ),
                Err(e) => {
                    failures += 1;
                    println!("probe {addr} ({}): FAILED: {e}", peer.source.label());
                }
            }
        }
        let unreached = view.iter().filter(|p| !p.connected).count();
        return if failures == 0 && probed > 0 {
            println!(
                "probe: all {probed} connected peers answered ({} seeds, {} learned, {unreached} known but not connected)",
                opts.seeds.len(),
                probed.saturating_sub(opts.seeds.len())
            );
            Ok(())
        } else {
            Err(anyhow!(
                "probe: {failures} failed of {probed} probed peers and {} seeds",
                opts.seeds.len()
            ))
        };
    }

    if let Some(d) = &opts.dispatch {
        if opts.gossip {
            discover(&node, opts.discover).await;
        }
        eprintln!("{}", mesh_view_line(&node.mesh_view().await));
        return run_node_dispatch(&node, &objects, &reg, &keypair, d).await;
    }

    eprintln!("node running — Ctrl-C to stop");
    let status = {
        let node = node.clone();
        tokio::spawn(async move {
            let mut last = String::new();
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                let line = mesh_view_line(&node.mesh_view().await);
                if line != last {
                    eprintln!("{line}");
                    last = line;
                }
            }
        })
    };
    if let Err(e) = tokio::signal::ctrl_c().await {
        eprintln!("signal wait failed: {e}");
    }
    status.abort();
    eprintln!("shutting down mesh node");
    Ok(())
}

/// Find the peer `--to` names: `addr@pubkey` (dialed directly), or a peer id
/// / unique id prefix the node already knows.
#[cfg(feature = "p2p")]
pub(super) async fn resolve_dispatch_target(
    node: &crate::p2p::node::MeshNode,
    to: &str,
) -> Result<(
    crate::p2p::peer::PeerId,
    quinn::Connection,
    ed25519_dalek::VerifyingKey,
)> {
    if to.contains('@') {
        let (addr, pubkey) = parse_seed(to)?;
        let key = ed25519_dalek::VerifyingKey::from_bytes(&pubkey)
            .map_err(|e| anyhow!("--to pubkey: {e}"))?;
        let conn = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            node.connect_to(addr, pubkey),
        )
        .await
        .map_err(|_| anyhow!("--to {addr}: dial timed out"))?
        .map_err(|e| anyhow!("--to {addr}: {e}"))?;
        return Ok((crate::p2p::peer::PeerId::from_pubkey(&key), conn, key));
    }
    let needle = to.to_lowercase();
    let view = node.mesh_view().await;
    let matches: Vec<_> = view
        .iter()
        .filter(|p| p.id.to_string().starts_with(&needle))
        .collect();
    let peer = match matches.as_slice() {
        [one] => *one,
        [] => {
            return Err(anyhow!(
                "--to '{to}' matches no known peer ({})",
                mesh_view_line(&view)
            ));
        }
        _ => {
            return Err(anyhow!(
                "--to '{to}' is ambiguous ({} peers)",
                matches.len()
            ));
        }
    };
    let key = node
        .peer_pubkey(&peer.id)
        .await
        .ok_or_else(|| anyhow!("no pinned key for {}", peer.id))?;
    let conn = match node.connection_to(&peer.id).await {
        Some(conn) => conn,
        None => {
            let addr = peer
                .addr
                .ok_or_else(|| anyhow!("{} has no known address", peer.id))?;
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                node.connect_to(addr, key.to_bytes()),
            )
            .await
            .map_err(|_| anyhow!("dial {} at {addr}: timed out", peer.id))?
            .map_err(|e| anyhow!("dial {} at {addr}: {e}", peer.id))?
        }
    };
    Ok((peer.id.clone(), conn, key))
}

/// The job a `--dispatch-stage` input is judged as: it has none, and no job
/// id is spelled so.
#[cfg(feature = "p2p")]
const DISPATCH_INPUT_SCOPE: &str = "p2p-node-dispatch-input";

/// Judge the file `input` that `p2p node --dispatch-stage` sends off this
/// machine, by this host's stores, as a value the command line names: a
/// read of the file. `staging` is the private folder its copy is bundled
/// from, the only folder of the dispatch's own.
#[cfg(feature = "p2p")]
pub(super) async fn judge_dispatch_input(
    input: &std::path::Path,
    staging: &std::path::Path,
) -> Result<std::sync::Arc<crate::custody::gate::HostJudged>> {
    let input = std::path::absolute(input)
        .with_context(|| format!("resolve --input {}", input.display()))?;
    let scope = crate::custody::JobScope {
        job_id: DISPATCH_INPUT_SCOPE.to_string(),
        job_dir: staging.to_path_buf(),
    };
    let judge = crate::custody::gate::launch_judge();
    tokio::task::spawn_blocking(move || {
        std::sync::Arc::new(crate::custody::gate::HostJudged::launch_option(
            judge,
            &serde_json::Value::String(input.to_string_lossy().into_owned()),
            &crate::tenant::Tenant::default(),
            &scope,
        ))
    })
    .await
    .map_err(|e| anyhow!("judge --input: {e}"))
}

/// `p2p node --dispatch-stage`: one real stage over the mesh, data included.
#[cfg(feature = "p2p")]
pub(super) async fn run_node_dispatch(
    node: &crate::p2p::node::MeshNode,
    objects: &crate::p2p::objects::MeshObjects,
    reg: &crate::framework::Catalog,
    keypair: &crate::p2p::crypto::KeyPair,
    d: &NodeDispatch,
) -> Result<()> {
    use crate::framework::ContentHash;
    use crate::framework::stage::ErasedArtifact;
    use crate::p2p::smoke::{SMOKE_STAGE, SmokeText};

    if d.stage != SMOKE_STAGE {
        return Err(anyhow!(
            "--dispatch-stage builds its input from a file, which only the built-in \
             `{SMOKE_STAGE}` stage takes; got '{}'",
            d.stage
        ));
    }
    let read = |path: &std::path::Path| {
        std::fs::read(path).with_context(|| format!("read --input {}", path.display()))
    };
    let bytes = read(&d.input)?;
    // Bundle from a private copy so the artifact root holds only the input.
    let src = tempfile::tempdir().context("dispatch src dir")?;
    // The file leaves this machine: it must be Open by this host's stores
    // (docs/EXPORT_BOUNDARY.md §4.2), asked again before each send. Its
    // bytes are read again after the judgement and must not have changed.
    let judged = judge_dispatch_input(&d.input, src.path()).await?;
    let verdict = judged.verdict();
    if verdict != crate::custody::Verdict::Open {
        return Err(anyhow!(
            "--input {} is not Open by this host's stores ({}): restricted data never leaves \
             this machine. Register it open, or put it under an open root \
             (`blut export open-root add`)",
            d.input.display(),
            verdict.stderr_line(DISPATCH_INPUT_SCOPE)
        ));
    }
    if read(&d.input)? != bytes {
        return Err(anyhow!(
            "--input {} changed while it was judged; nothing was sent",
            d.input.display()
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| anyhow!("--input {} is not UTF-8 text", d.input.display()))?;
    let (peer, conn, key) = resolve_dispatch_target(node, &d.to).await?;

    let in_path = src.path().join("p2p-echo-in.txt");
    std::fs::write(&in_path, text.as_bytes()).context("stage input copy")?;
    let input = SmokeText {
        content_hash: ContentHash::hash_file(&in_path).context("hash input")?,
        path: in_path,
    };
    let input = ErasedArtifact::from_typed(&input).map_err(|e| anyhow!("erase input: {e}"))?;
    let out_dir = tempfile::tempdir().context("dispatch out dir")?;
    eprintln!(
        "dispatching '{}' to {peer}: {} input bytes",
        d.stage,
        text.len()
    );
    let started = std::time::Instant::now();
    let done = crate::p2p::mesh_runner::dispatch_stage(
        node,
        objects,
        reg,
        keypair,
        &conn,
        &key,
        &d.stage,
        input,
        src.path(),
        serde_json::json!({}),
        d.timeout,
        out_dir.path(),
        judged,
    )
    .await
    .map_err(|e| anyhow!("dispatch to {peer}: {e}"))?;
    let total = started.elapsed();
    let out: SmokeText = done
        .output
        .into_typed()
        .map_err(|e| anyhow!("decode output: {e}"))?;
    let body = std::fs::read(&out.path).context("read output")?;
    let verified = body == text.to_uppercase().as_bytes();
    println!(
        "dispatch {} to {peer}: input {} bytes (content id {}), output {} bytes sha256 {}",
        d.stage,
        text.len(),
        done.input_content_id,
        body.len(),
        ContentHash::of_bytes(&body).to_hex()
    );
    println!(
        "timing: publish {} ms, remote fetch+run {} ms (stage {} ms), output {} {} ms, total {} ms",
        done.publish.as_millis(),
        done.remote.as_millis(),
        done.result.wall_time_ms,
        if done.output_fetched {
            "fetched over the mesh in"
        } else {
            "read from the shared store in"
        },
        done.output_fetch.as_millis(),
        total.as_millis()
    );
    if let Some(path) = &d.out {
        std::fs::write(path, &body).with_context(|| format!("write --out {}", path.display()))?;
    }
    if !verified {
        return Err(anyhow!(
            "output is not uppercase(input): verification FAILED"
        ));
    }
    println!("verified: output == uppercase(input), signed by {peer}");
    Ok(())
}

#[cfg(all(test, feature = "p2p"))]
mod tests {
    use super::*;
    use crate::p2p::smoke::SMOKE_STAGE;

    /// LAUNCH-3: `p2p node --dispatch-stage --input FILE` read any file it
    /// was named and sent it to a peer and the shared store, judged by
    /// nothing. The file is judged by this host's stores, as a value the
    /// command line names, before anything is published or dialled: one not
    /// Open never leaves.
    #[tokio::test]
    async fn a_dispatch_input_is_judged_by_this_hosts_stores_before_it_is_sent() {
        let td = tempfile::tempdir().unwrap();
        let ward = td.path().join("ward");
        let open = td.path().join("open");
        for (dir, text) in [(&ward, "restricted"), (&open, "open")] {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(dir.join("in.txt"), text).unwrap();
        }
        let judge = crate::custody::gate::testing::RuleJudge::new();
        judge.restrict(ward.display().to_string());
        let _judged = crate::custody::gate::judge_launches_by(judge.clone());
        let key = std::sync::Arc::new(crate::p2p::crypto::KeyPair::generate());
        let node = crate::p2p::node::MeshNode::bind(
            "127.0.0.1:0".parse().unwrap(),
            key.clone(),
            crate::p2p::registry::PeerRegistry::load(&td.path().join("peers.json")).unwrap(),
            crate::p2p::node::NodeCapabilities {
                worker: false,
                scheduler: true,
            },
            None,
            false,
        )
        .await
        .unwrap();
        let store = td.path().join("store");
        let objects = crate::p2p::objects::MeshObjects::new(
            crate::framework::object_store::ObjectStore::filesystem(&store),
            td.path().join("chunks"),
        );
        let mut registry = crate::framework::Catalog::new();
        crate::p2p::smoke::register(&mut registry);
        let dispatch = |input: std::path::PathBuf| NodeDispatch {
            stage: SMOKE_STAGE.into(),
            input,
            to: "no-such-peer".into(),
            out: None,
            timeout: std::time::Duration::from_secs(5),
        };

        let err = run_node_dispatch(
            &node,
            &objects,
            &registry,
            &key,
            &dispatch(ward.join("in.txt")),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("is not Open by this host's stores"), "{err}");
        assert!(
            std::fs::read_dir(&store).map_or(true, |mut entries| entries.next().is_none()),
            "nothing was published"
        );

        // An open file gets past the judge (and fails on the peer it names,
        // which is not there).
        let err = run_node_dispatch(
            &node,
            &objects,
            &registry,
            &key,
            &dispatch(open.join("in.txt")),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(!err.contains("not Open"), "{err}");
        assert!(
            judge.judged().iter().any(|(origin, value)| {
                *origin == crate::custody::Origin::LaunchOptions
                    && value
                        .as_str()
                        .is_some_and(|path| path.ends_with("open/in.txt"))
            }),
            "the input was judged: {:?}",
            judge.judged()
        );
        node.shutdown(std::time::Duration::from_secs(1)).await;
    }
}
