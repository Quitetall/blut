// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut p2p` — key management, peer registry, serve/connect, smoke probe.
//!
//! Split out of the former single-file `cli.rs`; mounted as a child of
//! the `cli` module and glob-imported back, so `super::*` (the shared
//! imports, the other submodules' items, and the mod.rs helpers)
//! resolves exactly as it did inline.

use super::*;

/// `blut p2p` subcommands. Behind the `p2p` feature.
#[cfg(feature = "p2p")]
#[derive(Subcommand, Debug)]
// Parsed once per process; `Node` carries every mesh flag.
#[allow(clippy::large_enum_variant)]
pub(super) enum P2pCommand {
    /// Create and show this machine's peer identity key.
    Keys {
        #[command(subcommand)]
        cmd: P2pKeysCommand,
    },
    /// Run a coordinator that accepts worker peers, until Ctrl-C.
    ///
    /// Binds a QUIC server and holds the peer registry; workers connect to
    /// this address. `p2p node` does both roles in one process.
    Serve {
        /// Listen address (host:port). 0.0.0.0:9320 by default.
        #[arg(long, default_value = "0.0.0.0:9320")]
        addr: String,
        /// Identity key file (defaults to the standard p2p key path).
        #[arg(long)]
        key: Option<std::path::PathBuf>,
        /// Smoke test: accept one worker, send it this built-in stage over the
        /// full data path, print the verified output and exit. Use `p2p-echo`
        /// for connectivity.
        #[arg(long)]
        smoke_stage: Option<String>,
        /// Text payload for `--smoke-stage` (default: "hello p2p world").
        #[arg(long)]
        smoke_input: Option<String>,
    },
    /// Run a worker that runs a coordinator's stages until it disconnects.
    Connect {
        /// Coordinator address (host:port).
        coordinator: String,
        /// The coordinator's public key (the `pubkey` line, hex), which
        /// verifies its tasks and seals the results. `blut p2p keys show` on
        /// the coordinator prints it.
        #[arg(long)]
        coordinator_pubkey: String,
        /// Identity key file (defaults to the standard p2p key path).
        #[arg(long)]
        key: Option<std::path::PathBuf>,
    },
    /// Run a mesh node: server, worker and scheduler in one, until Ctrl-C.
    ///
    /// Replaces the separate `serve` (coordinator) and `connect` (worker).
    Node {
        /// Listen address (host:port). 0.0.0.0:9320 by default.
        #[arg(long, default_value = "0.0.0.0:9320")]
        listen: String,
        /// Seed peers to dial on start, as `addr@pubkey-hex` (repeatable).
        #[arg(long = "seed")]
        seeds: Vec<String>,
        /// Don't accept + run dispatched tasks (a scheduler-only node).
        #[arg(long, default_value_t = false)]
        no_worker: bool,
        /// Don't dispatch tasks to peers (a worker-only node, e.g. a k8s pool).
        #[arg(long, default_value_t = false)]
        no_scheduler: bool,
        /// Accept older peers that present no client certificate (for one
        /// transition release).
        #[arg(long, default_value_t = false)]
        allow_legacy_peers: bool,
        /// Run REAL dispatched stages (not just the smoke echo): the pubkey (hex,
        /// the `pubkey` line of `blut p2p keys show`) of the submitter whose
        /// signed stages this worker runs. That covers the stages its `recipe
        /// run --launcher p2p` sends (registered cookbook stages that declare
        /// they may leave its machine, from a submitter running the same code
        /// identity) and `--dispatch-stage`. Without it, the worker runs only
        /// the connectivity smoke runner and refuses stages.
        #[arg(long)]
        coordinator_pubkey: Option<String>,
        /// Stages this worker runs at once for `recipe run --launcher p2p`
        /// (default: the CPU count, at most 16). Each is also admitted against
        /// free memory, as a local run of the stage would be.
        #[arg(long)]
        max_tasks: Option<usize>,
        /// Identity key file (defaults to the standard p2p key path).
        #[arg(long)]
        key: Option<std::path::PathBuf>,
        /// Probe the mesh and exit instead of running: dial every seed, let
        /// gossip find the rest for `--discover-secs`, dispatch one signed
        /// connectivity task to every connected peer (seeds and learned ones),
        /// verify each signed reply, print one line per peer, and exit 0 only
        /// if every seed connected and every peer answered.
        #[arg(long, default_value_t = false)]
        probe: bool,
        /// The address to advertise for this node in gossip (host:port). Needed
        /// behind NAT or a port forward whose public port differs from the
        /// listen port. Default: the listen address; a wildcard listen address
        /// is advertised as "my listen port at the IP you see me on".
        #[arg(long)]
        advertise: Option<String>,
        /// Don't exchange peer addresses (gossip): know only the seeds.
        #[arg(long, default_value_t = false)]
        no_gossip: bool,
        /// Seconds between gossip pushes to every connected peer (a push also
        /// goes to each new connection immediately).
        #[arg(long, default_value_t = 30)]
        gossip_interval: u64,
        /// Stop dialing learned peers once this many are connected.
        #[arg(long, default_value_t = 32)]
        max_peers: usize,
        /// With `--probe` / `--dispatch-stage`: seconds to let gossip learn
        /// and connect peers before acting (ends early once every known peer
        /// is connected).
        #[arg(long, default_value_t = 5)]
        discover_secs: u64,
        /// The content-addressed store stage data is published to and served
        /// from: a directory, or a `file://` / `s3://bucket/prefix` URL (URLs
        /// need the `s3` feature). Default: `<data_dir>/p2p/shared-cache`, a
        /// local directory; nodes need not share it, objects move over the
        /// mesh.
        #[arg(long)]
        shared_store: Option<String>,
        /// Largest object (MiB) this node fetches from a peer.
        #[arg(long, default_value_t = 2048)]
        max_object_mb: u64,
        /// Dispatch a real stage over the mesh and exit: publish `--input`,
        /// send a signed task to `--to`, which fetches the input from this node,
        /// runs the stage and returns a signed result; then fetch and verify
        /// the output. Only the built-in `p2p-echo` (UTF-8 text in, uppercase
        /// out) can be built from a file here.
        #[arg(long, requires_all = ["input", "to"])]
        dispatch_stage: Option<String>,
        /// Input file for `--dispatch-stage` (UTF-8 text for `p2p-echo`).
        #[arg(long)]
        input: Option<std::path::PathBuf>,
        /// The peer to dispatch to: a peer id (or unique prefix) of a connected
        /// or learned peer, or `addr@pubkey-hex`.
        #[arg(long)]
        to: Option<String>,
        /// Write the verified output here (otherwise only its size and hash
        /// are printed).
        #[arg(long)]
        out: Option<std::path::PathBuf>,
        /// Bound on the worker's input fetch + stage run, and on the output
        /// fetch, in seconds.
        #[arg(long, default_value_t = 600)]
        timeout_secs: u64,
        /// Serve the cluster this machine joined with `blut cluster join`: dial
        /// its seed and run the stages it submits (its key is the default
        /// `--coordinator-pubkey`).
        #[arg(long, default_value_t = false)]
        cluster: bool,
    },
    /// List, trust and remove known peers.
    Peers {
        #[command(subcommand)]
        cmd: P2pPeersCommand,
    },
}

#[cfg(feature = "p2p")]
#[derive(Subcommand, Debug)]
pub(super) enum P2pKeysCommand {
    /// Create an identity key pair; an existing one is kept unless `--force`.
    Generate {
        /// Key file (defaults to the standard peer key path).
        #[arg(long)]
        key: Option<std::path::PathBuf>,
        /// Overwrite an existing key file.
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Print the new key's peer id and public key as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Print this machine's public key and peer id, to share with peers.
    Show {
        /// Key file (defaults to the standard peer key path).
        #[arg(long)]
        key: Option<std::path::PathBuf>,
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[cfg(feature = "p2p")]
#[derive(Subcommand, Debug)]
pub(super) enum P2pPeersCommand {
    /// List known peers: id, trust, reputation and capabilities.
    List {
        /// Print them as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Set a peer's trust: anonymous, registered or trusted.
    Trust {
        /// Peer id (hex, or unique prefix), or the peer's whole `pubkey` line
        /// from `blut p2p keys show` (128 hex), which also adds a peer this
        /// machine has only dialed or learned by gossip: the mesh registers a
        /// peer only when it connects in, or once it ran a stage for this
        /// machine.
        id: String,
        /// New trust level.
        level: String,
    },
    /// Remove a peer from the registry.
    Remove {
        /// Peer id (hex, or unique prefix).
        id: String,
    },
}

// ── P2P CLI (behind the `p2p` feature) ───────────────────────────────────────

#[cfg(feature = "p2p")]
pub(super) mod p2p_cli {
    use super::*;
    use crate::p2p::crypto::KeyPair;
    use crate::p2p::peer::PeerId;
    use crate::p2p::registry::PeerRegistry;
    use crate::p2p::trust::TrustLevel;

    /// Default identity key path: `<data_dir>/p2p/identity.key`.
    pub fn default_key_path() -> Result<std::path::PathBuf> {
        Ok(paths::data_dir()?.join("p2p").join("identity.key"))
    }

    /// Default peer-registry path: `<data_dir>/p2p/peers.json`.
    pub fn default_registry_path() -> Result<std::path::PathBuf> {
        Ok(paths::data_dir()?.join("p2p").join("peers.json"))
    }

    /// Load the identity keypair from `path` (64-byte file), or error if absent.
    pub fn load_keypair(path: &std::path::Path) -> Result<KeyPair> {
        let bytes = std::fs::read(path).with_context(|| {
            format!(
                "read identity key {} (run `blut p2p keys generate`)",
                path.display()
            )
        })?;
        let arr: [u8; 64] = bytes
            .as_slice()
            .try_into()
            .map_err(|_| anyhow!("identity key {} is not 64 bytes", path.display()))?;
        Ok(KeyPair::from_bytes(&arr))
    }

    /// Parse a trust level from a CLI string.
    pub fn parse_trust(s: &str) -> Result<TrustLevel> {
        match s.to_lowercase().as_str() {
            "anonymous" => Ok(TrustLevel::Anonymous),
            "registered" => Ok(TrustLevel::Registered),
            "trusted" => Ok(TrustLevel::Trusted),
            other => Err(anyhow!(
                "unknown trust level '{other}' (anonymous|registered|trusted)"
            )),
        }
    }

    /// Resolve a peer id from a hex string or unique prefix in the registry.
    /// Case-insensitive (PeerId displays lowercase hex; the user may paste any
    /// case).
    pub fn resolve_peer_id(reg: &PeerRegistry, prefix: &str) -> Result<PeerId> {
        let needle = prefix.to_lowercase();
        let matches: Vec<_> = reg
            .list()
            .into_iter()
            .filter(|p| p.id.to_string().to_lowercase().starts_with(&needle))
            .collect();
        match matches.as_slice() {
            [one] => Ok(one.id.clone()),
            [] => Err(anyhow!("no peer matches '{prefix}'")),
            _ => Err(anyhow!(
                "'{prefix}' is ambiguous ({} peers match)",
                matches.len()
            )),
        }
    }
}

#[cfg(feature = "p2p")]
pub(super) async fn run_p2p_cmd(mut reg: crate::framework::Catalog, cmd: P2pCommand) -> Result<()> {
    use crate::p2p::crypto::KeyPair;
    use crate::p2p::peer::PeerId;
    use crate::p2p::registry::PeerRegistry;
    use p2p_cli::*;

    // Ship the built-in connectivity probe (`p2p-echo`) so both the dispatching
    // coordinator (`serve --smoke-stage`) and the executing worker (`connect`)
    // can resolve it via find_erased_stage.
    crate::p2p::smoke::register(&mut reg);

    crate::p2p::transport::congestion_from_env().map_err(|e| anyhow!("{e}"))?;
    match cmd {
        P2pCommand::Keys { cmd } => match cmd {
            P2pKeysCommand::Generate { key, force, json } => {
                let path = key.map(Ok).unwrap_or_else(default_key_path)?;
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                let kp = KeyPair::generate();
                // Write the SECRET key atomically with 0600 set AT CREATION (so
                // it is never momentarily world-readable). `create_new` is the
                // atomic refuse-to-overwrite — no exists()/write TOCTOU.
                use std::io::Write as _;
                let mut opts = std::fs::OpenOptions::new();
                opts.write(true);
                if force {
                    opts.create(true).truncate(true);
                } else {
                    opts.create_new(true);
                }
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    opts.mode(0o600);
                }
                let mut f = opts.open(&path).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::AlreadyExists {
                        anyhow!(
                            "identity key already exists at {} (pass --force to overwrite)",
                            path.display()
                        )
                    } else {
                        anyhow!("open identity key {}: {e}", path.display())
                    }
                })?;
                f.write_all(&kp.to_bytes())
                    .with_context(|| format!("write identity key {}", path.display()))?;
                // Durable before we print success — the key is the only copy.
                f.sync_all()
                    .with_context(|| format!("fsync identity key {}", path.display()))?;
                let pid = PeerId::from_pubkey(&kp.verifying);
                if json {
                    return json_out::emit(
                        "blut.peer-key/v1",
                        serde_json::json!({
                            "peer_id": pid.to_string(),
                            "pubkey": p2p_pubkey_hex(&kp),
                            "key_file": path,
                        }),
                    );
                }
                println!("identity written to {}", path.display());
                println!("peer id   {pid}");
                println!("pubkey    {}", p2p_pubkey_hex(&kp));
                Ok(())
            }
            P2pKeysCommand::Show { key, json } => {
                let path = key.map(Ok).unwrap_or_else(default_key_path)?;
                let kp = load_keypair(&path)?;
                let pid = PeerId::from_pubkey(&kp.verifying);
                if json {
                    return json_out::emit(
                        "blut.peer-key/v1",
                        serde_json::json!({
                            "peer_id": pid.to_string(),
                            "pubkey": p2p_pubkey_hex(&kp),
                            "key_file": path,
                        }),
                    );
                }
                println!("peer id   {pid}");
                println!("pubkey    {}", p2p_pubkey_hex(&kp));
                println!(
                    "(share the pubkey with peers: `blut p2p connect <coord> --coordinator-pubkey <hex>`)"
                );
                Ok(())
            }
        },
        P2pCommand::Serve {
            addr,
            key,
            smoke_stage,
            smoke_input,
        } => {
            let path = key.map(Ok).unwrap_or_else(default_key_path)?;
            let kp = std::sync::Arc::new(load_keypair(&path)?);
            match smoke_stage {
                Some(stage) => {
                    let input = smoke_input.unwrap_or_else(|| "hello p2p world".to_string());
                    run_p2p_smoke_serve(addr, kp, &reg, stage, input).await
                }
                None => run_p2p_serve(addr, kp).await,
            }
        }
        P2pCommand::Connect {
            coordinator,
            coordinator_pubkey,
            key,
        } => {
            let path = key.map(Ok).unwrap_or_else(default_key_path)?;
            let kp = load_keypair(&path)?;
            run_p2p_connect(&reg, coordinator, coordinator_pubkey, kp).await
        }
        P2pCommand::Node {
            listen,
            seeds,
            no_worker,
            no_scheduler,
            allow_legacy_peers,
            coordinator_pubkey,
            max_tasks,
            key,
            probe,
            advertise,
            no_gossip,
            gossip_interval,
            max_peers,
            discover_secs,
            shared_store,
            max_object_mb,
            dispatch_stage,
            input,
            to,
            out,
            timeout_secs,
            cluster,
        } => {
            let path = key.map(Ok).unwrap_or_else(default_key_path)?;
            let kp = std::sync::Arc::new(load_keypair(&path)?);
            let (seeds, coordinator_pubkey) = if cluster {
                with_membership(seeds, coordinator_pubkey)?
            } else {
                (seeds, coordinator_pubkey)
            };
            if (probe || dispatch_stage.is_some()) && no_scheduler {
                return Err(anyhow!(
                    "--probe and --dispatch-stage dispatch tasks, so they need the scheduler \
                     capability; drop --no-scheduler"
                ));
            }
            if probe && dispatch_stage.is_some() {
                return Err(anyhow!("use --probe or --dispatch-stage, not both"));
            }
            let dispatch = match dispatch_stage {
                Some(stage) => Some(NodeDispatch {
                    stage,
                    input: input.ok_or_else(|| anyhow!("--dispatch-stage needs --input"))?,
                    to: to.ok_or_else(|| anyhow!("--dispatch-stage needs --to"))?,
                    out,
                    timeout: std::time::Duration::from_secs(timeout_secs.max(1)),
                }),
                None => None,
            };
            let opts = NodeOptions {
                listen,
                seeds,
                worker: !no_worker,
                scheduler: !no_scheduler,
                allow_legacy: allow_legacy_peers,
                coordinator_pubkey,
                max_tasks,
                probe,
                advertise,
                gossip: !no_gossip,
                gossip_interval: std::time::Duration::from_secs(gossip_interval.max(1)),
                max_peers: max_peers.max(1),
                discover: std::time::Duration::from_secs(discover_secs),
                shared_store,
                max_object_bytes: max_object_mb.max(1).saturating_mul(1024 * 1024),
                dispatch,
            };
            run_p2p_node(reg, opts, kp).await
        }
        P2pCommand::Peers { cmd } => {
            let reg_path = default_registry_path()?;
            let mut registry =
                PeerRegistry::load(&reg_path).map_err(|e| anyhow!("load peer registry: {e}"))?;
            match cmd {
                P2pPeersCommand::List { json } => {
                    if json {
                        let arr: Vec<_> = registry
                            .list()
                            .into_iter()
                            .map(|p| {
                                serde_json::json!({
                                    "id": p.id.to_string(),
                                    "trust": p.trust.label(),
                                    "reputation": p.reputation,
                                    "tasks_completed": p.tasks_completed,
                                    "tasks_failed": p.tasks_failed,
                                })
                            })
                            .collect();
                        json_out::emit_list("blut.peers/v1", "peers", &arr)?;
                    } else {
                        let peers = registry.list();
                        if peers.is_empty() {
                            println!("(no peers registered)");
                        }
                        for p in peers {
                            println!(
                                "{}  trust={:<10} rep={:.2}  ok={} fail={}",
                                p.id.short(),
                                p.trust.label(),
                                p.reputation,
                                p.tasks_completed,
                                p.tasks_failed
                            );
                        }
                    }
                    Ok(())
                }
                P2pPeersCommand::Trust { id, level } => {
                    let lvl = parse_trust(&level)?;
                    let pid = match resolve_peer_id(&registry, &id) {
                        Ok(pid) => pid,
                        Err(_) if id.trim().len() == 128 => {
                            let info = peer_from_pubkey_line(id.trim(), lvl)?;
                            let pid = info.id.clone();
                            if registry.get(&pid).is_none() {
                                registry.upsert(info);
                                println!("added {}", pid.short());
                            }
                            pid
                        }
                        Err(e) => return Err(e),
                    };
                    if registry.set_trust(&pid, lvl) {
                        registry.save().map_err(|e| anyhow!("save registry: {e}"))?;
                        println!("set {} trust = {}", pid.short(), lvl.label());
                        // Below ADVERT_TRUST the peer no longer speaks for a
                        // node identity (PARTICIPATION.md P9).
                        if lvl.level() < crate::p2p::node::ADVERT_TRUST.level() {
                            crate::cli::p2p::unbind(&pid);
                        }
                        Ok(())
                    } else {
                        Err(anyhow!("peer {} not found", pid.short()))
                    }
                }
                P2pPeersCommand::Remove { id } => {
                    let pid = resolve_peer_id(&registry, &id)?;
                    if registry.remove(&pid) {
                        registry.save().map_err(|e| anyhow!("save registry: {e}"))?;
                        println!("removed {}", pid.short());
                        crate::cli::p2p::unbind(&pid);
                        Ok(())
                    } else {
                        Err(anyhow!("peer {} not found", pid.short()))
                    }
                }
            }
        }
    }
}

/// Drop the node identities `pid` is bound to in the run history, so
/// another trusted peer (the same machine under a rotated key) can take
/// them (PARTICIPATION.md P9).
#[cfg(feature = "p2p")]
fn unbind(pid: &crate::p2p::peer::PeerId) {
    match crate::broker::history::unbind_peer(&pid.to_string()) {
        Ok(0) => {}
        Ok(n) => println!("dropped {n} node binding(s) of {}", pid.short()),
        Err(e) => eprintln!("warning: node bindings of {}: {e}", pid.short()),
    }
}

/// `p2p node --cluster`: add the seed `blut cluster join` recorded to `seeds`, and
/// accept stages from it unless `--coordinator-pubkey` names a submitter.
#[cfg(feature = "p2p")]
fn with_membership(
    mut seeds: Vec<String>,
    coordinator_pubkey: Option<String>,
) -> Result<(Vec<String>, Option<String>)> {
    let membership = crate::p2p::cluster::read_membership(&paths::data_dir()?)
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| {
            anyhow!(
                "--cluster: this machine is not in a cluster (run `blut cluster join ADDR@PUBKEY`)"
            )
        })?;
    if !seeds.contains(&membership.seed) {
        seeds.push(membership.seed.clone());
    }
    let coordinator = coordinator_pubkey.or_else(|| Some(membership.seed_key_hex().to_string()));
    Ok((seeds, coordinator))
}

/// A registry entry for the peer whose `pubkey` line (128 hex: Ed25519 ‖
/// X25519, as `blut p2p keys show` prints it) is `line`.
#[cfg(feature = "p2p")]
pub(super) fn peer_from_pubkey_line(
    line: &str,
    trust: crate::p2p::trust::TrustLevel,
) -> Result<crate::p2p::peer::PeerInfo> {
    let mut bytes = [0u8; 64];
    faster_hex::hex_decode(line.as_bytes(), &mut bytes)
        .map_err(|e| anyhow!("pubkey line hex: {e}"))?;
    let ed: [u8; 32] = bytes[..32].try_into().expect("32 bytes");
    let x: [u8; 32] = bytes[32..].try_into().expect("32 bytes");
    let verifying = ed25519_dalek::VerifyingKey::from_bytes(&ed)
        .map_err(|e| anyhow!("pubkey line: invalid Ed25519 key: {e}"))?;
    Ok(crate::p2p::peer::PeerInfo::new(
        verifying,
        x25519_dalek::PublicKey::from(x),
        trust,
        crate::p2p::peer::PeerCapabilities::default(),
    ))
}

/// Hex-encode a keypair's public bytes (64 = Ed25519 ‖ X25519) for sharing.
#[cfg(feature = "p2p")]
pub(super) fn p2p_pubkey_hex(kp: &crate::p2p::crypto::KeyPair) -> String {
    let mut pubbytes = [0u8; 64];
    pubbytes[..32].copy_from_slice(kp.verifying.as_bytes());
    pubbytes[32..].copy_from_slice(kp.x25519_public.as_bytes());
    faster_hex::hex_string(&pubbytes)
}

/// Run as a coordinator: bind the QUIC server, accept peers, hold the registry.
#[cfg(feature = "p2p")]
pub(super) async fn run_p2p_serve(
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
pub(super) fn connect_hint(bound: std::net::SocketAddr) -> String {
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
pub(super) async fn run_p2p_smoke_serve(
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
pub(super) async fn run_p2p_connect(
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
pub(super) async fn resolve_coordinator(coordinator: &str) -> Result<std::net::SocketAddr> {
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
pub(super) fn clone_keypair(kp: &crate::p2p::crypto::KeyPair) -> crate::p2p::crypto::KeyPair {
    crate::p2p::crypto::KeyPair::from_bytes(&kp.to_bytes())
}

/// Parse a `--seed` spec `addr@ed25519-pubkey-hex` into its parts (the pubkey
/// pins the peer's TLS identity when dialing, A1).
#[cfg(feature = "p2p")]
pub(super) fn parse_seed(spec: &str) -> Result<(std::net::SocketAddr, [u8; 32])> {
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
async fn probe_peer(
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
struct SmokeRunner {
    keypair: std::sync::Arc<crate::p2p::crypto::KeyPair>,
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

/// `p2p node --dispatch-stage` parameters.
#[cfg(feature = "p2p")]
#[derive(Debug)]
pub(super) struct NodeDispatch {
    stage: String,
    input: std::path::PathBuf,
    to: String,
    out: Option<std::path::PathBuf>,
    timeout: std::time::Duration,
}

/// Everything `p2p node` was asked to do.
#[cfg(feature = "p2p")]
#[derive(Debug)]
pub(super) struct NodeOptions {
    listen: String,
    seeds: Vec<String>,
    worker: bool,
    scheduler: bool,
    allow_legacy: bool,
    coordinator_pubkey: Option<String>,
    max_tasks: Option<usize>,
    probe: bool,
    advertise: Option<String>,
    gossip: bool,
    gossip_interval: std::time::Duration,
    max_peers: usize,
    discover: std::time::Duration,
    shared_store: Option<String>,
    max_object_bytes: u64,
    dispatch: Option<NodeDispatch>,
}

/// Decode an Ed25519 key given as 64 hex, or as the whole 128-hex `pubkey`
/// line of `blut p2p keys show` (Ed25519 ‖ X25519; the first half is used).
#[cfg(feature = "p2p")]
fn parse_ed25519_hex(what: &str, hex: &str) -> Result<ed25519_dalek::VerifyingKey> {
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
pub(super) fn open_node_store(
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
pub(super) async fn resolve_advertise(spec: &str) -> Result<std::net::SocketAddr> {
    resolve_coordinator(spec)
        .await
        .with_context(|| format!("--advertise '{spec}'"))
}

/// One line describing the mesh view, for the status log.
#[cfg(feature = "p2p")]
pub(super) fn mesh_view_line(view: &[crate::p2p::node::MeshPeerView]) -> String {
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
pub(super) async fn discover(node: &crate::p2p::node::MeshNode, window: std::time::Duration) {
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
pub(super) async fn run_p2p_node(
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
async fn resolve_dispatch_target(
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

/// `p2p node --dispatch-stage`: one real stage over the mesh, data included.
#[cfg(feature = "p2p")]
async fn run_node_dispatch(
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
    let text = std::fs::read_to_string(&d.input)
        .with_context(|| format!("read --input {} (UTF-8 text)", d.input.display()))?;
    let (peer, conn, key) = resolve_dispatch_target(node, &d.to).await?;

    // Bundle from a private copy so the artifact root holds only the input.
    let src = tempfile::tempdir().context("dispatch src dir")?;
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
mod p2p_cli_tests {
    use super::{Cli, Command, P2pCommand, P2pKeysCommand, P2pPeersCommand};
    use clap::Parser;

    fn p2p_of(argv: &[&str]) -> P2pCommand {
        match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::P2p { cmd }) => cmd,
            other => panic!("expected p2p, got {other:?}"),
        }
    }

    #[test]
    fn keys_generate_parses() {
        match p2p_of(&["blut", "p2p", "keys", "generate", "--force"]) {
            P2pCommand::Keys {
                cmd: P2pKeysCommand::Generate { force, .. },
            } => assert!(force),
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn serve_defaults_addr() {
        match p2p_of(&["blut", "p2p", "serve"]) {
            P2pCommand::Serve { addr, .. } => assert_eq!(addr, "0.0.0.0:9320"),
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn node_parses_capabilities_and_seeds() {
        match p2p_of(&[
            "blut",
            "p2p",
            "node",
            "--listen",
            "0.0.0.0:9999",
            "--no-scheduler",
            "--seed",
            "1.2.3.4:9320@abcd",
            "--seed",
            "5.6.7.8:9320@ef01",
        ]) {
            P2pCommand::Node {
                listen,
                seeds,
                no_worker,
                no_scheduler,
                allow_legacy_peers,
                ..
            } => {
                assert_eq!(listen, "0.0.0.0:9999");
                assert_eq!(seeds.len(), 2);
                assert!(!no_worker);
                assert!(no_scheduler, "--no-scheduler set");
                assert!(!allow_legacy_peers);
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn node_defaults_are_full_peer() {
        match p2p_of(&["blut", "p2p", "node"]) {
            P2pCommand::Node {
                listen,
                no_worker,
                no_scheduler,
                ..
            } => {
                assert_eq!(listen, "0.0.0.0:9320");
                assert!(!no_worker && !no_scheduler, "default = worker + scheduler");
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn node_parses_gossip_and_dispatch_flags() {
        match p2p_of(&[
            "blut",
            "p2p",
            "node",
            "--advertise",
            "203.0.113.9:40000",
            "--gossip-interval",
            "5",
            "--max-peers",
            "4",
            "--shared-store",
            "/srv/store",
            "--dispatch-stage",
            "p2p-echo",
            "--input",
            "in.txt",
            "--to",
            "abcd",
        ]) {
            P2pCommand::Node {
                advertise,
                no_gossip,
                gossip_interval,
                max_peers,
                shared_store,
                dispatch_stage,
                input,
                to,
                discover_secs,
                ..
            } => {
                assert_eq!(advertise.as_deref(), Some("203.0.113.9:40000"));
                assert!(!no_gossip, "gossip is on by default");
                assert_eq!(gossip_interval, 5);
                assert_eq!(max_peers, 4);
                assert_eq!(shared_store.as_deref(), Some("/srv/store"));
                assert_eq!(dispatch_stage.as_deref(), Some("p2p-echo"));
                assert_eq!(input.unwrap().to_str(), Some("in.txt"));
                assert_eq!(to.as_deref(), Some("abcd"));
                assert_eq!(discover_secs, 5);
            }
            other => panic!("got {other:?}"),
        }
        // --dispatch-stage without --input / --to does not parse.
        assert!(
            Cli::try_parse_from(["blut", "p2p", "node", "--dispatch-stage", "p2p-echo"]).is_err()
        );
    }

    #[test]
    fn connect_requires_pubkey() {
        // Missing --coordinator-pubkey must fail to parse.
        assert!(Cli::try_parse_from(["blut", "p2p", "connect", "1.2.3.4:9320"]).is_err());
        // With it, parses.
        match p2p_of(&[
            "blut",
            "p2p",
            "connect",
            "1.2.3.4:9320",
            "--coordinator-pubkey",
            "deadbeef",
        ]) {
            P2pCommand::Connect {
                coordinator,
                coordinator_pubkey,
                ..
            } => {
                assert_eq!(coordinator, "1.2.3.4:9320");
                assert_eq!(coordinator_pubkey, "deadbeef");
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn peers_subcommands_parse() {
        match p2p_of(&["blut", "p2p", "peers", "list", "--json"]) {
            P2pCommand::Peers {
                cmd: P2pPeersCommand::List { json },
            } => assert!(json),
            other => panic!("got {other:?}"),
        }
        match p2p_of(&["blut", "p2p", "peers", "trust", "abc123", "trusted"]) {
            P2pCommand::Peers {
                cmd: P2pPeersCommand::Trust { id, level },
            } => {
                assert_eq!(id, "abc123");
                assert_eq!(level, "trusted");
            }
            other => panic!("got {other:?}"),
        }
    }

    #[test]
    fn trust_level_parses() {
        use super::p2p_cli::parse_trust;
        use crate::p2p::trust::TrustLevel;
        assert_eq!(parse_trust("trusted").unwrap(), TrustLevel::Trusted);
        assert_eq!(parse_trust("ANONYMOUS").unwrap(), TrustLevel::Anonymous);
        assert!(parse_trust("bogus").is_err());
    }

    #[test]
    fn keypair_file_roundtrips_and_is_0600() {
        // generate (atomic create_new + 0600) → load → same identity. Then a
        // second generate without --force must refuse.
        use super::p2p_cli::load_keypair;
        use crate::p2p::crypto::KeyPair;
        use crate::p2p::peer::PeerId;
        let td = tempfile::tempdir().unwrap();
        let path = td.path().join("p2p/identity.key");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();

        let kp = KeyPair::generate();
        // Mirror the CLI's atomic 0600 write.
        use std::io::Write as _;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        opts.open(&path).unwrap().write_all(&kp.to_bytes()).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "secret key must be owner-only");
        }

        let loaded = load_keypair(&path).unwrap();
        assert_eq!(
            PeerId::from_pubkey(&loaded.verifying),
            PeerId::from_pubkey(&kp.verifying),
            "loaded identity matches generated"
        );

        // create_new on an existing path is the atomic refuse-overwrite.
        let mut opts2 = std::fs::OpenOptions::new();
        opts2.write(true).create_new(true);
        assert_eq!(
            opts2.open(&path).unwrap_err().kind(),
            std::io::ErrorKind::AlreadyExists
        );
    }
}

#[cfg(all(test, feature = "p2p"))]
mod tests {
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
        let peers =
            crate::p2p::registry::PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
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
}
