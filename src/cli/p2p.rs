// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut p2p` — key management, peer registry, serve/connect, smoke probe.
//!
//! Split out of the former single-file `cli.rs`; mounted as a child of
//! the `cli` module and glob-imported back, so `super::*` (the shared
//! imports, the other submodules' items, and the mod.rs helpers)
//! resolves exactly as it did inline.

use super::*;

mod node_cmd;
mod serve;

pub(in crate::cli) use node_cmd::*;
pub(in crate::cli) use serve::*;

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
    /// Replace the identity key with a new one, signed over by the old one.
    ///
    /// The old key signs a statement handing this machine's node identity to
    /// the new key, kept beside the key file. Restarted, `blut p2p node`
    /// presents it to every peer it connects to, and a peer that knew the old
    /// key gives the new one its trust and node and retires the old one.
    Rotate {
        /// Key file (defaults to the standard peer key path).
        #[arg(long)]
        key: Option<std::path::PathBuf>,
        /// Print the result as JSON.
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
    /// Accept a node's new key by hand, as if its old key had signed it over.
    ///
    /// The new key takes the old key's trust and node bindings, and the old
    /// key is retired. `blut cluster status` and `blut doctor` print this
    /// command, with the fingerprint left for you to fill in, for a refused
    /// new key whose valid statement the node's own key signed, while this
    /// machine's registry holds the new key at `registered` or more; for any
    /// other refused key you give its pubkey line yourself.
    /// Run `blut p2p keys show` on that machine itself and give the
    /// fingerprint it prints with `--fingerprint`. The fingerprint covers
    /// both halves of the pubkey line (the Ed25519 key and the X25519 key
    /// inputs are sealed to): one that does not match is refused, and so is
    /// a line whose X25519 key differs from the one registered here for the
    /// same key. Run it while this machine's `p2p node` is stopped, or
    /// restart the node after.
    Rotate {
        /// The old key: peer id (hex, or unique prefix).
        old: String,
        /// The new key: its whole `pubkey` line from `blut p2p keys show`
        /// (128 hex), or the peer id (or unique prefix) of a registered peer.
        new: String,
        /// The new key's whole fingerprint (64 hex), as `blut p2p keys show`
        /// prints it on that machine (not its peer id). Required, and it
        /// must match.
        #[arg(long)]
        fingerprint: String,
        /// Print the result as JSON.
        #[arg(long)]
        json: bool,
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
                            "fingerprint": kp.fingerprint(),
                            "pubkey": p2p_pubkey_hex(&kp),
                            "key_file": path,
                        }),
                    );
                }
                println!("identity written to {}", path.display());
                println!("peer id      {pid}");
                println!("fingerprint  {}", kp.fingerprint());
                println!("pubkey       {}", p2p_pubkey_hex(&kp));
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
                            "fingerprint": kp.fingerprint(),
                            "pubkey": p2p_pubkey_hex(&kp),
                            "key_file": path,
                        }),
                    );
                }
                println!("peer id      {pid}");
                println!("fingerprint  {}", kp.fingerprint());
                println!("pubkey       {}", p2p_pubkey_hex(&kp));
                println!(
                    "(share the pubkey with peers: `blut p2p connect <coord> --coordinator-pubkey <hex>`)"
                );
                Ok(())
            }
            P2pKeysCommand::Rotate { key, json } => {
                let path = key.map(Ok).unwrap_or_else(default_key_path)?;
                rotate_identity_key(&path, json)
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
            // Presented to every peer this node connects to (P11).
            let key_rotations =
                crate::p2p::rotation::presented_chain(&path, &kp).unwrap_or_else(|e| {
                    eprintln!("warning: {e}");
                    Vec::new()
                });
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
                key_rotations,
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
                        for (id, r) in registry.retired_keys() {
                            println!(
                                "{}  retired: rotated to {} (node {}, generation {})",
                                id.short(),
                                r.successor.short(),
                                if r.node.is_empty() {
                                    "-".into()
                                } else {
                                    crate::p2p::peer_text::escape(&r.node)
                                },
                                r.seq
                            );
                        }
                    }
                    Ok(())
                }
                P2pPeersCommand::Rotate {
                    old,
                    new,
                    fingerprint,
                    json,
                } => rotate_peer_by_hand(&mut registry, &old, &new, &fingerprint, json),
                P2pPeersCommand::Trust { id, level } => {
                    let lvl = parse_trust(&level)?;
                    let pid = match resolve_peer_id(&registry, &id) {
                        Ok(pid) => pid,
                        Err(_) if id.trim().len() == 128 => {
                            let info = peer_from_pubkey_line(id.trim(), lvl)?;
                            let pid = info.id.clone();
                            if let Some(r) = registry.retired(&pid) {
                                return Err(anyhow!(
                                    "{} was retired by a key rotation to {}; to accept it again, \
                                     run `blut p2p peers rotate {} {}`",
                                    pid.short(),
                                    r.successor.short(),
                                    r.successor,
                                    id.trim()
                                ));
                            }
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

/// `blut p2p keys rotate`: a new identity key, signed over by the old one
/// for this machine's node identity (PARTICIPATION.md P11). The membership
/// `blut cluster join` recorded follows the new key.
#[cfg(feature = "p2p")]
fn rotate_identity_key(path: &std::path::Path, json: bool) -> Result<()> {
    if !path.is_file() {
        return Err(anyhow!(
            "no identity key at {} to rotate (run `blut p2p keys generate`)",
            path.display()
        ));
    }
    let node = crate::broker::node_identity::local().map_err(|e| anyhow!("node identity: {e}"))?;
    let rotated = crate::p2p::rotation::rotate_key_file(path, &node.id, jiff::Timestamp::now())
        .map_err(|e| anyhow!("rotate {}: {e}", path.display()))?;
    let data_dir = paths::data_dir()?;
    let old_hex = faster_hex::hex_string(&rotated.statement.old_key);
    if let Some(mut m) =
        crate::p2p::cluster::read_membership(&data_dir).map_err(|e| anyhow!("{e}"))?
        && m.pubkey.as_deref() == Some(old_hex.as_str())
    {
        m.peer_id = rotated.new.to_string();
        m.pubkey = Some(faster_hex::hex_string(&rotated.statement.new_key));
        crate::p2p::cluster::write_membership(&data_dir, &m).map_err(|e| anyhow!("{e}"))?;
    }
    if json {
        return json_out::emit(
            "blut.key-rotation/v1",
            serde_json::json!({
                "node": rotated.statement.node,
                "old_peer_id": rotated.old.to_string(),
                "peer_id": rotated.new.to_string(),
                "fingerprint": rotated.statement.new_fingerprint(),
                "pubkey": rotated.new_pubkey_line,
                "generation": rotated.statement.seq,
                "key_file": path,
                "chain_file": rotated.chain_path,
                "restarted": rotated.restarted,
                "resumed": rotated.resumed,
            }),
        );
    }
    if rotated.resumed {
        println!("finished an interrupted rotation");
    }
    if rotated.restarted {
        println!(
            "note: {} did not end at this key (it was replaced without a rotation), so a new \
             chain starts here; peers that only knew an older key must accept this one by hand",
            rotated.chain_path.display()
        );
    }
    println!("node         {}", rotated.statement.node);
    println!("old peer     {} (retired once peers accept)", rotated.old);
    println!("peer id      {}", rotated.new);
    println!("fingerprint  {}", rotated.statement.new_fingerprint());
    println!("pubkey       {}", rotated.new_pubkey_line);
    println!(
        "rotation     generation {} in {}",
        rotated.statement.seq,
        rotated.chain_path.display()
    );
    println!(
        "Restart `blut p2p node` so it serves with the new key. Each peer that knew the old key \
         checks the signed statement when this node connects, gives the new key its trust and \
         node, and retires the old key. A peer that refuses it shows it in `blut cluster status` \
         and `blut doctor`; its owner accepts it by hand with `blut p2p peers rotate`, giving \
         the fingerprint above, read here."
    );
    Ok(())
}

/// `blut p2p peers rotate OLD NEW`: the owner accepts a new key by hand
/// (PARTICIPATION.md P11).
#[cfg(feature = "p2p")]
fn rotate_peer_by_hand(
    registry: &mut crate::p2p::registry::PeerRegistry,
    old: &str,
    new: &str,
    fingerprint: &str,
    json: bool,
) -> Result<()> {
    use crate::p2p::rotation;
    let old_id = p2p_cli::resolve_peer_id(registry, old)?;
    let new = new.trim();
    let new_info = match p2p_cli::resolve_peer_id(registry, new) {
        Ok(id) => registry
            .get(&id)
            .cloned()
            .expect("resolved in the registry"),
        Err(_) if new.len() == 128 => {
            peer_from_pubkey_line(new, crate::p2p::trust::TrustLevel::Anonymous)?
        }
        Err(e) => {
            return Err(anyhow!(
                "{e}: give the new key's whole `pubkey` line (128 hex, `blut p2p keys show` on \
                 that machine)"
            ));
        }
    };
    let bindings = rotation::HistoryBindings::default();
    let accepted = rotation::accept_by_hand(
        registry,
        &old_id,
        new_info,
        fingerprint,
        Some(&bindings),
        jiff::Timestamp::now(),
    )
    .map_err(|e| anyhow!("{e}"))?;
    registry.save().map_err(|e| anyhow!("save registry: {e}"))?;
    let conflicts = rotation::conflicts_path(registry.path());
    let (old_shown, new_shown) = (old_id.to_string(), accepted.current.to_string());
    if let Err(e) = rotation::clear_conflicts(&conflicts, |c| {
        c.claimed == new_shown || (c.bound == old_shown && c.node == accepted.node)
    }) {
        eprintln!("warning: {e}");
    }
    if json {
        return json_out::emit(
            "blut.key-rotation-accepted/v1",
            serde_json::json!({
                "node": accepted.node,
                "retired": old_id.to_string(),
                "peer_id": accepted.current.to_string(),
                "trust": accepted.trust.label(),
            }),
        );
    }
    println!(
        "{} now holds {}'s trust ({}){}; {} is retired",
        accepted.current.short(),
        old_id.short(),
        accepted.trust.label(),
        if accepted.node.is_empty() {
            String::new()
        } else {
            format!(
                " and node {}",
                crate::p2p::peer_text::escape(&accepted.node)
            )
        },
        old_id.short()
    );
    Ok(())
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

#[cfg(all(test, feature = "p2p"))]
mod p2p_cli_tests;

#[cfg(all(test, feature = "p2p"))]
mod tests;
