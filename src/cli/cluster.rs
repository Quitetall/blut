// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut cluster join`, `blut cluster leave`, `blut cluster status` (0.4 participation, P9,
//! docs/PARTICIPATION.md). Behind the `p2p`
//! feature; the mesh is ADR 0079's, and [`crate::p2p::cluster`] holds the
//! membership record and adverts.
//!
//! - `join ADDR@PUBKEY` creates this machine's mesh identity if it has none,
//!   reaches the seed (pinning its key), reads its advert, gives it
//!   `registered` trust in the peer registry, makes sure this node has a
//!   calibrated speed (running `blut node calibrate` if not), records the
//!   membership, and prints how to run the mesh worker: `blut p2p node
//!   --cluster`, by hand or as the user unit it prints. It never installs
//!   or enables a unit. `--run` starts the worker in the foreground instead.
//! - `leave` undoes what join recorded: the registry change, the membership
//!   and the client key. A worker still running is told to stop by hand.
//! - `cluster status` asks the seed and every peer it names for their
//!   adverts, and lists each node's profile, speed and load. The nodes they
//!   relay by gossip (signed adverts, verified again here) are listed too,
//!   marked indirect, with the relayer and the advert's age; one whose key
//!   this machine refuses for the node it names (`LocalKeys`) is dropped.

use anyhow::{Context, anyhow};
use serde::Serialize;

use crate::broker::{calibrate, history, node_identity};
use crate::p2p::cluster::{self, ClusterToken, Membership, StatusRow};
use crate::p2p::crypto::KeyPair;
use crate::p2p::peer::PeerId;

/// Schema of `blut cluster status --json`.
pub(crate) const STATUS_SCHEMA: &str = "blut.cluster-status/v1";

/// The default address a joined worker listens on.
const DEFAULT_LISTEN: &str = "0.0.0.0:9320";

/// Arguments of `blut cluster join`.
#[derive(clap::Args, Debug)]
pub(crate) struct JoinArgs {
    /// The cluster: a node in it, as `ADDR@PUBKEY`, where `PUBKEY` is the
    /// `pubkey` line `blut p2p keys show` prints on that node.
    #[arg(value_name = "ADDR@PUBKEY")]
    cluster: String,
    /// Where this machine's mesh worker will listen (host:port).
    #[arg(long, default_value = DEFAULT_LISTEN)]
    listen: String,
    /// This machine's mesh identity key (default `<data_dir>/p2p/identity.key`,
    /// created if missing).
    #[arg(long)]
    key: Option<std::path::PathBuf>,
    /// Runs of the calibration workload when this node has no speed yet.
    #[arg(long, default_value_t = calibrate::DEFAULT_RUNS,
          value_parser = clap::value_parser!(u32).range(1..=50))]
    calibrate_runs: u32,
    /// Seconds to wait for the seed to answer.
    #[arg(long, default_value_t = 10)]
    timeout_secs: u64,
    /// After joining, run the mesh worker in the foreground (`blut p2p node
    /// --cluster`) until Ctrl-C.
    #[arg(long)]
    run: bool,
}

/// Arguments of `blut cluster leave`.
#[derive(clap::Args, Debug)]
pub(crate) struct LeaveArgs {
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

/// `blut cluster` subcommands.
#[derive(clap::Subcommand, Debug)]
pub(crate) enum ClusterCommand {
    /// Join a cluster through one of its nodes (`ADDR@PUBKEY`) and serve it.
    Join(JoinArgs),
    /// Leave the cluster this machine joined.
    Leave(LeaveArgs),
    /// Show the cluster's nodes: profile, speed and load.
    ///
    /// Nodes known only by gossip are marked indirect, with their advert's
    /// age.
    Status(StatusArgs),
}

/// Arguments of `blut cluster status`.
#[derive(clap::Args, Debug)]
pub(crate) struct StatusArgs {
    /// Print JSON (schema `blut.cluster-status/v1`).
    #[arg(long)]
    json: bool,
    /// Seconds to wait for each node to answer.
    #[arg(long, default_value_t = 5)]
    timeout_secs: u64,
}

fn data_dir() -> anyhow::Result<std::path::PathBuf> {
    crate::paths::data_dir().map_err(|e| anyhow!("{e}"))
}

/// Load the key at `path`, or create it (0600, never overwriting) when
/// missing. `true` when it was created.
fn load_or_create_key(path: &std::path::Path) -> anyhow::Result<(KeyPair, bool)> {
    if path.exists() {
        return Ok((super::p2p_cli::load_keypair(path)?, false));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let kp = KeyPair::generate();
    use std::io::Write as _;
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = match opts.open(path) {
        Ok(f) => f,
        // Another process created it first: use theirs.
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            return Ok((super::p2p_cli::load_keypair(path)?, false));
        }
        Err(e) => return Err(anyhow!("create key {}: {e}", path.display())),
    };
    f.write_all(&kp.to_bytes())
        .and_then(|()| f.sync_all())
        .with_context(|| format!("write key {}", path.display()))?;
    Ok((kp, true))
}

fn client_key_path(data_dir: &std::path::Path) -> std::path::PathBuf {
    data_dir.join("p2p").join(cluster::CLIENT_KEY_FILE)
}

/// A short-lived, scheduler-only node that dials with the cluster client
/// key. Its registry is a scratch file next to the key: dialing never
/// registers anyone, and nothing it learns is kept.
async fn client_node(
    data_dir: &std::path::Path,
    toward: std::net::SocketAddr,
) -> anyhow::Result<std::sync::Arc<crate::p2p::node::MeshNode>> {
    use crate::p2p::node::{MeshNode, NodeCapabilities};
    let (key, _) = load_or_create_key(&client_key_path(data_dir))?;
    let scratch = data_dir.join("p2p").join("cluster-client-peers.json");
    let peers = crate::p2p::registry::PeerRegistry::load(&scratch).map_err(|e| anyhow!("{e}"))?;
    let bind: std::net::SocketAddr = if toward.is_ipv6() {
        "[::]:0".parse()?
    } else {
        "0.0.0.0:0".parse()?
    };
    MeshNode::bind(
        bind,
        std::sync::Arc::new(key),
        peers,
        NodeCapabilities {
            worker: false,
            scheduler: true,
        },
        None,
        false,
    )
    .await
    .map_err(|e| anyhow!("start a client node: {e}"))
}

/// Run `blut cluster join`.
pub(crate) async fn join(reg: crate::framework::Catalog, args: JoinArgs) -> anyhow::Result<()> {
    let token = ClusterToken::parse(&args.cluster).map_err(|e| anyhow!("{e}"))?;
    let data_dir = data_dir()?;
    if let Some(m) = cluster::read_membership(&data_dir).map_err(|e| anyhow!("{e}"))?
        && m.seed_key_hex() != faster_hex::hex_string(&token.key)
    {
        return Err(anyhow!(
            "this machine is already in the cluster of {} ({}); run `blut cluster leave` first",
            m.seed_peer_id,
            m.seed
        ));
    }
    let key_path = match &args.key {
        Some(path) => path.clone(),
        None => super::p2p_cli::default_key_path()?,
    };
    let (identity, created) = load_or_create_key(&key_path)?;
    let me = PeerId::from_pubkey(&identity.verifying);
    if identity.verifying.to_bytes() == token.key {
        return Err(anyhow!(
            "{} is this machine's own key: join through another node of the cluster",
            args.cluster
        ));
    }
    if created {
        println!("created mesh identity {} ({})", me, key_path.display());
    }
    let seed_addr = super::resolve_coordinator(&token.addr).await?;
    let timeout = std::time::Duration::from_secs(args.timeout_secs.max(1));

    // Reach the seed, pinning its key, and read its advert.
    let client = client_node(&data_dir, seed_addr).await?;
    let advert = cluster::ask(&client, seed_addr, token.key, timeout)
        .await
        .map_err(|e| anyhow!("reach the seed {seed_addr}: {e}"))?;
    client.shutdown(std::time::Duration::from_millis(200)).await;
    let seed_line = seed_pubkey_line(&token, &advert)?;
    let code = crate::framework::code_identity::current().to_string();
    if !advert.code.is_empty() && advert.code != code {
        eprintln!(
            "warning: the seed runs other code ({}); stages move only between nodes \
             that run the same code",
            advert.code
        );
    }

    // Trust it: the seed may be sent public and internal work.
    let reg_path = super::p2p_cli::default_registry_path()?;
    let mut peers =
        crate::p2p::registry::PeerRegistry::load(&reg_path).map_err(|e| anyhow!("{e}"))?;
    let info = super::peer_from_pubkey_line(&seed_line, cluster::SEED_TRUST)?;
    let previous = cluster::read_membership(&data_dir)
        .map_err(|e| anyhow!("{e}"))?
        .map(|m| m.registry);
    let change = cluster::trust_seed(&mut peers, info, cluster::SEED_TRUST);
    peers
        .save()
        .map_err(|e| anyhow!("save peer registry: {e}"))?;
    // Re-joining the same cluster keeps what the first join changed.
    let change = previous.unwrap_or(change);

    // A speed for estimates and placement (P8): calibrate if there is none.
    let node = node_identity::local().map_err(|e| anyhow!("node identity: {e}"))?;
    let speed = match history::read_speeds()
        .map_err(|e| anyhow!("node speeds: {e}"))?
        .remove(&node.id)
    {
        Some(speed) => speed,
        None => {
            println!(
                "calibrating this node's speed ({} runs, one thread)...",
                args.calibrate_runs
            );
            let (id, runs) = (node.id.clone(), args.calibrate_runs);
            let speed =
                tokio::task::spawn_blocking(move || calibrate::calibrate_default(&id, runs))
                    .await?
                    .map_err(|e| anyhow!("calibrate: {e}"))?;
            history::record_speed(speed.clone()).map_err(|e| anyhow!("record speed: {e}"))?;
            speed
        }
    };

    let membership = Membership {
        schema: cluster::MEMBERSHIP_SCHEMA.to_string(),
        seed: token.seed_spec(seed_addr),
        seed_pubkey: Some(seed_line),
        seed_peer_id: advert.peer_id.clone(),
        seed_node: (!advert.node.is_empty()).then(|| advert.node.clone()),
        node: node.id.clone(),
        peer_id: me.to_string(),
        pubkey: Some(faster_hex::hex_string(identity.verifying.as_bytes())),
        listen: args.listen.clone(),
        joined_at: jiff::Timestamp::now().to_string(),
        registry: change,
    };
    cluster::write_membership(&data_dir, &membership).map_err(|e| anyhow!("{e}"))?;

    println!(
        "joined the cluster of {} ({}, {} other node{} connected)",
        short(&advert.peer_id),
        if advert.host.is_empty() {
            "?"
        } else {
            &advert.host
        },
        advert.peers.len(),
        if advert.peers.len() == 1 { "" } else { "s" }
    );
    println!("node    {} (mesh peer {})", node.id, me.short());
    println!("speed   {:.2}", speed.speed);
    println!(
        "seed    {} trust {}",
        membership.seed,
        cluster::SEED_TRUST.label()
    );
    if advert.withheld {
        // The seed shares its capacity, profile and peers only with peers
        // its registry trusts (crate::p2p::node::ADVERT_TRUST).
        let (client_key, _) = load_or_create_key(&client_key_path(&data_dir))?;
        println!(
            "the seed shares its details and peers only with peers it trusts; for \
             `blut cluster status` to list them, run on the seed:\n  \
             blut p2p peers trust {} {}",
            cluster::pubkey_line(&client_key),
            crate::p2p::node::ADVERT_TRUST.label()
        );
    }
    let worker_cmd = worker_command(&args.listen, args.key.as_deref());
    if args.run {
        println!("starting the mesh worker: {}", worker_cmd.join(" "));
        return run_worker(reg, &args.listen, args.key.as_deref()).await;
    }
    print!("{}", worker_instructions(&worker_cmd));
    Ok(())
}

/// The seed's `pubkey` line: from its advert, checked against the pinned
/// key, else from the token.
fn seed_pubkey_line(token: &ClusterToken, advert: &cluster::NodeAdvert) -> anyhow::Result<String> {
    let pinned = faster_hex::hex_string(&token.key);
    if advert.pubkey.len() == 128 {
        if advert.pubkey[..64] != pinned {
            return Err(anyhow!(
                "the seed advertised a key other than the pinned one"
            ));
        }
        return Ok(advert.pubkey.clone());
    }
    match token.x25519 {
        Some(x) => Ok(format!("{pinned}{}", faster_hex::hex_string(&x))),
        None => Err(anyhow!(
            "the seed did not send its whole key: give the whole `pubkey` line (128 hex)"
        )),
    }
}

/// `blut p2p node --cluster …`, as argv.
fn worker_command(listen: &str, key: Option<&std::path::Path>) -> Vec<String> {
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "blut".to_string());
    let mut cmd = vec![
        exe,
        "p2p".into(),
        "node".into(),
        "--cluster".into(),
        "--listen".into(),
        listen.to_string(),
    ];
    if let Some(key) = key {
        cmd.push("--key".into());
        cmd.push(key.display().to_string());
    }
    cmd
}

/// How to run the worker: by hand, or as a user unit the owner installs.
/// Nothing here installs or enables anything.
fn worker_instructions(cmd: &[String]) -> String {
    let line = cmd.join(" ");
    format!(
        "\nRun the mesh worker now:\n  {line}\n\
         \nOr run it as a user service: save this as \
         ~/.config/systemd/user/blut-mesh-worker.service\n\
         \n[Unit]\nDescription=BLUT mesh worker (blut cluster join)\nAfter=network-online.target\n\
         \n[Service]\nExecStart={line}\nRestart=on-failure\n\
         \n[Install]\nWantedBy=default.target\n\
         \nthen: systemctl --user daemon-reload && systemctl --user enable --now blut-mesh-worker\n"
    )
}

/// Run `blut p2p node --cluster` in this process.
async fn run_worker(
    reg: crate::framework::Catalog,
    listen: &str,
    key: Option<&std::path::Path>,
) -> anyhow::Result<()> {
    let mut argv = worker_command(listen, key);
    argv[0] = "blut".into();
    let parsed = <super::Cli as clap::Parser>::try_parse_from(argv)?;
    match parsed.command {
        Some(super::Command::P2p { cmd }) => super::run_p2p_cmd(reg, cmd).await,
        _ => Err(anyhow!(
            "internal: the worker command did not parse as `p2p node`"
        )),
    }
}

/// Run `blut cluster leave`.
/// `blut cluster leave --json`.
const LEAVE_SCHEMA: &str = "blut.cluster-leave-result/v1";

pub(crate) async fn leave(args: LeaveArgs) -> anyhow::Result<()> {
    let data_dir = data_dir()?;
    let Some(m) = cluster::read_membership(&data_dir).map_err(|e| anyhow!("{e}"))? else {
        if args.json {
            return super::json_out::emit(LEAVE_SCHEMA, serde_json::json!({ "left": false }));
        }
        println!("this machine is not in a cluster");
        return Ok(());
    };
    let reg_path = super::p2p_cli::default_registry_path()?;
    let mut peers =
        crate::p2p::registry::PeerRegistry::load(&reg_path).map_err(|e| anyhow!("{e}"))?;
    let (_, seed_key) = m.seed_parts().map_err(|e| anyhow!("{e}"))?;
    let seed_id = PeerId::from_pubkey(
        &ed25519_dalek::VerifyingKey::from_bytes(&seed_key).map_err(|e| anyhow!("{e}"))?,
    );
    if cluster::untrust_seed(&mut peers, &seed_id, &m.registry, cluster::SEED_TRUST) {
        peers
            .save()
            .map_err(|e| anyhow!("save peer registry: {e}"))?;
    }
    cluster::remove_membership(&data_dir).map_err(|e| anyhow!("{e}"))?;
    for name in [cluster::CLIENT_KEY_FILE, "cluster-client-peers.json"] {
        let path = data_dir.join("p2p").join(name);
        match std::fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(anyhow!("remove {}: {e}", path.display())),
        }
    }
    if args.json {
        return super::json_out::emit(
            LEAVE_SCHEMA,
            serde_json::json!({ "left": true, "seed": m.seed, "seed_peer_id": m.seed_peer_id }),
        );
    }
    println!(
        "left the cluster of {} ({})",
        short(&m.seed_peer_id),
        m.seed
    );
    println!(
        "A mesh worker started with `blut p2p node --cluster` keeps running until stopped; \
         as a user service: systemctl --user disable --now blut-mesh-worker"
    );
    Ok(())
}

/// The `blut.cluster-status/v1` payload.
#[derive(Serialize)]
struct StatusView<'a> {
    seed: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    join: Option<String>,
    nodes: &'a [StatusRow],
    /// New keys refused for a node this machine knows (P11), each with the
    /// command that accepts it by hand when one is offered.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    key_conflicts: Vec<KeyConflictView<'a>>,
}

/// A refused key, and when it is offered, the command that accepts it, with
/// the fingerprint left as `rotation::FINGERPRINT_PLACEHOLDER` (`null` for
/// an informational one). The fingerprint itself is never given: the owner
/// reads it on the machine itself.
#[derive(Serialize)]
struct KeyConflictView<'a> {
    #[serde(flatten)]
    conflict: &'a crate::p2p::rotation::KeyConflict,
    accept: Option<String>,
}

impl<'a> KeyConflictView<'a> {
    fn of(conflict: &'a crate::p2p::rotation::KeyConflict) -> Self {
        Self {
            conflict,
            accept: conflict.accept_command(),
        }
    }
}

/// The new keys this machine refuses for a node it knows (PARTICIPATION.md
/// P11): those the adverts in `rows` show now, recorded beside the peer
/// registry so `blut doctor` shows them too, and those recorded before,
/// each as the registry stands now (`rotation::read_conflicts`: an offer
/// whose key was since lowered or removed is informational). None, with a
/// warning, when the registry cannot be read, as `blut doctor`.
fn key_conflicts(rows: &[StatusRow]) -> Vec<crate::p2p::rotation::KeyConflict> {
    let Ok(reg_path) = super::p2p_cli::default_registry_path() else {
        return Vec::new();
    };
    key_conflicts_at(rows, &reg_path, || {
        history::read_node_bindings().unwrap_or_default()
    })
}

/// [`key_conflicts`] against the peer registry at `reg_path` and the node
/// bindings `bindings` reads.
fn key_conflicts_at(
    rows: &[StatusRow],
    reg_path: &std::path::Path,
    bindings: impl FnOnce() -> std::collections::BTreeMap<String, String>,
) -> Vec<crate::p2p::rotation::KeyConflict> {
    use crate::p2p::rotation::{self, KeyCheck, KeyConflict};
    let path = rotation::conflicts_path(reg_path);
    let registry = match crate::p2p::registry::PeerRegistry::load(reg_path) {
        Ok(registry) => registry,
        Err(e) => {
            eprintln!("warning: refused keys are not listed: {e}");
            return Vec::new();
        }
    };
    let bindings = bindings();
    for row in rows {
        // An advert's node identity is peer text: only a node name is
        // checked against the bindings (`p2p::peer_text`).
        let Some(advert) = row
            .advert
            .as_ref()
            .filter(|a| !a.withheld && crate::p2p::peer_text::valid_node_name(&a.node))
        else {
            continue;
        };
        let (bound, reason) =
            match rotation::check_key(&registry, &bindings, &advert.node, &advert.peer_id) {
                KeyCheck::Conflict { bound } => (
                    bound,
                    "it advertises the node with no rotation statement signed by the key \
                     the node is bound to"
                        .to_string(),
                ),
                KeyCheck::Retired { successor, seq } => (
                    bindings
                        .get(&advert.node)
                        .cloned()
                        .unwrap_or_else(|| successor.to_string()),
                    format!("a key retired here by rotation {seq} to {successor}"),
                ),
                _ => continue,
            };
        // An advert carries no statement the node's key signed: the
        // refusal is informational, whatever the key's trust (P11).
        let conflict = KeyConflict::new(&advert.node, bound, &advert.peer_id, reason);
        if let Err(e) = rotation::record_conflict(&path, conflict) {
            eprintln!("warning: {e}");
        }
    }
    rotation::read_conflicts(&path, &registry).unwrap_or_else(|e| {
        eprintln!("warning: {e}");
        Vec::new()
    })
}

/// The refused keys under the status table, each with how to accept it
/// (`KeyConflict::lines`, every peer string escaped).
fn key_conflicts_text(conflicts: &[crate::p2p::rotation::KeyConflict]) -> String {
    if conflicts.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "\nrefused keys: a node known here, claimed by a new key with no valid rotation \
         statement from its old one\n",
    );
    for c in conflicts {
        let [what, how] = c.lines();
        out.push_str(&format!("  {what}\n  {how}\n"));
    }
    out
}

/// This machine's view of node identities and their keys: its peer registry
/// and the run history's node bindings, for the key check of key rotation
/// (`rotation::check_key`).
struct LocalKeys {
    registry: crate::p2p::registry::PeerRegistry,
    bindings: std::collections::BTreeMap<String, String>,
}

impl LocalKeys {
    /// This machine's; `None` when its peer registry cannot be read (then
    /// no gossiped advert is refused for its key, as `key_conflicts`
    /// records nothing).
    fn load() -> Option<Self> {
        let path = super::p2p_cli::default_registry_path().ok()?;
        let registry = crate::p2p::registry::PeerRegistry::load(&path)
            .map_err(|e| eprintln!("warning: {e}"))
            .ok()?;
        Some(Self {
            registry,
            bindings: history::read_node_bindings().unwrap_or_default(),
        })
    }

    /// What this machine makes of `node` claimed by `peer`.
    fn check(&self, node: &str, peer: &str) -> crate::p2p::rotation::KeyCheck {
        crate::p2p::rotation::check_key(&self.registry, &self.bindings, node, peer)
    }
}

/// [`LocalKeys::check`] over `keys`, refusing nothing without any.
fn key_check(keys: Option<&LocalKeys>, node: &str, peer: &str) -> crate::p2p::rotation::KeyCheck {
    keys.map_or(crate::p2p::rotation::KeyCheck::Unbound, |k| {
        k.check(node, peer)
    })
}

/// The status rows of the cluster this machine joined, each node asked
/// within `timeout`; `None` when it joined none (PT-PLACE reads them).
pub(crate) async fn live_rows(
    timeout: std::time::Duration,
) -> anyhow::Result<Option<Vec<StatusRow>>> {
    let data_dir = data_dir()?;
    let Some(m) = cluster::read_membership(&data_dir).map_err(|e| anyhow!("{e}"))? else {
        return Ok(None);
    };
    let (seed_addr, seed_key) = m.seed_parts().map_err(|e| anyhow!("{e}"))?;
    let client = client_node(&data_dir, seed_addr).await?;
    let keys = LocalKeys::load();
    let check = |node: &str, peer: &str| key_check(keys.as_ref(), node, peer);
    let rows = cluster::status(
        &client,
        seed_addr,
        seed_key,
        &m.peer_id,
        m.local_parts(),
        timeout,
        &check,
    )
    .await;
    client.shutdown(std::time::Duration::from_millis(200)).await;
    rows.map(Some).map_err(|e| anyhow!("{e}"))
}

/// Run one `blut cluster` subcommand.
pub(crate) async fn run(reg: crate::framework::Catalog, cmd: ClusterCommand) -> anyhow::Result<()> {
    match cmd {
        ClusterCommand::Join(args) => join(reg, args).await,
        ClusterCommand::Leave(args) => leave(args).await,
        ClusterCommand::Status(args) => status(args).await,
    }
}

/// Run `blut cluster status`.
async fn status(args: StatusArgs) -> anyhow::Result<()> {
    let data_dir = data_dir()?;
    let m = cluster::read_membership(&data_dir)
        .map_err(|e| anyhow!("{e}"))?
        .ok_or_else(|| {
            anyhow!("this machine is not in a cluster (run `blut cluster join ADDR@PUBKEY`)")
        })?;
    let (seed_addr, seed_key) = m.seed_parts().map_err(|e| anyhow!("{e}"))?;
    let client = client_node(&data_dir, seed_addr).await?;
    let timeout = std::time::Duration::from_secs(args.timeout_secs.max(1));
    let keys = LocalKeys::load();
    let check = |node: &str, peer: &str| key_check(keys.as_ref(), node, peer);
    let rows = cluster::status(
        &client,
        seed_addr,
        seed_key,
        &m.peer_id,
        m.local_parts(),
        timeout,
        &check,
    )
    .await;
    client.shutdown(std::time::Duration::from_millis(200)).await;
    let rows = rows.map_err(|e| anyhow!("{e}"))?;
    let join = m
        .seed_pubkey
        .as_ref()
        .map(|line| format!("{seed_addr}@{line}"));
    let conflicts = key_conflicts(&rows);
    if args.json {
        return super::json_out::emit(
            STATUS_SCHEMA,
            StatusView {
                seed: &m.seed,
                join,
                nodes: &rows,
                key_conflicts: conflicts.iter().map(KeyConflictView::of).collect(),
            },
        );
    }
    print!("{}", cluster::status_text(&rows));
    print!("{}", key_conflicts_text(&conflicts));
    if let Some(join) = join {
        println!("\njoin another machine: blut cluster join {join}");
    }
    Ok(())
}

fn short(peer_id: &str) -> String {
    peer_id.chars().take(16).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An offered refusal prints the instruction to read the fingerprint on
    /// the machine itself and the command with the fingerprint left to fill
    /// in, never the fingerprint, in text or JSON; an informational one
    /// prints no command naming the key; peer text never reaches the
    /// terminal raw.
    #[test]
    fn refused_keys_print_how_to_accept_them() {
        use crate::p2p::crypto::KeyPair;
        use crate::p2p::peer::{PeerCapabilities, PeerId, PeerInfo};
        use crate::p2p::rotation::KeyConflict;
        use crate::p2p::trust::TrustLevel;
        assert_eq!(key_conflicts_text(&[]), "");
        let dir = tempfile::tempdir().unwrap();
        let mut registry =
            crate::p2p::registry::PeerRegistry::load(&dir.path().join("peers.json")).unwrap();
        let (owner, member, stranger) = (
            KeyPair::generate(),
            KeyPair::generate(),
            KeyPair::generate(),
        );
        let bound = PeerId::from_pubkey(&owner.verifying).to_string();
        // The owner's key handing node-desk on: the only refusal offered.
        let from_owner = |kp: &KeyPair| {
            vec![crate::p2p::rotation::KeyRotation::create(
                &owner,
                kp,
                "node-desk",
                1,
                jiff::Timestamp::now(),
            )]
        };
        for (kp, trust) in [
            (&member, TrustLevel::Registered),
            (&stranger, TrustLevel::Anonymous),
        ] {
            registry.upsert(PeerInfo::new(
                kp.verifying,
                kp.x25519_public,
                trust,
                PeerCapabilities::default(),
            ));
        }
        let member_info = registry
            .get(&PeerId::from_pubkey(&member.verifying))
            .unwrap()
            .clone();
        let offered = KeyConflict::assess(
            &registry,
            "node-desk",
            &bound,
            member_info.id.to_string(),
            "a fork",
            &from_owner(&member),
        );
        let text = key_conflicts_text(std::slice::from_ref(&offered));
        assert!(
            text.contains(&format!(
                "node node-desk: bound here to {bound}, claimed by {}",
                member_info.id
            )),
            "{text}"
        );
        let fingerprint = member_info.fingerprint();
        assert!(
            text.contains("run `blut p2p keys show` on that machine itself"),
            "{text}"
        );
        assert!(
            text.contains(&format!(
                "blut p2p peers rotate {bound} {} --fingerprint <fingerprint read on that \
                 machine>",
                member_info.pubkey_line()
            )),
            "{text}"
        );
        let json = serde_json::to_value(KeyConflictView::of(&offered)).unwrap();
        assert_eq!(json["node"], "node-desk");
        assert!(json.get("fingerprint").is_none(), "{json}");
        assert_eq!(json["accept"], offered.accept_command().unwrap().as_str());
        // Neither the text nor the JSON hands out the fingerprint (either
        // kind) to copy into the command.
        for shown in [text.clone(), json.to_string()] {
            for print in [
                fingerprint.clone(),
                faster_hex::hex_string(&member_info.id.0),
            ] {
                assert!(!shown.contains(&print), "{shown}");
            }
        }

        let stranger_id = PeerId::from_pubkey(&stranger.verifying).to_string();
        let informational = KeyConflict::assess(
            &registry,
            "node-desk",
            &bound,
            stranger_id.as_str(),
            "a fork",
            &from_owner(&stranger),
        );
        let text = key_conflicts_text(std::slice::from_ref(&informational));
        assert!(
            text.contains("informational: no command is offered"),
            "{text}"
        );
        assert!(!text.contains(&stranger.fingerprint()), "{text}");
        assert!(
            !text.contains(&faster_hex::hex_string(&stranger.verifying.to_bytes())),
            "the stranger's key is not offered: {text}"
        );
        let json = serde_json::to_value(KeyConflictView::of(&informational)).unwrap();
        assert!(
            json["accept"].is_null() && json.get("fingerprint").is_none(),
            "{json}"
        );

        // Text from the peer and from the file: escaped.
        let mut hostile = informational.clone();
        hostile.node = "node\u{1b}[2J".into();
        hostile.claimed = "aa\nINFO forged".into();
        hostile.reason = "why\u{9b}31m\r".into();
        let text = key_conflicts_text(&[hostile]);
        assert!(
            !text
                .chars()
                .any(|c| c != '\n' && crate::p2p::peer_text::is_unsafe(c)),
            "{text:?}"
        );
        assert!(!text.contains("\nINFO forged"), "{text:?}");
    }

    /// A status row for key `peer_id` answering with its own advert for
    /// `node`.
    fn advert_row(peer_id: &str, node: &str) -> StatusRow {
        StatusRow {
            peer_id: peer_id.to_string(),
            addr: None,
            seed: false,
            local: false,
            advert: Some(crate::p2p::cluster::NodeAdvert {
                node: node.into(),
                peer_id: peer_id.to_string(),
                ..crate::p2p::cluster::NodeAdvert::default()
            }),
            error: None,
            indirect: false,
            via: None,
            age_secs: None,
        }
    }

    /// Review of K1: an advert names no statement the node's key signed,
    /// yet `cluster status` recorded a `registered` key advertising a node
    /// bound to another key as offered, with the command that hands it the
    /// node. It is recorded informational, whatever the key's trust.
    #[test]
    fn an_advert_for_a_bound_node_is_never_offered() {
        use crate::p2p::peer::{PeerCapabilities, PeerInfo};
        use crate::p2p::trust::TrustLevel;
        let dir = tempfile::tempdir().unwrap();
        let reg_path = dir.path().join("peers.json");
        let mut registry = crate::p2p::registry::PeerRegistry::load(&reg_path).unwrap();
        let (owner, member) = (KeyPair::generate(), KeyPair::generate());
        for kp in [&owner, &member] {
            registry.upsert(PeerInfo::new(
                kp.verifying,
                kp.x25519_public,
                TrustLevel::Trusted,
                PeerCapabilities::default(),
            ));
        }
        registry.save().unwrap();
        let (owner_id, member_id) = (
            PeerId::from_pubkey(&owner.verifying).to_string(),
            PeerId::from_pubkey(&member.verifying).to_string(),
        );
        let rows = [advert_row(&member_id, "node-desk")];
        let bindings =
            || std::collections::BTreeMap::from([("node-desk".to_string(), owner_id.clone())]);
        let conflicts = key_conflicts_at(&rows, &reg_path, bindings);
        assert_eq!(conflicts.len(), 1, "{conflicts:?}");
        assert_eq!(conflicts[0].claimed, member_id);
        assert_eq!(conflicts[0].bound, owner_id);
        assert_eq!(conflicts[0].pubkey, None, "{conflicts:?}");
        assert_eq!(conflicts[0].accept_command(), None, "{conflicts:?}");
        let text = key_conflicts_text(&conflicts);
        assert!(
            text.contains("informational: no command is offered"),
            "{text}"
        );
        assert!(
            !text.contains(&crate::p2p::cluster::pubkey_line(&member)),
            "no command names the member's key: {text}"
        );
    }

    /// Review of K2: `cluster status` printed a recorded offer as stored, so
    /// after the owner lowered the refused key it still gave the command
    /// that hands it the node, in text and in `--json` (`accept`, and the
    /// line as `pubkey`). Read against the registry now, it is
    /// informational in both.
    #[test]
    fn an_offer_whose_key_was_lowered_is_listed_informational() {
        use crate::p2p::peer::{PeerCapabilities, PeerInfo};
        use crate::p2p::rotation::{KeyConflict, KeyRotation, conflicts_path, record_conflict};
        use crate::p2p::trust::TrustLevel;
        let dir = tempfile::tempdir().unwrap();
        let reg_path = dir.path().join("peers.json");
        let mut registry = crate::p2p::registry::PeerRegistry::load(&reg_path).unwrap();
        let (owner, member) = (KeyPair::generate(), KeyPair::generate());
        let info = PeerInfo::new(
            member.verifying,
            member.x25519_public,
            TrustLevel::Registered,
            PeerCapabilities::default(),
        );
        registry.upsert(info.clone());
        registry.save().unwrap();
        let bound = PeerId::from_pubkey(&owner.verifying).to_string();
        let offered = KeyConflict::assess(
            &registry,
            "node-desk",
            &bound,
            info.id.to_string(),
            "a fork",
            &[KeyRotation::create(
                &owner,
                &member,
                "node-desk",
                1,
                jiff::Timestamp::now(),
            )],
        );
        assert!(offered.offered());
        record_conflict(&conflicts_path(&reg_path), offered).unwrap();
        let none = std::collections::BTreeMap::new;
        let listed = key_conflicts_at(&[], &reg_path, none);
        assert_eq!(listed.len(), 1);
        assert!(listed[0].offered(), "{listed:?}");
        assert!(registry.set_trust(&info.id, TrustLevel::Anonymous));
        registry.save().unwrap();
        let listed = key_conflicts_at(&[], &reg_path, none);
        assert_eq!(listed.len(), 1);
        assert!(!listed[0].offered(), "{listed:?}");
        let text = key_conflicts_text(&listed);
        assert!(!text.contains(&info.pubkey_line()), "{text}");
        assert!(
            text.contains("informational: no command is offered"),
            "{text}"
        );
        let json = serde_json::to_value(KeyConflictView::of(&listed[0])).unwrap();
        assert!(json["accept"].is_null(), "{json}");
        assert!(json.get("pubkey").is_none(), "{json}");
    }

    /// Review of the advert path: the owner's new key, refused with a chain
    /// the node's key signed and recorded offered, also advertises the
    /// node. `cluster status` recorded that advert (informational) over the
    /// offer just before listing, so while the key was in the cluster the
    /// offer was never listed, in text or in `accept`. The advert leaves
    /// the offer as it was.
    #[test]
    fn a_members_own_advert_keeps_its_recorded_offer() {
        use crate::p2p::peer::{PeerCapabilities, PeerInfo};
        use crate::p2p::rotation::{KeyConflict, KeyRotation, conflicts_path, record_conflict};
        use crate::p2p::trust::TrustLevel;
        let dir = tempfile::tempdir().unwrap();
        let reg_path = dir.path().join("peers.json");
        let mut registry = crate::p2p::registry::PeerRegistry::load(&reg_path).unwrap();
        let (owner, member) = (KeyPair::generate(), KeyPair::generate());
        let info = PeerInfo::new(
            member.verifying,
            member.x25519_public,
            TrustLevel::Registered,
            PeerCapabilities::default(),
        );
        registry.upsert(info.clone());
        registry.save().unwrap();
        let bound = PeerId::from_pubkey(&owner.verifying).to_string();
        let member_id = info.id.to_string();
        let offered = KeyConflict::assess(
            &registry,
            "node-desk",
            &bound,
            member_id.as_str(),
            "a fork",
            &[KeyRotation::create(
                &owner,
                &member,
                "node-desk",
                1,
                jiff::Timestamp::now(),
            )],
        );
        assert!(offered.offered());
        record_conflict(&conflicts_path(&reg_path), offered.clone()).unwrap();
        let rows = [advert_row(&member_id, "node-desk")];
        let bindings =
            || std::collections::BTreeMap::from([("node-desk".to_string(), bound.clone())]);
        let listed = key_conflicts_at(&rows, &reg_path, bindings);
        assert_eq!(listed.len(), 1, "{listed:?}");
        assert!(listed[0].offered(), "{listed:?}");
        assert_eq!(
            listed[0].pubkey.as_deref(),
            Some(info.pubkey_line().as_str())
        );
        assert_eq!(listed[0].reason, "a fork");
        let text = key_conflicts_text(&listed);
        assert!(text.contains(&offered.accept_command().unwrap()), "{text}");
        let json = serde_json::to_value(KeyConflictView::of(&listed[0])).unwrap();
        assert_eq!(json["accept"], offered.accept_command().unwrap().as_str());
        // And again on the next run: the record on disk is still the offer.
        let listed = key_conflicts_at(&rows, &reg_path, bindings);
        assert!(listed[0].offered(), "{listed:?}");
    }

    #[test]
    fn the_worker_instructions_install_nothing() {
        let cmd = worker_command("0.0.0.0:9320", None);
        assert_eq!(
            cmd[1..],
            ["p2p", "node", "--cluster", "--listen", "0.0.0.0:9320"]
        );
        let text = worker_instructions(&cmd);
        assert!(text.contains("[Service]\nExecStart="), "{text}");
        assert!(text.contains("p2p node --cluster --listen 0.0.0.0:9320"));
        let keyed = worker_command("127.0.0.1:1", Some(std::path::Path::new("/k")));
        assert_eq!(keyed[keyed.len() - 2..], ["--key", "/k"]);
    }

    #[test]
    fn the_worker_command_parses_as_p2p_node_cluster() {
        let mut argv = worker_command("127.0.0.1:9321", Some(std::path::Path::new("/k")));
        argv[0] = "blut".into();
        let parsed = <super::super::Cli as clap::Parser>::try_parse_from(argv).unwrap();
        match parsed.command {
            Some(super::super::Command::P2p {
                cmd:
                    super::super::P2pCommand::Node {
                        cluster,
                        listen,
                        key,
                        ..
                    },
            }) => {
                assert!(cluster);
                assert_eq!(listen, "127.0.0.1:9321");
                assert_eq!(key.as_deref(), Some(std::path::Path::new("/k")));
            }
            other => panic!("{other:?}"),
        }
    }
}
