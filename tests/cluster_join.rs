// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut cluster join`, `blut cluster status`, `blut cluster leave` on loopback with two
//! scratch nodes (PARTICIPATION.md P9).
//!
//! Node A is the seed: a plain `blut p2p node`. Node B joins it, runs `blut
//! p2p node --cluster`, and lists the cluster. Each node is a child process
//! (this test binary re-executed, running `blut::cli::run_from`) with its own
//! data, admission and config directories under one temp dir, so nothing
//! touches the host's state.
//!
//! What must hold:
//! - join creates B's identity, trusts the seed as `registered`, calibrates
//!   B's speed (B had none), records the membership and prints the worker
//!   unit without installing anything;
//! - joining a second cluster while a member, or joining through this
//!   machine's own key, is refused;
//! - status lists both nodes, B marked as this machine with node identity,
//!   speed, profile and load, and A as the seed; A does not trust B's
//!   cluster client, so it withholds everything but its identity, and join
//!   says how A's owner can grant it;
//! - leave removes the membership, the seed it added to the registry and
//!   the client key, and status then says B is in no cluster.

#![cfg(feature = "p2p")]

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const CHILD_ARGS_ENV: &str = "BLUT_CLUSTER_TEST_CLI_ARGS";
const BEGIN: &str = "CLUSTER-CLI-BEGIN";
const END: &str = "CLUSTER-CLI-END";

/// The child process: run the CLI with the arguments in `CHILD_ARGS_ENV`,
/// between two marker lines. A no-op in a normal test run.
#[test]
fn cli_child() {
    let Ok(args) = std::env::var(CHILD_ARGS_ENV) else {
        return;
    };
    let mut args: Vec<String> = serde_json::from_str(&args).unwrap();
    args.insert(0, "blut".into());
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    println!("\n{BEGIN}");
    let result = rt.block_on(blut::cli::run_from(
        blut::framework::cookbook::Catalog::new(),
        args,
    ));
    println!("{END}");
    if let Err(error) = result {
        eprintln!("child error: {error:#}");
        std::process::exit(1);
    }
}

/// One scratch node's directories.
struct Node {
    root: PathBuf,
}

impl Node {
    fn new(parent: &Path, name: &str) -> Self {
        let root = parent.join(name);
        std::fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    fn data(&self) -> PathBuf {
        self.root.join("data")
    }

    fn command(&self, args: &[&str]) -> Command {
        let r = &self.root;
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "cli_child", "--nocapture", "--test-threads=1"])
            .env(CHILD_ARGS_ENV, serde_json::to_string(args).unwrap())
            .env("BLUT_TRAIN_DATA_DIR", self.data())
            .env("LAMU_TRAIN_DATA_DIR", self.data())
            .env("BLUT_ADMISSION_DIR", r.join("admission"))
            .env("BLUT_BROKER_CONFIG", r.join("absent-broker.toml"))
            .env("LAMU_TRAIN_JOBS_DIR", r.join("jobs"))
            .env("HOME", r.join("home"))
            .env("XDG_DATA_HOME", r.join("xdg-data"))
            .env("XDG_CACHE_HOME", r.join("xdg-cache"))
            .env("XDG_CONFIG_HOME", r.join("xdg-config"))
            .env("XDG_STATE_HOME", r.join("xdg-state"))
            .env_remove("BLUT_NODE_ID")
            .env_remove("BLUT_REGISTRY_DB");
        cmd
    }

    /// Run `blut ARGS` to completion: whether it succeeded, its CLI stdout,
    /// and its stderr.
    fn run(&self, args: &[&str]) -> (bool, String, String) {
        let out = self.command(args).output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        let body = stdout
            .split_once(&format!("\n{BEGIN}\n"))
            .and_then(|(_, rest)| rest.split_once(&format!("{END}\n")))
            .map_or_else(|| stdout.clone(), |(body, _)| body.to_string());
        (out.status.success(), body, stderr)
    }

    fn ok(&self, args: &[&str]) -> String {
        let (ok, out, err) = self.run(args);
        assert!(ok, "blut {args:?} failed:\n{out}\n{err}");
        out
    }

    /// Start `blut ARGS` in the background, its output into `<root>/NAME.log`.
    fn spawn(&self, name: &str, args: &[&str]) -> Running {
        let log = self.root.join(format!("{name}.log"));
        let file = std::fs::File::create(&log).unwrap();
        let child = self
            .command(args)
            .stdout(Stdio::from(file.try_clone().unwrap()))
            .stderr(Stdio::from(file))
            .spawn()
            .unwrap();
        Running { child, log }
    }
}

/// A background node, killed on drop.
struct Running {
    child: Child,
    log: PathBuf,
}

impl Running {
    fn log(&self) -> String {
        std::fs::read_to_string(&self.log).unwrap_or_default()
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A loopback port nothing is bound to now.
fn free_port() -> u16 {
    std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

/// Poll `check` until it returns `Some`, for at most `within`.
fn wait_for<T>(within: Duration, mut check: impl FnMut() -> Option<T>) -> Option<T> {
    let deadline = Instant::now() + within;
    loop {
        if let Some(value) = check() {
            return Some(value);
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(300));
    }
}

fn line_value<'a>(text: &'a str, prefix: &str) -> &'a str {
    text.lines()
        .find_map(|l| l.strip_prefix(prefix))
        .unwrap_or_else(|| panic!("no '{prefix}' line in:\n{text}"))
        .trim()
}

#[test]
fn a_node_joins_lists_and_leaves_a_cluster_on_loopback() {
    if std::env::var_os(CHILD_ARGS_ENV).is_some() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let a = Node::new(tmp.path(), "a");
    let b = Node::new(tmp.path(), "b");

    // A: an identity and a running mesh node, the seed.
    let keys = a.ok(&["p2p", "keys", "generate"]);
    let a_pubkey = line_value(&keys, "pubkey").to_string();
    let a_peer = line_value(&keys, "peer id").to_string();
    let a_port = free_port();
    let a_addr = format!("127.0.0.1:{a_port}");
    let seed = a.spawn("seed", &["p2p", "node", "--listen", &a_addr]);
    let token = format!("{a_addr}@{a_pubkey}");

    wait_for(Duration::from_secs(60), || {
        seed.log().contains("node running").then_some(())
    })
    .unwrap_or_else(|| panic!("the seed never started:\n{}", seed.log()));

    // B joins through A.
    let b_port = free_port();
    let b_listen = format!("127.0.0.1:{b_port}");
    let joined = b.ok(&[
        "cluster",
        "join",
        &token,
        "--listen",
        &b_listen,
        "--calibrate-runs",
        "1",
        "--timeout-secs",
        "10",
    ]);
    assert!(joined.contains("created mesh identity"), "{joined}");
    assert!(joined.contains("calibrating this node's speed"), "{joined}");
    assert!(joined.contains("joined the cluster of"), "{joined}");
    assert!(
        joined.contains(&format!("seed    {a_addr}@{}", &a_pubkey[..64])),
        "{joined}"
    );
    assert!(joined.contains("trust registered"), "{joined}");
    assert!(
        joined.contains("the seed shares its details and peers only with peers it trusts")
            && joined.contains("blut p2p peers trust "),
        "{joined}"
    );
    assert!(
        joined.contains("[Service]\nExecStart=") && joined.contains("p2p node --cluster --listen"),
        "the worker unit is printed:\n{joined}"
    );
    assert!(
        !b.root.join("xdg-config/systemd").exists() && !b.root.join("home/.config").exists(),
        "join installs nothing"
    );

    let membership: serde_json::Value = serde_json::from_slice(
        &std::fs::read(b.data().join("p2p/cluster.json")).expect("membership recorded"),
    )
    .unwrap();
    assert_eq!(membership["schema"], "blut.cluster/v1");
    assert_eq!(membership["seed_peer_id"], a_peer.as_str());
    assert_eq!(membership["registry"]["change"], "added");
    let b_node = membership["node"].as_str().unwrap().to_string();
    assert!(
        b_node.starts_with("peer-"),
        "B's identity is its mesh key: {b_node}"
    );
    let peers = std::fs::read_to_string(b.data().join("p2p/peers.json")).unwrap();
    assert!(
        peers.contains(&a_peer) && peers.contains("Registered"),
        "{peers}"
    );
    let speeds = std::fs::read_to_string(b.root.join("admission/history/speeds.json")).unwrap();
    assert!(speeds.contains(&b_node), "B was calibrated: {speeds}");

    // A second cluster while a member, and this machine's own key: refused.
    let other = format!("127.0.0.1:1@{}", "11".repeat(32));
    let (ok, _, err) = b.run(&["cluster", "join", &other]);
    assert!(
        !ok && err.contains("run `blut cluster leave` first"),
        "{err}"
    );

    // B serves the cluster; status lists both nodes.
    let worker = b.spawn(
        "worker",
        &["p2p", "node", "--cluster", "--listen", &b_listen],
    );
    let status = wait_for(Duration::from_secs(60), || {
        let (ok, out, _) = b.run(&["cluster", "status", "--json", "--timeout-secs", "5"]);
        let v: serde_json::Value = serde_json::from_str(ok.then_some(out)?.trim()).ok()?;
        let nodes = v["nodes"].as_array()?;
        (nodes.len() == 2 && nodes.iter().all(|n| n["advert"].is_object())).then_some(v)
    })
    .unwrap_or_else(|| {
        panic!(
            "status never listed both nodes\nseed:\n{}\nworker:\n{}",
            seed.log(),
            worker.log()
        )
    });
    assert_eq!(status["schema"], "blut.cluster-status/v1");
    assert_eq!(status["join"], format!("{a_addr}@{a_pubkey}").as_str());
    let nodes = status["nodes"].as_array().unwrap();
    let (sa, sb) = (&nodes[0], &nodes[1]);
    assert_eq!(sa["seed"], true);
    assert_eq!(sa["local"], false);
    assert_eq!(sa["peer_id"], a_peer.as_str());
    let seed_advert = &sa["advert"];
    assert_eq!(seed_advert["withheld"], true, "A does not trust B's client");
    assert_eq!(seed_advert["pubkey"], a_pubkey.as_str());
    assert_eq!(seed_advert["host"], "", "{seed_advert}");
    assert_eq!(seed_advert["node"], "", "{seed_advert}");
    assert_eq!(seed_advert["peers"], serde_json::json!([]), "{seed_advert}");
    assert_eq!(
        seed_advert["profiles"],
        serde_json::json!([]),
        "{seed_advert}"
    );
    assert_eq!(sb["seed"], false);
    assert_eq!(sb["local"], true, "B is this machine");
    assert_eq!(sb["addr"], b_listen.as_str());
    let adv = &sb["advert"];
    assert_eq!(adv["node"], b_node.as_str());
    assert_eq!(adv["worker"], true, "B runs the seed's stages");
    assert!(adv["speed"].as_f64().is_some_and(|s| s > 0.0), "{adv}");
    assert!(
        adv["capacity"]["cpus"].as_u64().is_some_and(|c| c >= 1),
        "{adv}"
    );
    assert!(
        adv["capacity"]["max_tasks"]
            .as_u64()
            .is_some_and(|c| c >= 1),
        "{adv}"
    );
    assert!(adv["load"]["load1"].is_number(), "{adv}");
    assert_eq!(adv["load"]["tasks_running"], 0);
    assert!(
        adv.get("profile").is_none_or(|p| p.is_null()),
        "no [presence]: {adv}"
    );
    assert_eq!(adv["profiles"], serde_json::json!([]));

    let text = b.ok(&["cluster", "status"]);
    assert!(text.starts_with("PEER"), "{text}");
    assert!(
        text.contains("seed") && text.contains("this machine"),
        "{text}"
    );
    assert!(
        text.contains(&format!("join another machine: blut cluster join {token}")),
        "{text}"
    );
    drop(worker);

    // B leaves: membership, the seed it added and the client key go.
    let left = b.ok(&["cluster", "leave"]);
    assert!(left.contains("left the cluster of"), "{left}");
    assert!(!b.data().join("p2p/cluster.json").exists());
    assert!(!b.data().join("p2p/cluster-client.key").exists());
    let peers = std::fs::read_to_string(b.data().join("p2p/peers.json")).unwrap();
    assert!(
        !peers.contains(&a_peer),
        "the seed join added is gone: {peers}"
    );
    assert!(
        b.data().join("p2p/identity.key").exists(),
        "B keeps its identity"
    );
    let (ok, _, err) = b.run(&["cluster", "status"]);
    assert!(!ok && err.contains("not in a cluster"), "{err}");
    assert!(
        b.ok(&["cluster", "leave"]).contains("not in a cluster"),
        "leave is idempotent"
    );

    // A machine cannot join through its own key.
    let a_self = format!("127.0.0.1:{a_port}@{a_pubkey}");
    let (ok, _, err) = a.run(&["cluster", "join", &a_self]);
    assert!(!ok && err.contains("this machine's own key"), "{err}");
    drop(seed);
}
