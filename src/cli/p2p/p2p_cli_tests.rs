// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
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
    assert!(Cli::try_parse_from(["blut", "p2p", "node", "--dispatch-stage", "p2p-echo"]).is_err());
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
