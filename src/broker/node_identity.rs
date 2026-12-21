// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! This machine's stable node identity (P8, docs/PARTICIPATION.md), which
//! duration samples and calibrated speeds are keyed by.
//!
//! The identity is chosen once and kept in `<admission_state_dir>/node.json`,
//! so it does not change when a p2p key is generated later or a binary is
//! built with other features. The first choice is, in order:
//!
//! 1. the mesh identity, when this build has the `p2p` feature and
//!    `<data_dir>/p2p/identity.key` exists: `peer-<PeerId short hex>`, the
//!    id `blut p2p` shows;
//! 2. else a host id derived from `/etc/machine-id`:
//!    `host-<16 hex of blake3("blut-node-id/v1\n" + machine-id)>`, so the
//!    machine id itself is never written;
//! 3. else a random host id, `host-<16 hex>`.
//!
//! `$BLUT_NODE_ID`, when set and non-empty, replaces the identity and
//! writes nothing (a test and fixture override, like `$BLUT_BOOT_ID`).

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{Result, TrainError};

/// The identity's file under `paths::admission_state_dir()`.
pub const NODE_FILE: &str = "node.json";
/// Overrides the identity; nothing is written.
pub const NODE_ID_ENV: &str = "BLUT_NODE_ID";
const NODE_SCHEMA: &str = "blut.node-identity/v1";
const MACHINE_ID_FILE: &str = "/etc/machine-id";
const HOST_ID_DOMAIN: &[u8] = b"blut-node-id/v1\n";

/// Where an identity came from.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdSource {
    /// `$BLUT_NODE_ID`.
    Env,
    /// The p2p mesh identity key.
    Peer,
    /// `/etc/machine-id`, hashed.
    MachineId,
    /// Random, when neither was available.
    Random,
}

/// This node's identity as `node.json` records it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeIdentity {
    /// `blut.node-identity/v1`.
    #[serde(default)]
    pub schema: String,
    /// The identity.
    pub id: String,
    /// Where it came from when it was chosen.
    pub source: IdSource,
    /// When it was chosen (unix ms); 0 for `$BLUT_NODE_ID`.
    #[serde(default)]
    pub created_unix_ms: u64,
}

impl NodeIdentity {
    fn new(id: String, source: IdSource, created_unix_ms: u64) -> Self {
        Self {
            schema: NODE_SCHEMA.to_string(),
            id,
            source,
            created_unix_ms,
        }
    }
}

/// This node's identity: `$BLUT_NODE_ID`, else `node.json` under the
/// admission state directory, which is written on first use.
pub fn local() -> Result<NodeIdentity> {
    if let Some(id) = env_override() {
        return Ok(NodeIdentity::new(id, IdSource::Env, 0));
    }
    let dir = crate::paths::admission_state_dir()?;
    local_in(&dir, peer_id, machine_id)
}

/// This node's identity if one is already chosen: `$BLUT_NODE_ID`, else
/// `node.json` when it exists. Unlike [`local`] it never writes, so a viewer
/// can call it without choosing an identity as a side effect. `None` when
/// none is recorded or the file does not read.
pub fn recorded() -> Option<NodeIdentity> {
    if let Some(id) = env_override() {
        return Some(NodeIdentity::new(id, IdSource::Env, 0));
    }
    let dir = crate::paths::locate_admission_state_dir().ok()?;
    read(&dir.join(NODE_FILE)).ok().flatten()
}

/// [`local`]'s id, or `None` (with a warning) when it cannot be read or
/// written.
pub fn local_id() -> Option<String> {
    match local() {
        Ok(identity) => Some(identity.id),
        Err(e) => {
            tracing::warn!("node identity: {e}");
            None
        }
    }
}

fn env_override() -> Option<String> {
    std::env::var(NODE_ID_ENV)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// The identity recorded in `dir`, else a new one from `peer`, `machine`
/// or chance, recorded there. Two processes choosing at once agree: the
/// file is linked into place only when absent, and the loser reads the
/// winner's.
fn local_in(
    dir: &Path,
    peer: impl FnOnce() -> Option<String>,
    machine: impl FnOnce() -> Option<String>,
) -> Result<NodeIdentity> {
    let path = dir.join(NODE_FILE);
    if let Some(identity) = read(&path)? {
        return Ok(identity);
    }
    let now = now_unix_ms();
    let identity = match (peer(), machine()) {
        (Some(peer), _) => NodeIdentity::new(peer, IdSource::Peer, now),
        (None, Some(machine)) => NodeIdentity::new(host_id(&machine), IdSource::MachineId, now),
        (None, None) => NodeIdentity::new(random_host_id(), IdSource::Random, now),
    };
    let body = serde_json::to_vec_pretty(&identity)
        .map_err(|e| TrainError::other(format!("serialize {NODE_FILE}: {e}")))?;
    let tmp = dir.join(format!("{NODE_FILE}.{}.tmp", std::process::id()));
    let io = |path: &Path| {
        let path = path.to_path_buf();
        move |source| TrainError::Io { path, source }
    };
    std::fs::write(&tmp, &body).map_err(io(&tmp))?;
    let linked = std::fs::hard_link(&tmp, &path);
    let _ = std::fs::remove_file(&tmp);
    match linked {
        Ok(()) => Ok(identity),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            read(&path)?.ok_or_else(|| TrainError::other(format!("{}: unreadable", path.display())))
        }
        Err(source) => Err(TrainError::Io { path, source }),
    }
}

/// `node.json`, `None` when absent. A file that does not parse is an
/// error: replacing it would change the identity history is keyed by.
fn read(path: &Path) -> Result<Option<NodeIdentity>> {
    let body = match std::fs::read(path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(TrainError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let identity: NodeIdentity = serde_json::from_slice(&body)
        .map_err(|e| TrainError::other(format!("{}: {e}", path.display())))?;
    if identity.id.trim().is_empty() {
        return Err(TrainError::other(format!("{}: empty id", path.display())));
    }
    Ok(Some(identity))
}

/// `host-<16 hex>` of `machine_id`, hashed so the machine id never leaves
/// this file.
fn host_id(machine_id: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(HOST_ID_DOMAIN);
    hasher.update(machine_id.trim().as_bytes());
    format!("host-{}", hex(&hasher.finalize().as_bytes()[..8]))
}

fn random_host_id() -> String {
    let mut bytes = [0u8; 8];
    rand::RngCore::fill_bytes(&mut rand::rngs::OsRng, &mut bytes);
    format!("host-{}", hex(&bytes))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn machine_id() -> Option<String> {
    std::fs::read_to_string(MACHINE_ID_FILE)
        .ok()
        .map(|id| id.trim().to_string())
        .filter(|id| !id.is_empty())
}

/// The mesh identity (`peer-<short>`), when this build has `p2p` and the
/// default identity key exists.
#[cfg(feature = "p2p")]
fn peer_id() -> Option<String> {
    peer_id_at(
        &crate::paths::data_dir()
            .ok()?
            .join("p2p")
            .join("identity.key"),
    )
}

/// The mesh identity of the key at `path`.
#[cfg(feature = "p2p")]
fn peer_id_at(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let arr: [u8; 64] = bytes.as_slice().try_into().ok()?;
    let kp = crate::p2p::crypto::KeyPair::from_bytes(&arr);
    Some(format!(
        "peer-{}",
        crate::p2p::peer::PeerId::from_pubkey(&kp.verifying).short()
    ))
}

#[cfg(not(feature = "p2p"))]
fn peer_id() -> Option<String> {
    None
}

fn now_unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_choice_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let first = local_in(dir.path(), || None, || Some("abc123\n".into())).unwrap();
        assert_eq!(first.source, IdSource::MachineId);
        assert_eq!(first.id, host_id("abc123"));
        assert!(first.id.starts_with("host-") && first.id.len() == 21);
        assert!(!first.id.contains("abc123"), "the machine id is hashed");
        // A p2p key that appears later does not change the identity.
        let again = local_in(dir.path(), || Some("peer-x".into()), || None).unwrap();
        assert_eq!(again, first);
        let written = std::fs::read_to_string(dir.path().join(NODE_FILE)).unwrap();
        assert!(written.contains(NODE_SCHEMA), "{written}");
    }

    #[test]
    fn peer_wins_then_machine_then_chance() {
        let peer = tempfile::tempdir().unwrap();
        let id = local_in(peer.path(), || Some("peer-1".into()), || Some("m".into())).unwrap();
        assert_eq!((id.id.as_str(), id.source), ("peer-1", IdSource::Peer));
        let random = tempfile::tempdir().unwrap();
        let id = local_in(random.path(), || None, || None).unwrap();
        assert_eq!(id.source, IdSource::Random);
        assert!(id.id.starts_with("host-"));
        let other = tempfile::tempdir().unwrap();
        assert_ne!(local_in(other.path(), || None, || None).unwrap().id, id.id);
    }

    #[cfg(feature = "p2p")]
    #[test]
    fn the_peer_id_is_the_mesh_identity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("identity.key");
        assert_eq!(peer_id_at(&path), None);
        let kp = crate::p2p::crypto::KeyPair::generate();
        std::fs::write(&path, kp.to_bytes()).unwrap();
        let expected = crate::p2p::peer::PeerId::from_pubkey(&kp.verifying).short();
        assert_eq!(peer_id_at(&path), Some(format!("peer-{expected}")));
    }

    #[test]
    fn a_corrupt_identity_is_an_error_not_a_new_identity() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(NODE_FILE), "{not json").unwrap();
        assert!(local_in(dir.path(), || None, || Some("m".into())).is_err());
    }
}
