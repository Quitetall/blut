// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The seal of an invocation record that names its writer
//! (docs/EXPORT_BOUNDARY.md §10).
//!
//! A writer is a host name, a job id and the SHA-256 of the job's custody
//! record, and every entry the job writes to a shared tier carries all
//! three, so anyone who can write the tier could name an Open job of this
//! host in a record of their own, for content of their own. A record that
//! names a writer is sealed: a keyed BLAKE3 of its fields under a key that
//! lives beside the jobs directory of the writer's host and never leaves it
//! (`<jobs>.cache-seal.key`, 32 random bytes, mode 0600). A lookup takes
//! such an entry only when its seal is the one this host's key gives. A
//! host that has no key, or cannot make one, names no writer, so what it
//! writes goes to the restricted partition and no Open job takes it.

use std::path::{Path, PathBuf};

use serde::Serialize;

use super::{CacheRecord, CacheWriter};
use crate::framework::artifact::{ArtifactContentId, InvocationKey};

/// The seal of an invocation record.
pub type Seal = [u8; 32];

/// A seal key.
pub(super) type SealKey = [u8; 32];

/// Separates a seal from any other keyed hash of the same key.
const SEAL_DOMAIN: &str = "blut cache writer seal v1";

/// The fields a seal covers: all of the record but the seal.
#[derive(Serialize)]
struct Sealed<'a> {
    domain: &'static str,
    version: u16,
    invocation_key: InvocationKey,
    content_id: ArtifactContentId,
    kind: &'a str,
    schema: u32,
    writer: &'a CacheWriter,
}

/// Where the seal key of the jobs directory `jobs` lives: beside it, so no
/// scan of the jobs directory meets it.
pub(super) fn key_path(jobs: &Path) -> Option<PathBuf> {
    let mut name = jobs.file_name()?.to_os_string();
    name.push(".cache-seal.key");
    Some(jobs.with_file_name(name))
}

/// The seal key of the jobs directory `jobs`, made on first use when
/// `create`: written whole to a file of its own, then linked into place,
/// so no reader ever sees part of one, and a key another process linked
/// first wins.
pub(super) fn key(jobs: &Path, create: bool) -> Option<SealKey> {
    let path = key_path(jobs)?;
    if let Some(key) = read_key(&path) {
        return Some(key);
    }
    if !create {
        return None;
    }
    if let Err(error) = make_key(&path) {
        tracing::warn!(
            "cache: cannot make the seal key {}: {error}; this host's jobs name no cache writer",
            path.display()
        );
    }
    read_key(&path)
}

fn read_key(path: &Path) -> Option<SealKey> {
    std::fs::read(path).ok()?.try_into().ok()
}

fn make_key(path: &Path) -> std::io::Result<()> {
    use rand::RngCore;
    use std::io::Write;
    let mut key = [0u8; 32];
    rand::rngs::OsRng
        .try_fill_bytes(&mut key)
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{}.tmp", uuid::Uuid::new_v4().simple()));
    let partial = PathBuf::from(name);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = options.open(&partial).and_then(|mut file| {
        file.write_all(&key)?;
        file.sync_all()
    });
    let linked = written.and_then(|()| match std::fs::hard_link(&partial, path) {
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        other => other,
    });
    let _ = std::fs::remove_file(&partial);
    linked
}

/// The seal `key` gives `record`; `None` when it names no writer.
pub(super) fn seal(key: &SealKey, record: &CacheRecord) -> Option<Seal> {
    let writer = record.writer.as_ref()?;
    let fields = bincode::serialize(&Sealed {
        domain: SEAL_DOMAIN,
        version: record.version,
        invocation_key: record.invocation_key,
        content_id: record.content_id,
        kind: &record.kind,
        schema: record.schema,
        writer,
    })
    .ok()?;
    Some(*blake3::keyed_hash(key, &fields).as_bytes())
}

/// Whether `record` names a writer and carries the seal `key` gives it
/// (compared in constant time).
pub(super) fn verify(key: &SealKey, record: &CacheRecord) -> bool {
    match (record.seal, seal(key, record)) {
        (Some(carried), Some(expected)) => {
            blake3::Hash::from_bytes(carried) == blake3::Hash::from_bytes(expected)
        }
        _ => false,
    }
}
