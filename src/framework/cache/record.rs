// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! On-disk cache records and objects: encoding, bounded reads,
//! verification, quarantine and repair.

use super::*;

#[cfg(test)]
pub(super) fn record_path(base: &Path, key: InvocationKey) -> PathBuf {
    base.join(ObjectKey::CacheInvocation(key).relative_path())
}

#[cfg(test)]
pub(super) fn object_path(base: &Path, content_id: ArtifactContentId) -> PathBuf {
    base.join(ObjectKey::Artifact(content_id).relative_path())
}

pub(super) fn ensure_cache_bytes_bound(
    bytes: &[u8],
    max_bytes: u64,
    label: &str,
) -> std::io::Result<()> {
    if bytes.len() as u64 > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "cache {label} is {} bytes, above its {max_bytes}-byte bound",
                bytes.len()
            ),
        ));
    }
    Ok(())
}

pub(super) fn read_file_capped(path: &Path, max_bytes: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;

    let file = std::fs::File::open(path)?;
    let size = file.metadata()?.len();
    if size > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "cache file {} is {size} bytes, above its {max_bytes}-byte bound",
                path.display()
            ),
        ));
    }
    let capacity = usize::try_from(size).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("cache file {} does not fit address space", path.display()),
        )
    })?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(capacity).map_err(|error| {
        std::io::Error::other(format!(
            "reserve {capacity} bytes for cache file {}: {error}",
            path.display()
        ))
    })?;
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("cache file {} grew beyond its bound", path.display()),
        ));
    }
    Ok(bytes)
}

pub(super) fn deserialize_capped<T: DeserializeOwned>(
    bytes: &[u8],
    max_bytes: u64,
) -> bincode::Result<T> {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
        .with_limit(max_bytes)
        .deserialize(bytes)
}

/// Encode metadata ahead of the existing pack allocation. `StoredArtifact`'s
/// bincode layout is `manifest || vec_length || pack`, so serializing only the
/// manifest and writing the vector length preserves byte compatibility while
/// avoiding a second full-pack allocation.
pub(super) fn encode_stored(stored: StoredArtifact) -> std::io::Result<Vec<u8>> {
    let manifest_bytes = bincode::serialize(&stored.manifest).map_err(cache_encode_io)?;
    ensure_cache_bytes_bound(
        &manifest_bytes,
        MAX_CACHE_MANIFEST_BYTES,
        "artifact manifest",
    )?;
    let prefix_len = std::mem::size_of::<u64>()
        .checked_add(manifest_bytes.len())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cache object size overflow",
            )
        })?;
    let final_len = prefix_len.checked_add(stored.pack.len()).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "cache object size overflow",
        )
    })?;
    if final_len as u64 > MAX_OBJECT_SIZE {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "cache content object is {final_len} bytes, above its {MAX_OBJECT_SIZE}-byte bound"
            ),
        ));
    }

    let mut object = stored.pack;
    object.try_reserve_exact(prefix_len).map_err(|error| {
        std::io::Error::other(format!(
            "reserve {prefix_len} bytes for cache object header: {error}"
        ))
    })?;
    let pack_len = object.len();
    object.resize(final_len, 0);
    object.copy_within(..pack_len, prefix_len);
    object[..manifest_bytes.len()].copy_from_slice(&manifest_bytes);
    object[manifest_bytes.len()..prefix_len].copy_from_slice(&(pack_len as u64).to_le_bytes());
    Ok(object)
}

/// Decode the manifest, then compact pack bytes over the header in the same
/// allocation returned by the object store.
pub(super) fn decode_stored(mut object: Vec<u8>) -> std::io::Result<StoredArtifact> {
    use std::io::Cursor;

    ensure_cache_bytes_bound(&object, MAX_OBJECT_SIZE, "content object")?;
    let mut cursor = Cursor::new(object.as_slice());
    let manifest = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .allow_trailing_bytes()
        .with_limit(MAX_CACHE_MANIFEST_BYTES)
        .deserialize_from::<_, crate::framework::artifact_store::ArtifactManifest>(&mut cursor)
        .map_err(cache_encode_io)?;
    let manifest_end = usize::try_from(cursor.position()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "cache manifest does not fit address space",
        )
    })?;
    let pack_offset = manifest_end
        .checked_add(std::mem::size_of::<u64>())
        .filter(|offset| *offset <= object.len())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cache pack length is truncated",
            )
        })?;
    let declared_pack_len = u64::from_le_bytes(
        object[manifest_end..pack_offset]
            .try_into()
            .expect("fixed length slice"),
    );
    let pack_len = object.len() - pack_offset;
    if declared_pack_len != pack_len as u64 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("cache pack length {declared_pack_len} != stored {pack_len}"),
        ));
    }
    object.copy_within(pack_offset.., 0);
    object.truncate(pack_len);
    Ok(StoredArtifact {
        manifest,
        pack: object,
    })
}

/// What checking one value read from a cache tier found.
pub(super) enum Verdict<T> {
    Valid(T),
    /// Not usable here, but not corrupt either: a record of another version
    /// or output contract, or a local I/O failure while restoring. A miss
    /// that leaves the entry alone.
    Miss,
    /// The bytes fail a check against the address they were read from. A
    /// miss, and the entry is quarantined. The reason never quotes the
    /// payload.
    Corrupt(String),
}

/// A store error that means the stored bytes are bad (an envelope that fails
/// its checksum, an impossible size), as opposed to an I/O failure.
pub(super) fn store_corruption(
    error: &crate::framework::object_store::StoreError,
) -> Option<String> {
    use crate::framework::object_store::StoreError;
    matches!(
        error,
        StoreError::Corrupt { .. } | StoreError::HashMismatch { .. } | StoreError::TooLarge { .. }
    )
    .then(|| error.to_string())
}

/// A restore failure that means the object is bad. Reasons that would quote
/// a path from the payload are replaced by a fixed description.
pub(super) fn restore_corruption(
    error: &crate::framework::artifact_store::ArtifactStoreError,
) -> Option<String> {
    use crate::framework::artifact_store::ArtifactStoreError as E;
    match error {
        E::BlobHash { .. }
        | E::BlobLength { .. }
        | E::ContentMismatch { .. }
        | E::IdentityBinding { .. }
        | E::MalformedPack(_)
        | E::TooLarge { .. }
        | E::Undecodable
        | E::Rebase => Some(error.to_string()),
        E::FileHash { .. } => Some("a packed file failed its hash".into()),
        E::UnsafePath { .. } => Some("the pack names an unsafe path".into()),
        _ => None,
    }
}

/// An invocation record as version 1 lays it out: no writer.
#[derive(Serialize, Deserialize)]
struct RecordBytesV1 {
    version: u16,
    invocation_key: InvocationKey,
    content_id: ArtifactContentId,
    kind: String,
    schema: u32,
}

/// An invocation record as version 2 laid it out: with its writer, and
/// no seal. Still decoded, so an insert replaces one; never taken.
#[derive(Serialize, Deserialize)]
struct RecordBytesV2 {
    version: u16,
    invocation_key: InvocationKey,
    content_id: ArtifactContentId,
    kind: String,
    schema: u32,
    writer: CacheWriter,
}

/// An invocation record as version 3 lays it out: with its writer and
/// the seal of its writer's host.
#[derive(Serialize, Deserialize)]
struct RecordBytesV3 {
    version: u16,
    invocation_key: InvocationKey,
    content_id: ArtifactContentId,
    kind: String,
    schema: u32,
    writer: CacheWriter,
    seal: super::seal::Seal,
}

/// The bytes of `record`: version 1's layout when it names no writer,
/// version 3's when it names one with its seal, version 2's when it names
/// one without.
pub(super) fn encode_record(record: &CacheRecord) -> std::io::Result<Vec<u8>> {
    let encoded = match (&record.writer, record.seal) {
        (None, _) => bincode::serialize(&RecordBytesV1 {
            version: record.version,
            invocation_key: record.invocation_key,
            content_id: record.content_id,
            kind: record.kind.clone(),
            schema: record.schema,
        }),
        (Some(writer), Some(seal)) => bincode::serialize(&RecordBytesV3 {
            version: record.version,
            invocation_key: record.invocation_key,
            content_id: record.content_id,
            kind: record.kind.clone(),
            schema: record.schema,
            writer: writer.clone(),
            seal,
        }),
        (Some(writer), None) => bincode::serialize(&RecordBytesV2 {
            version: record.version,
            invocation_key: record.invocation_key,
            content_id: record.content_id,
            kind: record.kind.clone(),
            schema: record.schema,
            writer: writer.clone(),
        }),
    };
    encoded.map_err(cache_encode_io)
}

/// Decode an invocation record of any layout, each exactly (no trailing
/// byte), within its bound.
pub(super) fn decode_record(bytes: &[u8]) -> bincode::Result<CacheRecord> {
    if let Ok(record) = deserialize_capped::<RecordBytesV1>(bytes, MAX_CACHE_RECORD_BYTES) {
        return Ok(CacheRecord {
            version: record.version,
            invocation_key: record.invocation_key,
            content_id: record.content_id,
            kind: record.kind,
            schema: record.schema,
            writer: None,
            seal: None,
        });
    }
    if let Ok(record) = deserialize_capped::<RecordBytesV3>(bytes, MAX_CACHE_RECORD_BYTES) {
        return Ok(CacheRecord {
            version: record.version,
            invocation_key: record.invocation_key,
            content_id: record.content_id,
            kind: record.kind,
            schema: record.schema,
            writer: Some(record.writer),
            seal: Some(record.seal),
        });
    }
    let record = deserialize_capped::<RecordBytesV2>(bytes, MAX_CACHE_RECORD_BYTES)?;
    Ok(CacheRecord {
        version: record.version,
        invocation_key: record.invocation_key,
        content_id: record.content_id,
        kind: record.kind,
        schema: record.schema,
        writer: Some(record.writer),
        seal: None,
    })
}

/// Whether `record` is of a version this build reads: 1 without a writer,
/// 3 with one and its seal. Version 2 (a writer, no seal) is not.
pub(super) fn known_version(record: &CacheRecord) -> bool {
    match (&record.writer, &record.seal) {
        (None, None) => record.version == CACHE_RECORD_VERSION,
        (Some(_), Some(_)) => record.version == CACHE_RECORD_VERSION_WRITER,
        _ => false,
    }
}

/// Decode an invocation record read under `key`. It must decode and name
/// `key`; one for another version or output contract is a plain miss.
pub(super) fn check_record(
    bytes: &[u8],
    key: InvocationKey,
    stage: &dyn StageDyn,
    source: &Path,
) -> Verdict<CacheRecord> {
    let Ok(record) = decode_record(bytes) else {
        return Verdict::Corrupt("the invocation record does not decode".into());
    };
    if record.invocation_key != key {
        return Verdict::Corrupt(format!(
            "the invocation record names key {}",
            record.invocation_key.to_hex()
        ));
    }
    if !known_version(&record)
        || record.kind != stage.output_kind()
        || record.schema != stage.output_schema()
    {
        tracing::warn!(
            "cache: invocation record contract mismatch at {}; treating as miss",
            source.display()
        );
        return Verdict::Miss;
    }
    Verdict::Valid(record)
}

/// Decode a content object read under `record.content_id` and restore it
/// beneath `into_stage_dir`. Restore recomputes the pack hash and the content
/// id from the bytes received, so a changed byte anywhere is caught here.
/// With the artifact, the SHA-256 of each of its files, as the content
/// object's manifest records them (the export boundary's hash bridge).
pub(super) fn materialize(
    record: &CacheRecord,
    object_bytes: Vec<u8>,
    stage: &dyn StageDyn,
    into_stage_dir: &Path,
    source: &Path,
) -> Verdict<(ErasedArtifact, Vec<crate::framework::FileDigest>)> {
    let Ok(stored) = decode_stored(object_bytes) else {
        return Verdict::Corrupt("the content object does not decode".into());
    };
    if stored.manifest.content_id != record.content_id {
        return Verdict::Corrupt(format!(
            "the content object names content id {}",
            stored.manifest.content_id
        ));
    }
    if stored.manifest.kind != record.kind || stored.manifest.schema != record.schema {
        tracing::warn!(
            "cache: content object contract mismatch at {}; treating as miss",
            source.display()
        );
        return Verdict::Miss;
    }
    let files = stored
        .manifest
        .files
        .iter()
        .map(|file| crate::framework::FileDigest::new(file.rel.clone(), file.hash.to_hex()))
        .collect();
    match restore(
        stage,
        &stored,
        into_stage_dir,
        ArtifactRole::Output,
        Some(record.content_id),
    ) {
        Ok(artifact) => Verdict::Valid((artifact, files)),
        Err(error) => match restore_corruption(&error) {
            Some(reason) => Verdict::Corrupt(reason),
            None => {
                tracing::warn!(
                    "cache: failed to restore content object at {}: {error}; treating as miss",
                    source.display()
                );
                Verdict::Miss
            }
        },
    }
}

/// One local tier's lookup: the invocation record, then its content object.
/// An entry whose record `takes` refuses (one whose writer it does not
/// take, or that names none where it requires one) is a miss, and stays.
pub(super) fn lookup_local(
    base: &Path,
    key: InvocationKey,
    stage: &dyn StageDyn,
    into_stage_dir: &Path,
    takes: &dyn Fn(&CacheRecord) -> bool,
) -> Option<CacheHit> {
    let store = BlockingObjectStore::filesystem(base);
    let record_key = ObjectKey::CacheInvocation(key);
    let record_path = store
        .filesystem_path(record_key)
        .expect("filesystem store exposes paths");
    let record_bytes = match store.get(record_key) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return None,
        Err(error) => {
            match store_corruption(&error) {
                Some(reason) => quarantine_local(base, record_key, &reason),
                None => tracing::warn!(
                    "cache: read {}: {error}; treating as miss",
                    record_path.display()
                ),
            }
            return None;
        }
    };
    let record = match check_record(&record_bytes, key, stage, &record_path) {
        Verdict::Valid(record) => record,
        Verdict::Miss => return None,
        Verdict::Corrupt(reason) => {
            quarantine_local(base, record_key, &reason);
            return None;
        }
    };
    if !takes(&record) {
        return None;
    }
    let object_key = ObjectKey::Artifact(record.content_id);
    let object_path = store
        .filesystem_path(object_key)
        .expect("filesystem store exposes paths");
    let object_bytes = match store.get(object_key) {
        Ok(Some(bytes)) => bytes,
        Ok(None) => return None,
        Err(error) => {
            match store_corruption(&error) {
                Some(reason) => discard_local_object(&store, base, record_key, object_key, &reason),
                None => tracing::warn!(
                    "cache: read {}: {error}; treating as miss",
                    object_path.display()
                ),
            }
            return None;
        }
    };
    match materialize(&record, object_bytes, stage, into_stage_dir, &object_path) {
        Verdict::Valid((artifact, files)) => Some(CacheHit {
            artifact,
            content_id: record.content_id,
            tier: CacheTier::Local,
            files,
        }),
        Verdict::Miss => None,
        Verdict::Corrupt(reason) => {
            discard_local_object(&store, base, record_key, object_key, &reason);
            None
        }
    }
}

/// Quarantine a corrupt content object and drop the invocation record that
/// led to it, so the rerun publishes a fresh pair instead of colliding with a
/// record whose object is gone.
pub(super) fn discard_local_object(
    store: &BlockingObjectStore,
    base: &Path,
    record_key: ObjectKey,
    object_key: ObjectKey,
    reason: &str,
) {
    quarantine_local(base, object_key, reason);
    if let Err(error) = store.remove(record_key) {
        tracing::warn!(
            "cache: could not drop the invocation record {} of a corrupt object: {error}",
            record_key.digest().to_hex()
        );
    }
}

/// Move a corrupt local entry to `<base>/quarantine/<id>-<unix_ms>`. When it
/// cannot be moved it is deleted, so it is never read again.
///
/// Two lookups racing on one corrupt entry move it once; the other finds it
/// gone. A writer republishing the key between the read and the move can lose
/// its fresh entry to the quarantine, which costs one more miss.
pub(super) fn quarantine_local(base: &Path, key: ObjectKey, reason: &str) {
    let id = key.digest().to_hex();
    let source = base.join(key.relative_path());
    let directory = base.join(QUARANTINE_DIR);
    let moved = std::fs::create_dir_all(&directory).and_then(|()| {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_millis());
        let mut target = directory.join(format!("{id}-{stamp}"));
        let mut attempt = 1;
        while target.exists() {
            target = directory.join(format!("{id}-{stamp}-{attempt}"));
            attempt += 1;
        }
        std::fs::rename(&source, &target).map(|()| target)
    });
    match moved {
        Ok(target) => tracing::warn!(
            "quarantined corrupt cache entry {id}: {reason}; moved to {}",
            target.display()
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            let removed = match std::fs::remove_file(&source) {
                Ok(()) => "removed it".to_string(),
                Err(remove) => format!("could not remove it either: {remove}"),
            };
            tracing::warn!(
                "quarantined corrupt cache entry {id}: {reason}; could not move it ({error}), {removed}"
            );
        }
    }
}

/// Delete a corrupt entry's keys from the remote tier, the first key naming
/// the entry. A tier that refuses keeps it; the lookup is a miss either way.
pub(super) fn discard_remote(remote: &dyn RemoteTier, keys: &[ObjectKey], reason: &str) {
    let Some(first) = keys.first() else {
        return;
    };
    let id = first.digest().to_hex();
    let refused: Vec<String> = keys
        .iter()
        .filter_map(|key| {
            remote
                .delete(&key.relative_path())
                .err()
                .map(|error| format!("{key}: {error}"))
        })
        .collect();
    if refused.is_empty() {
        tracing::warn!(
            "quarantined corrupt cache entry {id}: {reason}; deleted it from the remote tier"
        );
    } else {
        tracing::warn!(
            "quarantined corrupt cache entry {id}: {reason}; the remote tier kept it ({})",
            refused.join("; ")
        );
    }
}

pub(super) fn cache_encode_io(error: bincode::Error) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, error)
}

pub(super) fn store_io(error: crate::framework::object_store::StoreError) -> std::io::Error {
    std::io::Error::other(error)
}

pub(super) fn put_local_repairing_corrupt(
    store: &BlockingObjectStore,
    key: ObjectKey,
    bytes: &[u8],
) -> std::io::Result<()> {
    match store.put(key, bytes) {
        Ok(_) => Ok(()),
        Err(crate::framework::object_store::StoreError::Corrupt { .. }) => {
            store.remove(key).map_err(store_io)?;
            store.put(key, bytes).map(|_| ()).map_err(store_io)
        }
        Err(error) => Err(store_io(error)),
    }
}

pub(super) fn artifact_store_io(
    error: crate::framework::artifact_store::ArtifactStoreError,
) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, error)
}
