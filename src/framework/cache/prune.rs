// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! LRU pruning of a cache root.

use super::*;

/// LRU prune invocation records until the complete cache root is within the
/// limit. A content object is removed only after its final local invocation
/// reference disappears; unreferenced objects from interrupted writes are
/// eligible first. Best-effort I/O failures are logged and skipped.
///
/// Callers must not run pruning concurrently with writers targeting the same
/// root. Addressing, listing, validation, and deletion all flow through the
/// canonical typed object store; cache owns only reference/LRU decisions.
///
/// `max_bytes`: cap, e.g. 50 GiB. Default driven by
/// `$BLUT_CACHE_MAX_GB` (the `cache prune` CLI knob).
///
/// Returns the bytes freed. [`lru_prune_protected`] can keep some artifacts.
pub fn lru_prune(cache_root: &Path, max_bytes: u64) -> std::io::Result<u64> {
    lru_prune_protected(cache_root, max_bytes, &HashSet::new()).map(|report| report.freed_bytes)
}

/// What [`lru_prune_protected`] did.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PruneReport {
    /// Bytes removed.
    pub freed_bytes: u64,
    /// Protected artifacts the limit alone would have removed.
    pub kept_protected: usize,
    /// Their size.
    pub kept_protected_bytes: u64,
    /// Whether the cache is within the limit now.
    pub cap_met: bool,
}

/// [`lru_prune`], except that no artifact in `protected` is removed, nor any
/// invocation record that refers to one, even when the cache then stays over
/// the limit. The report says when that happened.
pub fn lru_prune_protected(
    cache_root: &Path,
    max_bytes: u64,
    protected: &HashSet<ArtifactContentId>,
) -> std::io::Result<PruneReport> {
    let store = BlockingObjectStore::filesystem(cache_root);
    let invocation_objects = store
        .list_namespace(ObjectNamespace::CacheInvocation)
        .map_err(store_io)?;
    let artifact_objects = store
        .list_namespace(ObjectNamespace::Artifact)
        .map_err(store_io)?;
    let mut total = invocation_objects
        .iter()
        .chain(&artifact_objects)
        .fold(0_u64, |sum, object| sum.saturating_add(object.stored_size));
    if total <= max_bytes {
        return Ok(PruneReport {
            cap_met: true,
            ..PruneReport::default()
        });
    }

    let mut entries = Vec::new();
    let mut references: std::collections::HashMap<ArtifactContentId, usize> =
        std::collections::HashMap::new();
    for entry in invocation_objects {
        let content_id = store
            .get(entry.key)
            .ok()
            .flatten()
            .and_then(|bytes| {
                deserialize_capped::<CacheRecord>(&bytes, MAX_CACHE_RECORD_BYTES).ok()
            })
            .filter(|record| record.version == CACHE_RECORD_VERSION)
            .map(|record| record.content_id);
        if let Some(content_id) = content_id {
            *references.entry(content_id).or_default() += 1;
        }
        entries.push((entry, content_id));
    }

    let mut freed = 0u64;
    let mut artifact_by_id: std::collections::HashMap<ArtifactContentId, _> = artifact_objects
        .into_iter()
        .filter_map(|object| match object.key {
            ObjectKey::Artifact(content_id) => Some((content_id, object)),
            _ => None,
        })
        .collect();
    // Protected artifacts this run reached while still over the limit.
    let mut kept: HashSet<ArtifactContentId> = HashSet::new();
    let mut orphans: Vec<_> = artifact_by_id
        .iter()
        .filter(|(content_id, _)| !references.contains_key(content_id))
        .map(|(content_id, object)| (*content_id, *object))
        .collect();
    orphans.sort_by_key(|(_, object)| object.accessed);
    for (content_id, object) in orphans {
        if total <= max_bytes {
            break;
        }
        if protected.contains(&content_id) {
            kept.insert(content_id);
            continue;
        }
        match store.remove(object.key) {
            Ok(true) => {
                total = total.saturating_sub(object.stored_size);
                freed += object.stored_size;
                artifact_by_id.remove(&content_id);
            }
            Ok(false) => {}
            Err(error) => {
                tracing::warn!("lru_prune: failed to remove {}: {error}", object.key);
            }
        }
    }

    entries.sort_by_key(|(object, _)| object.accessed);
    for (object, content_id) in entries {
        if total <= max_bytes {
            break;
        }
        if let Some(content_id) = content_id
            && protected.contains(&content_id)
        {
            kept.insert(content_id);
            continue;
        }
        match store.remove(object.key) {
            Ok(true) => {
                total = total.saturating_sub(object.stored_size);
                freed += object.stored_size;
                if let Some(content_id) = content_id
                    && let Some(count) = references.get_mut(&content_id)
                {
                    *count -= 1;
                    if *count == 0
                        && let Some(artifact) = artifact_by_id.remove(&content_id)
                    {
                        match store.remove(artifact.key) {
                            Ok(true) => {
                                total = total.saturating_sub(artifact.stored_size);
                                freed += artifact.stored_size;
                            }
                            Ok(false) => {}
                            Err(error) => tracing::warn!(
                                "lru_prune: failed to remove {}: {error}",
                                artifact.key
                            ),
                        }
                    }
                }
            }
            Ok(false) => {}
            Err(error) => {
                tracing::warn!("lru_prune: failed to remove {}: {error}", object.key);
            }
        }
    }
    let kept_sizes = kept.iter().filter_map(|id| artifact_by_id.get(id));
    Ok(PruneReport {
        freed_bytes: freed,
        kept_protected: kept_sizes.clone().count(),
        kept_protected_bytes: kept_sizes.map(|object| object.stored_size).sum(),
        cap_met: total <= max_bytes,
    })
}

#[cfg(test)]
pub(super) fn dir_size(path: &Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let m = entry.metadata()?;
        if m.is_dir() {
            total = total.saturating_add(dir_size(&entry.path())?);
        } else {
            total = total.saturating_add(m.len());
        }
    }
    Ok(total)
}
