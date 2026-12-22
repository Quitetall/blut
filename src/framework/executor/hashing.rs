// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Logical output hashing helpers.

use super::*;

/// Logical output hash for a stage — the value downstream stages fold
/// into THEIR cache key. Deterministic stages report the real content
/// address (so byte-identical content at different paths / machines
/// yields the same downstream key — FW-1). Nondet stages report a
/// synthesized fingerprint = hash(stage_name ‖ schema ‖ input_hash ‖
/// args ‖ seed), byte-stable across stochastic re-runs even when ckpt bytes
/// differ.
///
/// `seed` is the node's bound seed (`PlanNode::seed`). It is in the node's
/// own key, so it is in the fingerprint too: else a nondeterministic node
/// bound to a seed (a stage declaring `Seeded` with `DETERMINISTIC = false`,
/// against the `Stage::SEMANTICS` contract) would hand every seed's downstream
/// the same key, and one seed's downstream entries would serve another. A node
/// with no seed adds no bytes, so its fingerprint is unchanged.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_logical_output_hash(
    stage: &dyn StageDyn,
    output: &ErasedArtifact,
    deterministic: bool,
    stage_name: &str,
    schema: u32,
    input_hash: ContentHash,
    canon_args: &[u8],
    seed: Option<u64>,
) -> ContentHash {
    if deterministic {
        return stage
            .output_content_hash(output)
            .unwrap_or_else(|| content_hash_from_erased(output));
    }
    // S4: fold `code_sha` into the NONDET synthesized fingerprint too — else a
    // kernel edit reuses the stale checkpoint through the DOWNSTREAM path (a
    // nondet stage's output hash is synthesized from this, not its bytes), even
    // after the direct cache key changes. Bumped v1→v2 to match the cache bust.
    use sha2::{Digest, Sha256};
    let code_sha = node_code_sha(stage);
    let mut h = Sha256::new();
    h.update(b"blut.nondet.v2");
    h.update([0u8]);
    h.update(stage_name.as_bytes());
    h.update([0u8]);
    h.update(schema.to_le_bytes());
    h.update(input_hash.0);
    h.update((code_sha.len() as u64).to_le_bytes());
    h.update(&code_sha);
    h.update(canon_args);
    if let Some(seed) = seed {
        h.update(b"seed");
        h.update(seed.to_le_bytes());
    }
    ContentHash(h.finalize().into())
}

pub(super) fn content_hash_from_erased(art: &ErasedArtifact) -> ContentHash {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(art.kind.as_bytes());
    h.update(art.schema.to_le_bytes());
    h.update(&art.payload);
    ContentHash(h.finalize().into())
}

/// Logical hash for map element `i` (ADR 0078): derived from the parent's
/// LOGICAL hash + the index, domain-separated. Using the parent's logical
/// hash (which is the synthesized-stable fingerprint for a nondeterministic
/// parent) rather than the element's raw content keeps a shard's downstream
/// cache key stable across reruns even when the sharder isn't deterministic —
/// matching the executor's existing DETERMINISTIC=false discipline.
pub(super) fn map_element_logical(parent_logical: &ContentHash, i: usize) -> ContentHash {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    h.update(b"map-elem");
    h.update(parent_logical.0);
    h.update((i as u64).to_le_bytes());
    ContentHash(h.finalize().into())
}
