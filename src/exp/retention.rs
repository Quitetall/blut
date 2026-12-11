// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! What `blut cache prune` must keep for experiments: the checkpoints of
//! champions, rollback targets and open arms, and the code they need.
//! Filled in by package EX-champion-ops; until then nothing is protected.

use std::collections::HashSet;

use crate::framework::artifact::ArtifactContentId;

/// The artifacts the cache must keep. An error stops the prune.
pub(crate) fn protected_content_ids() -> anyhow::Result<HashSet<ArtifactContentId>> {
    Ok(HashSet::new())
}

/// The code snapshots the snapshot store must keep. An error stops the prune.
pub(crate) fn protected_snapshot_ids() -> anyhow::Result<HashSet<String>> {
    Ok(HashSet::new())
}
