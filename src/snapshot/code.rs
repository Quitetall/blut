// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Code snapshots: a project's files, copied and named by their content.
//! Written by package SA-snapshot.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use blut_types::cookbook::CodeSnapshot;

/// Which files of a project are copied.
#[allow(dead_code)] // read by SA-script, SA-score, CF-catalog
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CodeRules {
    /// Files to add although git ignores them.
    pub(crate) include: Vec<String>,
    /// Files to leave out.
    pub(crate) exclude: Vec<String>,
    /// When not empty, exactly these files.
    pub(crate) only: Vec<String>,
    /// Folders Python imports from. Compiled modules in them are copied
    /// although git ignores them.
    pub(crate) import_roots: Vec<String>,
}

/// Copy the files of the project `root` that `rules` select. Nothing in it is
/// run.
#[allow(dead_code)] // read by SA-script, SA-score, CF-catalog
pub(crate) fn take(_root: &Path, _rules: &CodeRules) -> anyhow::Result<CodeSnapshot> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// The snapshot `id` and the directory of its files.
#[allow(dead_code)] // read by SA-script, EX-champion-ops
pub(crate) fn open(_id: &str) -> anyhow::Result<(CodeSnapshot, PathBuf)> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// Write the files of snapshot `id` into `dest`, checking each against its
/// digest.
#[allow(dead_code)] // read by SA-node
pub(crate) fn materialize(_id: &str, _dest: &Path) -> anyhow::Result<()> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// How a file differs between two snapshots.
#[non_exhaustive]
#[allow(dead_code)] // read by EX-arms, SA-preflight
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileChange {
    /// Only the second has it.
    Added,
    /// Only the first has it.
    Removed,
    /// Both have it, with different content.
    Changed {
        /// Lines added.
        plus: u64,
        /// Lines removed.
        minus: u64,
    },
}

/// What differs between the snapshots `from` and `to`, by path.
#[allow(dead_code)] // read by EX-arms, SA-preflight
pub(crate) fn diff(_from: &str, _to: &str) -> anyhow::Result<Vec<(String, FileChange)>> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// Remove the snapshots that are not in `keep` and were not used for
/// `older_than`. Returns the bytes freed. There are none to remove yet.
pub(crate) fn prune_unprotected(
    _keep: &HashSet<String>,
    _older_than: Duration,
) -> anyhow::Result<u64> {
    Ok(0)
}
