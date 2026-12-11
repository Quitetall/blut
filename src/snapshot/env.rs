// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Environment snapshots: what a Python environment holds, as a list to compare
//! with later. Nothing is copied. Written by package SA-snapshot.

use std::path::{Path, PathBuf};

use blut_types::cookbook::EnvSnapshot;

/// List the packages the interpreter `python` sees. An editable package outside
/// `root` is an error unless `allow_editable` names it.
#[allow(dead_code)] // read by SA-script, SA-score
pub(crate) fn probe(
    _python: &Path,
    _root: &Path,
    _allow_editable: &[String],
) -> anyhow::Result<EnvSnapshot> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// The folders of `root` that Python must import from, relative to it, so that
/// a copy wins over an editable install of the live project.
#[allow(dead_code)] // read by SA-script, SA-score
pub(crate) fn import_roots(_env: &EnvSnapshot, _root: &Path) -> Vec<String> {
    Vec::new()
}

/// An interpreter that had the environment `id` and still exists.
#[allow(dead_code)] // read by SA-node, EX-champion-ops
pub(crate) fn interpreter(_id: &str) -> anyhow::Result<PathBuf> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// How an environment differs from its snapshot.
#[allow(dead_code)] // read by SA-node, SA-preflight
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct EnvCheck {
    /// Packages that changed or are gone, such as `torch 2.9.0 -> 2.10.0`. A
    /// trial must not start.
    pub(crate) changed: Vec<String>,
    /// Packages that are new. A warning.
    pub(crate) added: Vec<String>,
}

/// Compare the environment `id` with what is installed now.
#[allow(dead_code)] // read by SA-node, SA-preflight
pub(crate) fn verify(_id: &str) -> anyhow::Result<EnvCheck> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// Where `env` differs from the lock file `lock`. Information, never an error
/// of the environment.
#[allow(dead_code)] // read by SA-preflight
pub(crate) fn lock_differences(_env: &EnvSnapshot, _lock: &Path) -> anyhow::Result<Vec<String>> {
    anyhow::bail!("not implemented (SA-snapshot)")
}
