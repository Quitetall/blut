// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Data pins: large files are used where they are and named by their content.
//! Written by package SA-snapshot.

use std::path::{Path, PathBuf};

use blut_types::cookbook::DataPin;

/// Pin `path`, which is relative to `root`, absolute, or starts with `~/`.
#[allow(dead_code)] // read by SA-script, SA-score
pub(crate) fn pin(_root: &Path, _path: &str) -> anyhow::Result<DataPin> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// The file `pin` names, when its content is still what was pinned.
#[allow(dead_code)] // read by SA-node
pub(crate) fn locate(_root: &Path, _pin: &DataPin) -> anyhow::Result<PathBuf> {
    anyhow::bail!("not implemented (SA-snapshot)")
}
