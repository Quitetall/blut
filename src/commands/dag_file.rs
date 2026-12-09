// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The command DAG TOML (#137, P137): a file of command nodes and their
//! dependencies, lowered to a PlanSpec of command stages.

use std::path::Path;

use anyhow::bail;

use crate::framework::plan_spec::PlanSpec;

/// Lower a command DAG TOML document to a PlanSpec. Relative paths in it are
/// resolved against `_base_dir`.
pub fn lower_toml(_text: &str, _base_dir: &Path) -> anyhow::Result<PlanSpec> {
    bail!("not implemented (#137)")
}
