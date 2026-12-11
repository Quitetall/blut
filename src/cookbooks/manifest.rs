// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reads and checks `blut-cookbook.toml`, and the same declarations in an
//! experiment or arm file, so a script and a cookbook node obey the same rules.
//! Nothing a manifest names is run. Written by package CF-manifest.

use std::collections::BTreeMap;
use std::path::Path;

use blut_types::cookbook::{ArgDecl, CookbookManifest, NodeDecl};
use blut_types::experiment::{Finding, FindingLevel};

/// Read the manifest of the cookbook at `dir`.
pub fn load(_dir: &Path) -> anyhow::Result<CookbookManifest> {
    anyhow::bail!("not implemented (CF-manifest)")
}

/// Read an `args` table: a full declaration per name, or just its default. The
/// error lists everything that is wrong.
pub fn parse_args_table(_table: &toml::Value) -> Result<BTreeMap<String, ArgDecl>, Vec<String>> {
    Err(vec!["not implemented (CF-manifest)".to_string()])
}

/// Where a node is declared.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclSite {
    /// In a cookbook, whose paths all stay inside its folder.
    Cookbook,
    /// In an experiment or arm file, which may name data anywhere.
    Experiment,
}

/// Everything that is wrong with `node`. Empty means it is valid.
pub fn validate_node(_node: &NodeDecl, _site: DeclSite) -> Vec<Finding> {
    // Refuse until there is a check: an empty list would call every node valid.
    vec![Finding::new(
        "cookbook.unchecked",
        FindingLevel::Error,
        "not implemented (CF-manifest)",
    )]
}
