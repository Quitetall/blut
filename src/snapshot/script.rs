// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reads a Python script's text without running it. Written by package
//! SA-snapshot.

use std::collections::BTreeMap;
use std::path::Path;

use blut_types::cookbook::ArgDecl;

/// What a script's text says about it.
#[allow(dead_code)] // read by SA-script, SA-preflight
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ScriptFacts {
    /// Its command-line arguments.
    pub(crate) args: BTreeMap<String, ArgDecl>,
    /// Arguments whose default names an existing path.
    pub(crate) path_args: BTreeMap<String, String>,
    /// Its flags as written, such as `--seed`.
    pub(crate) flags: Vec<String>,
    /// Arguments that could not be read, with their line.
    pub(crate) unreadable: Vec<String>,
    /// Its top-level functions.
    pub(crate) functions: Vec<String>,
    /// Whether it has an `if __name__ == "__main__"` guard.
    pub(crate) main_guard: bool,
    /// Whether it mentions a seed.
    pub(crate) mentions_seed: bool,
    /// Other strings in it that name an existing path.
    pub(crate) path_literals: Vec<String>,
    /// Calls that download data or weights by name.
    pub(crate) fetches: Vec<String>,
}

/// Read `file` with the parser of the interpreter `python`.
#[allow(dead_code)] // read by SA-script, SA-preflight
pub(crate) fn read(_python: &Path, _file: &Path) -> anyhow::Result<ScriptFacts> {
    anyhow::bail!("not implemented (SA-snapshot)")
}

/// `file` and every file of the project `root` it imports, through the import
/// folders `roots`.
#[allow(dead_code)] // read by SA-score
pub(crate) fn import_closure(
    _python: &Path,
    _root: &Path,
    _file: &str,
    _roots: &[String],
) -> anyhow::Result<Vec<String>> {
    anyhow::bail!("not implemented (SA-snapshot)")
}
