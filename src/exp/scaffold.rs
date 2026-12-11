// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Writes the first declaration of a script from its text, without running it.
//! Written by package SA-script.

use std::path::Path;

use blut_types::cookbook::NodeDecl;

/// A declaration read from a program.
#[allow(dead_code)] // read by EX-spec, EX-arms
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Scaffold {
    /// How to run it.
    pub(crate) decl: NodeDecl,
    /// The interpreter that was found.
    pub(crate) python: Option<String>,
    /// The lock file that was found.
    pub(crate) lock: Option<String>,
    /// Files to leave out of the copy.
    pub(crate) exclude: Vec<String>,
    /// What to tell the person.
    pub(crate) notes: Vec<String>,
}

/// Read the script `script` of the project `root`.
#[allow(dead_code)] // read by EX-spec, EX-arms
pub(crate) fn from_script(
    _root: &Path,
    _python: Option<&str>,
    _script: &str,
) -> anyhow::Result<Scaffold> {
    anyhow::bail!("not implemented (SA-script)")
}

/// Make a declaration of the command `argv`.
#[allow(dead_code)] // read by EX-spec, EX-arms
pub(crate) fn from_command(_root: &Path, _argv: &[String]) -> anyhow::Result<Scaffold> {
    anyhow::bail!("not implemented (SA-script)")
}

/// The data files the scoring function `score` (`file.py:function`) names.
#[allow(dead_code)] // read by EX-spec
pub(crate) fn suite_data(
    _root: &Path,
    _python: Option<&str>,
    _score: &str,
) -> anyhow::Result<Vec<String>> {
    anyhow::bail!("not implemented (SA-script)")
}
