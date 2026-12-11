// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Makes the command line of a node. It is the only place that does. A value
//! stays one argument whatever it contains, and nothing passes through a shell.
//! Written by package CF-manifest.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blut_types::cookbook::ArgDecl;
use serde_json::{Map, Value};

/// What the placeholders of a command line stand for.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct Bindings<'a> {
    /// The values of the arguments.
    pub args: &'a Map<String, Value>,
    /// Their declarations.
    pub decls: &'a BTreeMap<String, ArgDecl>,
    /// The trial's seed.
    pub seed: Option<u64>,
    /// The copy of the project the program runs in.
    pub work: &'a Path,
    /// The output directory.
    pub out_dir: &'a Path,
    /// Where each input is.
    pub inputs: &'a BTreeMap<String, PathBuf>,
    /// Where each output goes.
    pub outputs: &'a BTreeMap<String, PathBuf>,
    /// The interpreter `python` stands for.
    pub python: Option<&'a Path>,
    /// Paths only the engine binds, such as `{helper}`.
    pub extra: &'a BTreeMap<String, PathBuf>,
}

static NO_PATHS: BTreeMap<String, PathBuf> = BTreeMap::new();

impl<'a> Bindings<'a> {
    /// The arguments `args`, declared as `decls`, for a program that runs in
    /// `work` and writes to `out_dir`.
    pub fn new(
        args: &'a Map<String, Value>,
        decls: &'a BTreeMap<String, ArgDecl>,
        work: &'a Path,
        out_dir: &'a Path,
    ) -> Self {
        Self {
            args,
            decls,
            seed: None,
            work,
            out_dir,
            inputs: &NO_PATHS,
            outputs: &NO_PATHS,
            python: None,
            extra: &NO_PATHS,
        }
    }

    /// Set the seed.
    pub fn with_seed(mut self, seed: Option<u64>) -> Self {
        self.seed = seed;
        self
    }

    /// Set where the inputs are.
    pub fn with_inputs(mut self, inputs: &'a BTreeMap<String, PathBuf>) -> Self {
        self.inputs = inputs;
        self
    }

    /// Set where the outputs go.
    pub fn with_outputs(mut self, outputs: &'a BTreeMap<String, PathBuf>) -> Self {
        self.outputs = outputs;
        self
    }

    /// Set the interpreter.
    pub fn with_python(mut self, python: Option<&'a Path>) -> Self {
        self.python = python;
        self
    }

    /// Set the paths only the engine binds.
    pub fn with_extra(mut self, extra: &'a BTreeMap<String, PathBuf>) -> Self {
        self.extra = extra;
        self
    }
}

/// The command line of a node declared with `run` or with `call`.
pub fn render(
    _decl_run: &[String],
    _call: Option<&str>,
    _b: &Bindings<'_>,
) -> anyhow::Result<Vec<String>> {
    anyhow::bail!("not implemented (CF-manifest)")
}

/// `argv` as a line a person can paste into a POSIX shell. For display only.
pub fn shell_line(_argv: &[String]) -> String {
    "# not implemented (CF-manifest)".to_string()
}
