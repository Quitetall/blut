// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Reads a Python script's text without running it. Written by package
//! SA-snapshot.
//!
//! `read_script.py` runs as `python -I -c`, from an empty folder, with a clean
//! environment. It parses the script with `ast` and never imports or runs it.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, bail};
use blut_types::cookbook::{ArgDecl, ArgType};
use serde::Deserialize;
use serde_json::Value;

use super::code::{CALL_TIMEOUT, run_bounded};

/// The reader, run in the project's interpreter.
const READER: &str = include_str!("read_script.py");

/// Arguments that name where the program writes. BLUT sets them, so they are
/// in `flags` but not in `args`.
const OUTPUT_ARGS: [&str; 6] = [
    "out",
    "output",
    "out_dir",
    "output_dir",
    "outdir",
    "save_dir",
];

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
    /// The output argument's flag and its literal default, such as `--out`
    /// and `out`.
    pub(crate) out_default: Option<(String, Option<String>)>,
    /// Literal paths given to calls that save a model, such as
    /// `torch.save(..., "runs/last.pt")`.
    pub(crate) saves: Vec<String>,
}

/// Read `file` with the parser of the interpreter `python`.
///
/// `args` holds every argument it could read except `--seed`, the output
/// folder (`--out` and its usual spellings, in `out_default`) and those whose
/// default names an existing path, which are in `path_args`. Relative paths
/// are taken from the script's folder. `flags` lists every option as written.
#[allow(dead_code)] // read by SA-script, SA-preflight
pub(crate) fn read(python: &Path, file: &Path) -> anyhow::Result<ScriptFacts> {
    let file = file
        .canonicalize()
        .with_context(|| format!("open {}", file.display()))?;
    let out = run_reader(python, &["read".as_ref(), file.as_os_str()], &file)?;
    let raw: RawFacts = serde_json::from_slice(&out)
        .with_context(|| format!("read what the reader said about {}", file.display()))?;
    let mut facts = ScriptFacts {
        flags: raw.flags,
        unreadable: raw.unreadable,
        functions: raw.functions,
        main_guard: raw.main_guard,
        mentions_seed: raw.mentions_seed,
        path_literals: raw.path_literals,
        fetches: raw.fetches,
        saves: raw.saves,
        ..ScriptFacts::default()
    };
    for arg in raw.args {
        if OUTPUT_ARGS.contains(&arg.name.as_str()) {
            if facts.out_default.is_none() {
                let default = arg.default.as_ref().and_then(Value::as_str);
                facts.out_default = Some((arg.flag, default.map(str::to_string)));
            }
            continue;
        }
        if let Some(path) = arg.path {
            facts.path_args.insert(arg.name, path);
            continue;
        }
        if arg.name == "seed" {
            continue;
        }
        let ty = match arg.ty.as_str() {
            "int" => ArgType::Int,
            "float" => ArgType::Float,
            "bool" => ArgType::Bool,
            "list" => ArgType::List,
            "str" => ArgType::Str,
            other => {
                facts
                    .unreadable
                    .push(format!("line {}: {}: type {other}", arg.line, arg.flag));
                continue;
            }
        };
        let mut decl = ArgDecl::new(ty);
        decl.default = arg.default;
        decl.off = arg.off;
        decl.choices = arg.choices;
        decl.about = arg.about;
        facts.args.insert(arg.name, decl);
    }
    Ok(facts)
}

/// `file` and every file of the project `root` it imports, through the import
/// folders `roots`.
///
/// Absolute and relative imports are followed at any depth of a file, with
/// the `__init__.py` of their parent packages and compiled modules. Imports
/// under the `__main__` guard are not, and neither is `importlib`.
#[allow(dead_code)] // read by SA-score
pub(crate) fn import_closure(
    python: &Path,
    root: &Path,
    file: &str,
    roots: &[String],
) -> anyhow::Result<Vec<String>> {
    let root = root
        .canonicalize()
        .with_context(|| format!("open the project folder {}", root.display()))?;
    let target = root.join(file);
    if !target.is_file() {
        bail!("{file} is not a file in {}", root.display());
    }
    let mut args: Vec<&std::ffi::OsStr> = vec!["closure".as_ref(), root.as_os_str(), file.as_ref()];
    args.extend(roots.iter().map(|r| std::ffi::OsStr::new(r.as_str())));
    let out = run_reader(python, &args, &target)?;
    serde_json::from_slice(&out).with_context(|| format!("read the import closure of {file}"))
}

#[derive(Debug, Deserialize)]
struct RawFacts {
    #[serde(default)]
    args: Vec<RawArg>,
    #[serde(default)]
    unreadable: Vec<String>,
    #[serde(default)]
    flags: Vec<String>,
    #[serde(default)]
    functions: Vec<String>,
    #[serde(default)]
    main_guard: bool,
    #[serde(default)]
    mentions_seed: bool,
    #[serde(default)]
    path_literals: Vec<String>,
    #[serde(default)]
    fetches: Vec<String>,
    #[serde(default)]
    saves: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RawArg {
    name: String,
    flag: String,
    line: u64,
    #[serde(rename = "type")]
    ty: String,
    /// Present, possibly `null`, when the argument is not required.
    #[serde(default, deserialize_with = "present")]
    default: Option<Value>,
    #[serde(default)]
    off: Option<String>,
    #[serde(default)]
    choices: Vec<Value>,
    #[serde(default)]
    about: Option<String>,
    #[serde(default)]
    path: Option<String>,
}

/// A key that is present maps to `Some`, even when its value is `null`.
fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Value>, D::Error> {
    Value::deserialize(d).map(Some)
}

fn run_reader(python: &Path, args: &[&std::ffi::OsStr], file: &Path) -> anyhow::Result<Vec<u8>> {
    let cwd = tempfile::tempdir().context("create an empty folder for the script reader")?;
    let mut cmd = std::process::Command::new(python);
    cmd.args(["-I".as_ref(), "-c".as_ref(), std::ffi::OsStr::new(READER)])
        .args(args)
        .env_clear()
        .current_dir(cwd.path());
    if let Some(path) = std::env::var_os("PATH") {
        cmd.env("PATH", path);
    }
    let what = format!("the script reader on {}", file.display());
    let out = run_bounded(&mut cmd, CALL_TIMEOUT, &what)?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        bail!(
            "{what} failed: {}. Check that {} parses with `{} -m py_compile {}`",
            err.lines().last().unwrap_or("").trim(),
            file.display(),
            python.display(),
            file.display()
        );
    }
    Ok(out.stdout)
}

#[cfg(all(test, unix))]
mod tests;
