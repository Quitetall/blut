// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Writes the first declaration of a script from its text, without running it.
//! Written by package SA-script.
//!
//! `exp init --script` and `exp arm new --script` write what [`from_script`]
//! finds for the person to check. The script is read by
//! [`snapshot::script::read`](crate::snapshot::script::read), which parses it
//! and never imports or runs it:
//!
//! - `--seed` and `--out` become `--seed {seed}` and `--out {out}` in `run`;
//! - an argument whose default names an existing path becomes a `data` entry;
//! - every other literal argument is declared, with its default;
//! - `steps`, `max_steps` or `epochs` gives the smoke run's length;
//! - `load_model` gives the loader;
//! - a relative default of `--out` is left out of the copy, so the folder a
//!   plain `python train.py` run wrote is never copied;
//! - without `--out`, a literal path in a save call is proposed as `saves`.
//!
//! What could not be read is listed, with its line.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail};
use blut_types::cookbook::{NodeDecl, OutputDecl};
use serde_json::{Value, json};

use crate::snapshot::script::{self, ScriptFacts};

/// The node id of a script.
const NODE_ID: &str = "train";
/// The output that holds the model.
const MODEL_OUTPUT: &str = "model";
/// The function that rebuilds a model, when a script has it.
const LOADER: &str = "load_model";
/// Where a project's own environment usually is.
const VENV_PYTHON: &str = ".venv/bin/python";
/// The lock file that is recorded when it is there.
const LOCK: &str = "uv.lock";
/// Arguments that set how long a run is, and the value of a smoke run.
const SMOKE_ARGS: [(&str, i64); 3] = [("steps", 50), ("max_steps", 50), ("epochs", 1)];

/// A declaration read from a program.
#[allow(dead_code)] // read by EX-spec, EX-arms
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Scaffold {
    /// How to run it.
    pub(crate) decl: NodeDecl,
    /// The interpreter that was found: the project's `.venv`, when the
    /// caller named none.
    pub(crate) python: Option<String>,
    /// The lock file that was found.
    pub(crate) lock: Option<String>,
    /// Files to leave out of the copy.
    pub(crate) exclude: Vec<String>,
    /// What to tell the person.
    pub(crate) notes: Vec<String>,
}

/// Read the script `script` of the project `root`.
///
/// `script` is relative to `root`. `python` is the interpreter as an
/// experiment declares it; without one, the project's `.venv` is used when it
/// has one, else `python3` on PATH.
#[allow(dead_code)] // read by EX-spec, EX-arms
pub(crate) fn from_script(
    root: &Path,
    python: Option<&str>,
    script: &str,
) -> anyhow::Result<Scaffold> {
    let file = root.join(script);
    if !file.is_file() {
        bail!("{script} is not a file in the project {}", root.display());
    }
    let interpreter = interpreter(root, python)?;
    let facts = script::read(&interpreter, &file)?;
    let mut notes = Vec::new();

    let mut run = vec!["python".to_string(), slashed(script), "{args}".to_string()];
    let seed = facts.flags.iter().any(|f| f == "--seed");
    if seed {
        run.extend(["--seed".to_string(), "{seed}".to_string()]);
    }
    let mut exclude = Vec::new();
    let mut model = OutputDecl::new(MODEL_OUTPUT);
    match &facts.out_default {
        Some((flag, default)) => {
            run.extend([flag.clone(), "{out}".to_string()]);
            model = model.with_path(Some(".".to_string()));
            if let Some(dir) = default.as_deref().and_then(relative_folder) {
                exclude.push(dir);
            }
        }
        None => match facts.saves.as_slice() {
            [one] => {
                model = model.with_from(Some(slashed(one)));
                notes.push(format!(
                    "no --out argument; it saves {one}, so that is `saves`: check it"
                ));
            }
            [] => notes.push(
                "no --out argument and no save call with a literal path: add saves = \
                 \"<the file or folder it writes>\" to [target]"
                    .to_string(),
            ),
            several => notes.push(format!(
                "no --out argument, and it saves to {}: add the one that is the model as \
                 saves = \"<path>\" to [target]",
                several.join(", ")
            )),
        },
    }
    let has_loader = facts.functions.iter().any(|f| f == LOADER);
    if has_loader {
        model = model.with_loader(Some(format!("{}:{LOADER}", slashed(script))));
    }

    let smoke = SMOKE_ARGS
        .iter()
        .find(|(name, _)| facts.args.contains_key(*name))
        .map(|(name, value)| BTreeMap::from([(name.to_string(), json!(value))]))
        .unwrap_or_default();
    let mut data: Vec<String> = Vec::new();
    for path in facts.path_args.values() {
        let path = slashed(path);
        if !data.contains(&path) {
            data.push(path);
        }
    }
    let decl = NodeDecl::running(NODE_ID, run)
        .with_args(facts.args.clone())
        .with_outputs(BTreeMap::from([(MODEL_OUTPUT.to_string(), model)]))
        .with_data(data.clone())
        .with_smoke(smoke);

    // What was found, in the order `exp init` prints it.
    if !facts.args.is_empty() {
        let shown: Vec<String> = facts
            .args
            .iter()
            .map(|(name, arg)| match &arg.default {
                Some(value) => format!("{name} = {}", shown_value(value)),
                None => format!("{name} (required)"),
            })
            .collect();
        notes.insert(0, shown.join(", "));
    }
    let mut flags = Vec::new();
    if seed {
        flags.push("--seed".to_string());
    }
    if let Some((flag, _)) = &facts.out_default {
        flags.push(flag.clone());
    }
    if !flags.is_empty() {
        notes.push(flags.join(" and "));
    }
    if !seed {
        notes.push(
            "no --seed argument: one seed only, so an answer is about one checkpoint".to_string(),
        );
    }
    if has_loader {
        notes.push(format!("{LOADER}(path)"));
    } else {
        notes.push(format!(
            "no {LOADER}(path): scoring needs it to rebuild the model; add it, or set loader = \
             \"file.py:function\""
        ));
    }
    if !data.is_empty() {
        notes.push(data.join(", "));
    }
    unreadable_notes(&facts, &mut notes);

    let (python, lock) = found_env(root, python);
    Ok(Scaffold {
        decl,
        python,
        lock,
        exclude,
        notes,
    })
}

/// Make a declaration of the command `argv`, taken as `run` unchanged.
#[allow(dead_code)] // read by EX-spec, EX-arms
pub(crate) fn from_command(root: &Path, argv: &[String]) -> anyhow::Result<Scaffold> {
    let Some(program) = argv.first() else {
        bail!("no command after `--`: write the program and its arguments, such as `-- ./train`");
    };
    let model = OutputDecl::new(MODEL_OUTPUT).with_path(Some(".".to_string()));
    let decl = NodeDecl::running(NODE_ID, argv.to_vec())
        .with_outputs(BTreeMap::from([(MODEL_OUTPUT.to_string(), model)]));
    let mut notes = vec!["the command is run as written; nothing in it was read".to_string()];
    if !argv.iter().any(|a| a.contains("{out}")) {
        notes.push(
            "no {out} in the command: the program must write its model to $BLUT_OUT_DIR, or add \
             saves = \"<the file or folder it writes>\" to [target]"
                .to_string(),
        );
    }
    if !argv.iter().any(|a| a.contains("{seed}")) {
        notes.push(
            "no {seed} in the command: one seed only, unless the program reads $BLUT_SEED"
                .to_string(),
        );
    }
    notes.push(
        "no loader: add loader = \"file.py:function\" so the model can be scored".to_string(),
    );
    let python_program = matches!(program.as_str(), "python" | "python3");
    let (python, lock) = found_env(root, None);
    Ok(Scaffold {
        decl,
        python: python.filter(|_| python_program),
        lock,
        exclude: Vec::new(),
        notes,
    })
}

/// The data files the scoring function `score` (`file.py:function`) names:
/// the path literals and path defaults in its file that exist in the project,
/// relative to the project.
#[allow(dead_code)] // read by EX-spec
pub(crate) fn suite_data(
    root: &Path,
    python: Option<&str>,
    score: &str,
) -> anyhow::Result<Vec<String>> {
    let file = score.rsplit_once(':').map_or(score, |(file, _)| file);
    let path = root.join(file);
    if !path.is_file() {
        bail!("{file} is not a file in the project {}", root.display());
    }
    let facts = script::read(&interpreter(root, python)?, &path)?;
    let root = root
        .canonicalize()
        .with_context(|| format!("open the project folder {}", root.display()))?;
    let base = path
        .canonicalize()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| root.clone());
    let mut out = Vec::new();
    for literal in facts.path_args.values().chain(&facts.path_literals) {
        let expanded = match literal.strip_prefix("~/") {
            Some(rest) => match dirs::home_dir() {
                Some(home) => home.join(rest),
                None => continue,
            },
            None => PathBuf::from(literal),
        };
        let full = if expanded.is_absolute() {
            expanded
        } else {
            base.join(expanded)
        };
        let Ok(full) = full.canonicalize() else {
            continue;
        };
        let Ok(rel) = full.strip_prefix(&root) else {
            continue;
        };
        let rel = slashed(&rel.to_string_lossy());
        if !rel.is_empty() && !out.contains(&rel) {
            out.push(rel);
        }
    }
    Ok(out)
}

/// The interpreter `declared` names, relative to the project `root` when it
/// is a path; without one, the project's `.venv`, else `python3` on PATH.
pub(crate) fn interpreter(root: &Path, declared: Option<&str>) -> anyhow::Result<PathBuf> {
    match declared {
        Some(name) if name.contains('/') || name.contains('\\') => {
            let path = match name.strip_prefix("~/") {
                Some(rest) => dirs::home_dir()
                    .context("expand ~/: no home folder")?
                    .join(rest),
                None => root.join(name),
            };
            if !path.is_file() {
                bail!(
                    "the interpreter {name} is not there ({}); create the environment, or fix \
                     `python` in [target]",
                    path.display()
                );
            }
            Ok(path)
        }
        Some(name) => which::which(name).with_context(|| {
            format!("the interpreter {name} is not on PATH; fix `python` in [target]")
        }),
        None => {
            let venv = root.join(VENV_PYTHON);
            if venv.is_file() {
                return Ok(venv);
            }
            which::which("python3").context(
                "no Python found: the project has no .venv and python3 is not on PATH; set \
                 `python` in [target]",
            )
        }
    }
}

/// The interpreter and lock file to write down. An interpreter the caller
/// named is the caller's already, so only one that was found is returned.
fn found_env(root: &Path, python: Option<&str>) -> (Option<String>, Option<String>) {
    let python = match python {
        Some(_) => None,
        None => root
            .join(VENV_PYTHON)
            .is_file()
            .then(|| VENV_PYTHON.to_string()),
    };
    let lock = root.join(LOCK).is_file().then(|| LOCK.to_string());
    (python, lock)
}

fn unreadable_notes(facts: &ScriptFacts, notes: &mut Vec<String>) {
    for line in &facts.unreadable {
        notes.push(format!(
            "could not read {line}; declare it in [target.args]"
        ));
    }
    for line in &facts.fetches {
        notes.push(format!(
            "downloads by name at {line}: a change upstream would not be noticed"
        ));
    }
}

/// `value` as a person reads it: numbers and flags bare, text quoted.
fn shown_value(value: &Value) -> String {
    match value {
        Value::String(text) => format!("{text:?}"),
        other => other.to_string(),
    }
}

/// `path` with `/` separators and without a leading `./` or a trailing `/`.
fn slashed(path: &str) -> String {
    let path = path.replace('\\', "/");
    let path = path.strip_prefix("./").unwrap_or(&path);
    path.trim_end_matches('/').to_string()
}

/// A relative folder inside the project, as `exclude` takes it.
fn relative_folder(path: &str) -> Option<String> {
    let path = slashed(path);
    let inside = !path.is_empty()
        && path != "."
        && !path.starts_with('/')
        && !path.starts_with('~')
        && !path.split('/').any(|part| part == "..");
    inside.then_some(path)
}

#[cfg(all(test, unix))]
mod tests {
    use blut_types::cookbook::ArgDecl;

    use super::*;

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/exp_target/digits")
    }

    /// DESIGN.md §1.1's project, without an environment.
    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for rel in [
            "train.py",
            "train_v2.py",
            "score.py",
            "pyproject.toml",
            "uv.lock",
            "data/train.npz",
            "data/test.npz",
        ] {
            let to = dir.path().join(rel);
            std::fs::create_dir_all(to.parent().unwrap()).unwrap();
            std::fs::copy(fixtures().join(rel), to).unwrap();
        }
        dir
    }

    /// The scaffold of DESIGN.md's train.py is §1.2's [target] table.
    #[test]
    fn the_design_train_script_gives_the_design_target() {
        let dir = project();
        let scaffold = from_script(dir.path(), None, "train.py").unwrap();
        let args = BTreeMap::from([
            ("lr".to_string(), ArgDecl::from_scalar(json!(0.001))),
            ("steps".to_string(), ArgDecl::from_scalar(json!(3000))),
            ("width".to_string(), ArgDecl::from_scalar(json!(128))),
        ]);
        let run = [
            "python", "train.py", "{args}", "--seed", "{seed}", "--out", "{out}",
        ];
        let model = OutputDecl::new(MODEL_OUTPUT)
            .with_path(Some(".".to_string()))
            .with_loader(Some("train.py:load_model".to_string()));
        let decl = NodeDecl::running("train", run.map(String::from).to_vec())
            .with_args(args)
            .with_outputs(BTreeMap::from([("model".to_string(), model)]))
            .with_data(vec!["data/train.npz".to_string()])
            .with_smoke(BTreeMap::from([("steps".to_string(), json!(50))]));
        assert_eq!(scaffold.decl, decl);
        // No .venv in this copy, so no interpreter is written down.
        assert_eq!(scaffold.python, None);
        assert_eq!(scaffold.lock.as_deref(), Some("uv.lock"));
        assert_eq!(scaffold.exclude, ["out"]);
        assert_eq!(
            scaffold.notes,
            [
                "lr = 0.001, steps = 3000, width = 128",
                "--seed and --out",
                "load_model(path)",
                "data/train.npz",
            ]
        );
    }

    #[test]
    fn a_project_venv_is_written_down() {
        let dir = project();
        let venv = dir.path().join(".venv/bin");
        std::fs::create_dir_all(&venv).unwrap();
        std::os::unix::fs::symlink(which::which("python3").unwrap(), venv.join("python")).unwrap();
        let scaffold = from_script(dir.path(), None, "train.py").unwrap();
        assert_eq!(scaffold.python.as_deref(), Some(".venv/bin/python"));
        let named = from_script(dir.path(), Some(".venv/bin/python"), "train.py").unwrap();
        assert_eq!(
            named.python, None,
            "the caller's own interpreter is not repeated"
        );
    }

    #[test]
    fn the_suite_data_is_what_score_py_names() {
        let dir = project();
        assert_eq!(
            suite_data(dir.path(), None, "score.py:score").unwrap(),
            ["data/test.npz"]
        );
    }

    /// Without --out, a save call's path is proposed; without --seed, the
    /// note says one seed. What cannot be read is listed with its line.
    #[test]
    fn saves_seed_and_unreadable_lines_are_reported() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("fit.py"),
            "import argparse, torch\n\
             p = argparse.ArgumentParser()\n\
             p.add_argument('--epochs', type=int, default=10)\n\
             p.add_argument('--tag', action='append')\n\
             a = p.parse_args()\n\
             torch.save(net, 'runs/last.pt')\n",
        )
        .unwrap();
        let scaffold = from_script(dir.path(), None, "fit.py").unwrap();
        assert_eq!(scaffold.decl.run, ["python", "fit.py", "{args}"]);
        let model = &scaffold.decl.outputs["model"];
        assert_eq!(model.from.as_deref(), Some("runs/last.pt"));
        assert_eq!(model.path, None);
        assert_eq!(model.loader, None);
        assert_eq!(scaffold.decl.smoke["epochs"], json!(1));
        assert!(scaffold.exclude.is_empty());
        let notes = scaffold.notes.join("\n");
        for want in [
            "epochs = 10",
            "no --out argument; it saves runs/last.pt",
            "no --seed argument",
            "no load_model(path)",
            "could not read line 4: --tag: action append",
        ] {
            assert!(notes.contains(want), "{want} in:\n{notes}");
        }
    }

    #[test]
    fn a_command_is_taken_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let argv: Vec<String> = ["./spikes", "--out", "{out}", "--seed", "{seed}"]
            .map(String::from)
            .to_vec();
        let scaffold = from_command(dir.path(), &argv).unwrap();
        assert_eq!(scaffold.decl.run, argv);
        assert_eq!(scaffold.python, None);
        assert!(scaffold.notes.iter().any(|n| n.contains("no loader")));
        assert!(from_command(dir.path(), &[]).is_err());
    }

    #[test]
    fn only_folders_inside_the_project_are_excluded() {
        assert_eq!(relative_folder("./out/").as_deref(), Some("out"));
        for outside in ["/tmp/out", "../out", "~/out", "."] {
            assert_eq!(relative_folder(outside), None, "{outside}");
        }
    }
}
