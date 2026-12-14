// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A suite that is a scoring function in the project (`[suite] score =
//! "score.py:score"`). Written by package SA-score.
//!
//! The arm supplies the loader and the suite supplies the scoring, so one
//! suite compares a script arm with a recipe champion.
//!
//! - [`pins`] freezes the suite: `score.py`, the project files it imports (at
//!   any depth, not under the `__main__` guard), `[suite] files`, the file of
//!   `[suite] loader` with what it imports, the data of `[suite] data` and the
//!   digest of the scoring helper. Not the whole project: an edit of a train
//!   script must not change the suite hash.
//! - [`eval_args`] is the node that scores one checkpoint with those pins: the
//!   suite's snapshot is its code, the checkpoint an input pinned by digest,
//!   and the code that rebuilds the model the arm's own.
//! - [`helper_source`] is the scoring helper (`blut_score.py`, stdlib only,
//!   Apache-2.0) that runs in the model's interpreter.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, anyhow, bail};
use blut_types::admission::ResourceNeeds;
use blut_types::cookbook::{
    ITEMS_KIND, ModelCode, NodeArgs, NodeInput, OutputDecl, SmokeSpec, node_ref,
};
use blut_types::experiment::{EvalSubject, ExperimentSpec, SuitePins};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::framework::Registry;

/// The scoring helper, written into a scoring node's copy as
/// `.blut/blut_score.py`.
pub const HELPER: &str = include_str!("blut_score.py");

/// The output of a scoring node.
pub const ITEMS_OUTPUT: &str = "items";
/// Where it is, in the node's output directory.
pub const ITEMS_FILE: &str = "items.jsonl";
/// The input that is the checkpoint.
pub const MODEL_INPUT: &str = "model";
/// The kind of a checkpoint that no node described.
pub const CHECKPOINT_KIND: &str = "checkpoint";

/// The interpreter of a project's own environment, relative to it.
const VENV_PYTHON: &str = if cfg!(windows) {
    ".venv/Scripts/python.exe"
} else {
    ".venv/bin/python"
};

/// `sha256:<hex>` of [`HELPER`].
pub fn helper_sha256() -> &'static str {
    static SHA: OnceLock<String> = OnceLock::new();
    SHA.get_or_init(|| {
        format!(
            "sha256:{}",
            faster_hex::hex_string(&Sha256::digest(HELPER.as_bytes()))
        )
    })
}

/// The text of the scoring helper this binary holds, when `sha256` is its
/// digest. `None` means another build made the plan.
pub fn helper_source(sha256: &str) -> Option<&'static str> {
    (sha256 == helper_sha256()).then_some(HELPER)
}

// ── freezing the suite ──────────────────────────────────────────────

/// Freeze the suite of `spec`, whose spec file is in `dir`: what its suite
/// hash covers (the module docs). The script reader runs in the suite's
/// interpreter with `-I`; nothing of the project runs.
pub fn pins(reg: &Registry, spec: &ExperimentSpec, dir: &Path) -> anyhow::Result<SuitePins> {
    pins_with(reg, spec, dir, helper_sha256())
}

/// [`pins`], with `helper` as the digest of the scoring helper.
pub fn pins_with(
    _reg: &Registry,
    spec: &ExperimentSpec,
    dir: &Path,
    helper: &str,
) -> anyhow::Result<SuitePins> {
    let suite = &spec.suite;
    let entry = suite
        .score
        .as_deref()
        .ok_or_else(|| anyhow!("the suite of `{}` is not a scoring function", spec.name))?;
    let (score_file, _) = split_ref(entry, "[suite] score")?;
    let root = super::spec::project_root(spec, dir).map_err(|e| anyhow!(e))?;
    let root = root
        .canonicalize()
        .with_context(|| format!("open the project folder {}", root.display()))?;
    let python = reader_python(spec, &root)?;
    let roots = import_roots(&root);

    let mut files: BTreeSet<String> = BTreeSet::new();
    files.extend(crate::snapshot::script::import_closure(
        &python, &root, score_file, &roots,
    )?);
    if let Some(loader) = &suite.loader {
        let (loader_file, _) = split_ref(loader, "[suite] loader")?;
        files.extend(crate::snapshot::script::import_closure(
            &python,
            &root,
            loader_file,
            &roots,
        )?);
    }
    for file in &suite.files {
        let rel = clean_rel(file).ok_or_else(|| {
            anyhow!("[suite] files holds `{file}`, which is not a path inside the project")
        })?;
        if !root.join(&rel).is_file() {
            bail!(
                "[suite] files holds `{file}`, which is not a file in {}",
                root.display()
            );
        }
        files.insert(rel);
    }
    let snapshot = snapshot_exactly(&root, &files, &roots)?;
    let pythonpath = holding_roots(&roots, &files);
    let data = suite
        .data
        .iter()
        .map(|path| {
            crate::snapshot::data::pin(&root, path)
                .with_context(|| format!("[suite] data `{path}`"))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(SuitePins::new(entry)
        .with_code(Some(snapshot))
        .with_pythonpath(pythonpath)
        .with_data(data)
        .with_helper(Some(helper.to_string()))
        .with_args(suite.args.clone()))
}

/// The files of the code snapshot `id`, relative to its root: what the
/// preflight prints.
pub fn files_of(id: &str) -> anyhow::Result<Vec<String>> {
    let (snapshot, _) = crate::snapshot::code::open(id)?;
    Ok(snapshot.files.into_iter().map(|f| f.path).collect())
}

/// A code snapshot of exactly `files`. The snapshot's `only` patterns match a
/// one-part name in any folder, so a second snapshot leaves out the other
/// files of the same name.
fn snapshot_exactly(
    root: &Path,
    files: &BTreeSet<String>,
    roots: &[String],
) -> anyhow::Result<String> {
    let mut rules = crate::snapshot::code::CodeRules {
        only: files.iter().cloned().collect(),
        import_roots: roots.to_vec(),
        ..Default::default()
    };
    let mut snapshot = crate::snapshot::code::take(root, &rules)?;
    let extra: Vec<String> = snapshot
        .files
        .iter()
        .map(|f| f.path.clone())
        .filter(|path| !files.contains(path))
        .collect();
    if !extra.is_empty() {
        rules.exclude = extra;
        snapshot = crate::snapshot::code::take(root, &rules)?;
    }
    let held: BTreeSet<&str> = snapshot.files.iter().map(|f| f.path.as_str()).collect();
    if let Some(missing) = files.iter().find(|f| !held.contains(f.as_str())) {
        bail!(
            "the suite needs {missing}, which the snapshot of {} left out",
            root.display()
        );
    }
    if let Some(extra) = held.iter().find(|f| !files.contains(**f)) {
        bail!(
            "the snapshot of the suite took {extra}, which the suite does not import; rename \
             one of the files of that name"
        );
    }
    Ok(snapshot.id)
}

/// The folders Python imports the project from, relative to it.
fn import_roots(root: &Path) -> Vec<String> {
    let mut roots = vec![".".to_string()];
    if root.join("src").is_dir() {
        roots.push("src".to_string());
    }
    roots
}

/// The import roots that hold `files`: for each file, the deepest root it lies
/// under, in the order of `roots`.
fn holding_roots(roots: &[String], files: &BTreeSet<String>) -> Vec<String> {
    let under = |root: &str, file: &str| {
        root == "." || file.starts_with(&format!("{}/", root.trim_end_matches('/')))
    };
    let depth = |root: &str| if root == "." { 0 } else { root.len() };
    let used: BTreeSet<&str> = files
        .iter()
        .filter_map(|file| {
            roots
                .iter()
                .filter(|root| under(root, file))
                .max_by_key(|root| depth(root))
                .map(String::as_str)
        })
        .collect();
    roots
        .iter()
        .filter(|root| used.contains(root.as_str()))
        .cloned()
        .collect()
}

/// The interpreter that reads the suite's imports: `[suite] python`, else
/// `[target] python`, else the project's `.venv`, else `python3` on PATH.
fn reader_python(spec: &ExperimentSpec, root: &Path) -> anyhow::Result<PathBuf> {
    if let Some((declared, key)) = declared_python(spec) {
        return interpreter(Some(root), declared, key);
    }
    let venv = root.join(VENV_PYTHON);
    if venv.is_file() {
        return Ok(venv);
    }
    which::which("python3").context(
        "no Python found to read the suite: the project has no .venv and python3 is not on \
         PATH; set `[suite] python`",
    )
}

/// `[suite] python`, else `[target] python`, with the key that set it.
fn declared_python(spec: &ExperimentSpec) -> Option<(&str, &'static str)> {
    spec.suite
        .python
        .as_deref()
        .map(|p| (p, "[suite] python"))
        .or_else(|| {
            spec.target
                .as_ref()
                .and_then(|t| t.python.as_deref())
                .map(|p| (p, "[target] python"))
        })
}

/// The interpreter `declared` names: a path (relative to the project `root`,
/// absolute, or under `~/`), else a program on PATH.
fn interpreter(root: Option<&Path>, declared: &str, key: &str) -> anyhow::Result<PathBuf> {
    if !(declared.contains('/') || declared.contains('\\')) {
        return which::which(declared)
            .with_context(|| format!("the interpreter {declared} is not on PATH; fix `{key}`"));
    }
    let path = if let Some(rest) = declared.strip_prefix("~/") {
        dirs::home_dir()
            .context("expand ~/: no home folder")?
            .join(rest)
    } else if Path::new(declared).is_absolute() {
        PathBuf::from(declared)
    } else {
        root.ok_or_else(|| anyhow!("`{key} = \"{declared}\"` is relative to a project folder"))?
            .join(declared)
    };
    if !path.is_file() {
        bail!(
            "the interpreter {declared} is not there ({}); create the environment, or fix `{key}`",
            path.display()
        );
    }
    Ok(path)
}

// ── scoring one checkpoint ──────────────────────────────────────────

/// The arguments of the node that scores `subject` with the frozen suite
/// `pins` ([`NodeArgs`]), as JSON.
///
/// - The checkpoint is the input `model`, pinned by digest.
/// - Its loader is the one its `blut-node.json` names, else `[suite] loader`.
///   The loader's code is the snapshot that holds it: the arm's, or the
///   suite's for `[suite] loader`.
/// - Its environment is the one its `blut-node.json` records. A checkpoint
///   without one (a recipe's) is scored with `[suite] python`, else `[target]
///   python`, whose environment is recorded now.
/// - Its GPUs are those of `[suite] needs`, else of the target.
/// - With `smoke`, at most its `max_items` items are scored.
pub fn eval_args(
    spec: &ExperimentSpec,
    pins: &SuitePins,
    subject: &EvalSubject,
    smoke: Option<&SmokeSpec>,
) -> anyhow::Result<Value> {
    eval_args_with(spec, pins, subject, smoke, &mut || spec_root(spec))
}

/// [`eval_args`], with `root` giving the project folder when one is needed.
pub fn eval_args_with(
    spec: &ExperimentSpec,
    pins: &SuitePins,
    subject: &EvalSubject,
    smoke: Option<&SmokeSpec>,
    root: &mut dyn FnMut() -> anyhow::Result<PathBuf>,
) -> anyhow::Result<Value> {
    let suite_code = pins.code.clone().ok_or_else(|| {
        anyhow!(
            "the suite of `{}` was frozen without a code snapshot; declare the experiment again",
            spec.name
        )
    })?;
    let helper = pins.helper.clone().ok_or_else(|| {
        anyhow!(
            "the suite of `{}` was frozen without the scoring helper; declare the experiment \
             again",
            spec.name
        )
    })?;
    let location = Path::new(&subject.location);
    let described = crate::commands::node::output::read_output_file(location)
        .with_context(|| format!("the checkpoint {}", subject.label))?;
    let model = crate::commands::node::output::model_path(location)?;
    let model =
        std::path::absolute(&model).with_context(|| format!("resolve {}", model.display()))?;
    let model_text = model
        .to_str()
        .ok_or_else(|| anyhow!("{} is not valid UTF-8", model.display()))?;
    let pin = crate::snapshot::data::pin(Path::new("/"), model_text)
        .with_context(|| format!("the checkpoint {}", subject.label))?;

    // The loader and its code.
    let primary = described.as_ref().and_then(|file| {
        let entry = file.outputs.get(file.primary.as_deref()?)?;
        Some((file, entry))
    });
    let kind = primary.map_or_else(|| CHECKPOINT_KIND.to_string(), |(_, e)| e.kind.clone());
    let own_loader =
        primary.and_then(|(file, entry)| entry.loader.as_ref().map(|loader| (file, loader)));
    let model_code = match (own_loader, &spec.suite.loader) {
        (Some((file, loader)), _) => {
            ModelCode::new(&file.code, loader).with_pythonpath(file.pythonpath.clone())
        }
        (None, Some(loader)) => {
            ModelCode::new(&suite_code, loader).with_pythonpath(pins.pythonpath.clone())
        }
        (None, None) => bail!(
            "the checkpoint {} ({}) names no function that loads it. Give the script that \
             trains it a loader (`loader = \"train.py:load_model\"` in its [target] or \
             [script]), or set `[suite] loader = \"score.py:load_checkpoint\"`, a function in \
             your own file that loads this layout",
            subject.label,
            subject.location
        ),
    };
    split_ref(&model_code.loader, "the loader")?;

    // The environment.
    let env = match described.as_ref().and_then(|file| file.env.clone()) {
        Some(env) => {
            crate::snapshot::env::interpreter(&env)
                .with_context(|| format!("score the checkpoint {}", subject.label))?;
            env
        }
        None => {
            let Some((declared, key)) = declared_python(spec) else {
                bail!(
                    "the checkpoint {} records no Python environment, so scoring it needs one: \
                     set `[suite] python = \".venv/bin/python\"` (or `[target] python`)",
                    subject.label
                );
            };
            let root = root()?;
            let python = interpreter(Some(&root), declared, key)?;
            crate::snapshot::env::probe(&python, &root, &[])
                .with_context(|| format!("record the environment of `{key}`"))?
                .id
        }
    };

    let gpus = scoring_needs(spec)?.map_or(0, |needs| needs.gpu.count);
    let mut run: Vec<String> = vec![
        "python".into(),
        "{helper}".into(),
        "--score".into(),
        literal(&pins.entry),
        "--suite".into(),
        ".".into(),
        "--suite-path".into(),
    ];
    run.extend(paths_or_dot(&pins.pythonpath));
    run.extend([
        "--loader".into(),
        literal(&model_code.loader),
        "--code".into(),
        "{model_code}".into(),
        "--code-path".into(),
    ]);
    run.extend(paths_or_dot(&model_code.pythonpath));
    run.extend([
        "--model".into(),
        format!("{{in.{MODEL_INPUT}}}"),
        "--out".into(),
        format!("{{out.{ITEMS_OUTPUT}}}"),
    ]);
    if let Some(max) = smoke.and_then(|s| s.max_items) {
        run.extend(["--max-items".into(), max.to_string()]);
    }
    if !is_empty_args(&pins.args) {
        let json = serde_json::to_string(&pins.args).context("serialize the scorer's args")?;
        run.extend(["--args".into(), literal(&json)]);
    }

    let args = NodeArgs::new(node_ref(&format!("exp-{}", spec.name), "score"), suite_code)
        .with_env(Some(env))
        .with_run(run)
        .with_pythonpath(pins.pythonpath.clone())
        .with_inputs(BTreeMap::from([(
            MODEL_INPUT.to_string(),
            NodeInput::Path {
                path: pin.path,
                sha256: pin.sha256,
                kind,
            },
        )]))
        .with_outputs(BTreeMap::from([(
            ITEMS_OUTPUT.to_string(),
            OutputDecl::new(ITEMS_KIND).with_path(Some(ITEMS_FILE.to_string())),
        )]))
        .with_data(pins.data.clone())
        .with_gpus(gpus)
        .with_helper(Some(helper))
        .with_model(Some(model_code))
        .with_smoke(smoke.cloned());
    serde_json::to_value(&args).context("serialize the scoring node's args")
}

/// `[suite] needs`, else the experiment's, else the target's own.
fn scoring_needs(spec: &ExperimentSpec) -> anyhow::Result<Option<ResourceNeeds>> {
    if let Some(needs) = spec.suite.needs.clone().or_else(|| spec.needs.clone()) {
        return Ok(Some(needs));
    }
    match spec.target.as_ref().and_then(|t| t.decl.needs.as_deref()) {
        Some(text) => text
            .parse::<ResourceNeeds>()
            .map(Some)
            .map_err(|e| anyhow!("[target] needs `{text}`: {e}")),
        None => Ok(None),
    }
}

/// The project folder of `spec`, from where its spec directory is found.
fn spec_root(spec: &ExperimentSpec) -> anyhow::Result<PathBuf> {
    let search = super::spec::SpecSearch::from_env(None)?;
    let found = super::spec::find_spec_dir(&spec.name, &spec.tenant, &search)?;
    super::spec::project_root(spec, &found.dir).map_err(|e| anyhow!(e))
}

/// `paths`, or `.` when there are none.
fn paths_or_dot(paths: &[String]) -> Vec<String> {
    if paths.is_empty() {
        vec![".".to_string()]
    } else {
        paths.iter().map(|p| literal(p)).collect()
    }
}

/// `text` as one literal element of a command line: braces doubled.
fn literal(text: &str) -> String {
    text.replace('{', "{{").replace('}', "}}")
}

fn is_empty_args(args: &Value) -> bool {
    args.is_null() || args.as_object().is_some_and(serde_json::Map::is_empty)
}

/// `file.py` and `function` of `file.py:function`.
fn split_ref<'a>(text: &'a str, key: &str) -> anyhow::Result<(&'a str, &'a str)> {
    match text.rsplit_once(':') {
        Some((file, func))
            if file.ends_with(".py")
                && clean_rel(file).is_some()
                && !func.is_empty()
                && func.chars().all(|c| c.is_alphanumeric() || c == '_')
                && !func.starts_with(|c: char| c.is_ascii_digit()) =>
        {
            Ok((file, func))
        }
        _ => bail!("{key} = \"{text}\" is not `file.py:function`"),
    }
}

/// `path` as a relative path inside a project, with `/` separators.
fn clean_rel(path: &str) -> Option<String> {
    let mut parts = Vec::new();
    for part in Path::new(path).components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::Normal(p) => parts.push(p.to_str()?.to_string()),
            _ => return None,
        }
    }
    (!parts.is_empty()).then(|| parts.join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_literal_keeps_its_braces() {
        assert_eq!(literal(r#"{"k": 1}"#), r#"{{"k": 1}}"#);
    }

    #[test]
    fn the_roots_that_hold_the_files() {
        let roots = vec![".".to_string(), "src".to_string()];
        let files = |list: &[&str]| list.iter().map(|s| s.to_string()).collect();
        assert_eq!(holding_roots(&roots, &files(&["score.py"])), ["."]);
        assert_eq!(holding_roots(&roots, &files(&["src/m/a.py"])), ["src"]);
        assert_eq!(
            holding_roots(&roots, &files(&["score.py", "src/m/a.py"])),
            [".", "src"]
        );
    }

    #[test]
    fn a_reference_is_file_py_colon_function() {
        assert!(split_ref("score.py:score", "k").is_ok());
        assert!(split_ref("sub/score.py:score_2", "k").is_ok());
        for bad in [
            "score.py",
            "score:score",
            "../score.py:f",
            "/a.py:f",
            "a.py:",
            "a.py:1f",
        ] {
            assert!(split_ref(bad, "k").is_err(), "{bad}");
        }
    }
}
