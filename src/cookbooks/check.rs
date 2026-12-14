// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `blut cookbook check`: whether a cookbook works without BLUT. Written by
//! package CF-catalog.
//!
//! Without `--run` the check reads files and starts nothing from the folder:
//!
//! - the manifest ([`crate::cookbooks::manifest`]);
//! - the snapshot rules: the folder is copied into the store as `blut cookbook
//!   add` would copy it (git lists the files, with hooks and fsmonitor off);
//! - rule 1 of the standalone rule: `pyproject.toml`, `requirements*.txt` and
//!   `Cargo.toml` do not name `blut`, `blut-types` or `blut-sdk` as a
//!   dependency of the library;
//! - every `run` program exists, and every `call` names a module file with a
//!   top-level function of that name. The module is parsed with `ast` by
//!   `python3` from PATH (`snapshot::script`), never imported.
//!
//! `--run` checks rule 2: each node whose inputs all have a `sample` runs, in a
//! fresh copy, as the plain shell line `blut cookbook show --shell` prints,
//! with its `smoke` arguments, a new HOME, a PATH without `blut` and no other
//! variable (so no `BLUT_` one), contained and stopped after 60 s. Every
//! declared output must then exist. A node without samples is reported as
//! "standalone not proven". The node is not run again inside BLUT to compare:
//! a program with randomness gives two different outputs, so that would prove
//! little. Rule 3 holds by construction: the stage starts the same line.

#[cfg(unix)]
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, bail};
use blut_types::cookbook::{COOKBOOK_FILE, CookbookManifest, NodeDecl};
use serde::Serialize;
#[cfg(unix)]
use serde_json::{Map, Value};

#[cfg(unix)]
use crate::cookbooks::argv::Bindings;
use crate::cookbooks::argv::PYTHON;

/// The packages a cookbook's library must not depend on.
pub const FORBIDDEN_DEPENDENCIES: &[&str] = &["blut", "blut-types", "blut-sdk"];

/// How long one node may run under `--run`.
pub const RUN_LIMIT: Duration = Duration::from_secs(60);

/// One line of the report.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Finding {
    /// `ok`, `error` or `note`. Only `error` fails the check.
    pub level: &'static str,
    /// What it is about: `manifest`, `snapshot`, `dependencies` or a node.
    pub subject: String,
    /// What was found.
    pub message: String,
}

/// What `blut cookbook check` found.
#[non_exhaustive]
#[derive(Debug, Clone, Default, Serialize)]
pub struct Report {
    /// The folder.
    pub dir: String,
    /// The cookbook's name, when its manifest could be read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Every line, in order.
    pub findings: Vec<Finding>,
}

impl Report {
    fn push(&mut self, level: &'static str, subject: &str, message: impl Into<String>) {
        self.findings.push(Finding {
            level,
            subject: subject.to_string(),
            message: message.into(),
        });
    }

    /// Whether any line is an error.
    pub fn failed(&self) -> bool {
        self.findings.iter().any(|f| f.level == "error")
    }
}

/// Check the cookbook in `dir`; with `run`, also run each node that has
/// samples (see the module docs).
pub async fn check(dir: &Path, run: bool) -> Report {
    let mut report = Report {
        dir: dir.display().to_string(),
        ..Report::default()
    };
    let loaded = match crate::cookbooks::manifest::load_checked(dir) {
        Ok(loaded) => loaded,
        Err(errors) => {
            for error in &errors.errors {
                report.push("error", "manifest", format!("{COOKBOOK_FILE}: {error}"));
            }
            return report;
        }
    };
    let manifest = loaded.manifest;
    report.name = Some(manifest.name.clone());
    for warning in &loaded.warnings {
        report.push("note", "manifest", format!("{COOKBOOK_FILE}: {warning}"));
    }
    report.push(
        "ok",
        "manifest",
        format!("{} node(s)", manifest.nodes.len()),
    );

    let rules = crate::cookbooks::install::code_rules(&manifest, dir);
    let code = match crate::snapshot::code::take(dir, &rules) {
        Ok(snapshot) => {
            report.push(
                "ok",
                "snapshot",
                format!("{} file(s) copied", snapshot.files.len()),
            );
            Some(snapshot.id)
        }
        Err(error) => {
            report.push("error", "snapshot", format!("{error:#}"));
            None
        }
    };

    let before = report.findings.len();
    for problem in dependency_problems(dir) {
        report.push("error", "dependencies", problem);
    }
    if report.findings.len() == before {
        report.push("ok", "dependencies", "the library does not depend on blut");
    }

    for node in &manifest.nodes {
        for problem in program_problems(dir, node) {
            report.push("error", &node.id, problem);
        }
    }

    if run {
        let Some(code) = code else {
            report.push(
                "error",
                "run",
                "nothing ran: the folder could not be copied",
            );
            return report;
        };
        for node in &manifest.nodes {
            if report
                .findings
                .iter()
                .any(|f| f.level == "error" && f.subject == node.id)
            {
                report.push("note", &node.id, "not run: fix the errors above first");
                continue;
            }
            if node.inputs.values().any(|input| input.sample.is_none()) {
                report.push(
                    "note",
                    &node.id,
                    "standalone not proven: give each input a `sample` so the check can run it",
                );
                continue;
            }
            match run_standalone(dir, &manifest, node, &code).await {
                Ok(()) => {
                    let outputs: Vec<&str> = node.outputs.keys().map(String::as_str).collect();
                    report.push(
                        "ok",
                        &node.id,
                        format!("runs without BLUT and writes {}", outputs.join(", ")),
                    );
                }
                Err(error) => report.push("error", &node.id, format!("{error:#}")),
            }
        }
    }
    report
}

// ── rule 1: dependencies ────────────────────────────────────────────

/// A Python requirement's name, normalized (PEP 503): `Blut_SDK>=1` is
/// `blut-sdk`.
fn requirement_name(line: &str) -> Option<String> {
    let name: String = line
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        .collect();
    (!name.is_empty()).then(|| normalize(&name))
}

fn normalize(name: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in name.chars() {
        if matches!(c, '-' | '_' | '.') {
            if !dash {
                out.push('-');
            }
            dash = true;
        } else {
            out.push(c.to_ascii_lowercase());
            dash = false;
        }
    }
    out
}

fn forbidden(name: &str) -> bool {
    FORBIDDEN_DEPENDENCIES.contains(&normalize(name).as_str())
}

/// Every place the folder's package files make the library depend on BLUT.
fn dependency_problems(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let fix = "a cookbook must work without BLUT (the standalone rule); remove it";
    let pyproject = dir.join("pyproject.toml");
    if let Ok(text) = std::fs::read_to_string(&pyproject) {
        match text.parse::<toml::Table>() {
            Ok(table) => {
                let project_deps = table
                    .get("project")
                    .and_then(|p| p.get("dependencies"))
                    .and_then(|d| d.as_array())
                    .into_iter()
                    .flatten()
                    .filter_map(|d| d.as_str())
                    .filter_map(requirement_name);
                let poetry_deps = table
                    .get("tool")
                    .and_then(|t| t.get("poetry"))
                    .and_then(|p| p.get("dependencies"))
                    .and_then(|d| d.as_table())
                    .into_iter()
                    .flat_map(|t| t.keys().cloned());
                for name in project_deps.chain(poetry_deps) {
                    if forbidden(&name) {
                        out.push(format!(
                            "pyproject.toml: the library depends on {}; {fix}",
                            normalize(&name)
                        ));
                    }
                }
            }
            Err(error) => out.push(format!("pyproject.toml does not parse: {error}")),
        }
    }
    let mut requirements: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("requirements") && n.ends_with(".txt"))
        })
        .collect();
    requirements.sort();
    for file in requirements {
        let Ok(text) = std::fs::read_to_string(&file) else {
            continue;
        };
        let shown = file.file_name().unwrap_or_default().to_string_lossy();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with('-') {
                continue;
            }
            if let Some(name) = requirement_name(line)
                && forbidden(&name)
            {
                out.push(format!(
                    "{shown}:{}: the library depends on {name}; {fix}",
                    n + 1
                ));
            }
        }
    }
    let cargo = dir.join("Cargo.toml");
    if let Ok(text) = std::fs::read_to_string(&cargo) {
        match text.parse::<toml::Table>() {
            Ok(table) => {
                let mut tables: Vec<&toml::Table> = Vec::new();
                tables.extend(table.get("dependencies").and_then(|d| d.as_table()));
                if let Some(targets) = table.get("target").and_then(|t| t.as_table()) {
                    for target in targets.values() {
                        tables.extend(target.get("dependencies").and_then(|d| d.as_table()));
                    }
                }
                for deps in tables {
                    for (key, value) in deps {
                        let name = value.get("package").and_then(|p| p.as_str()).unwrap_or(key);
                        if forbidden(name) {
                            out.push(format!("Cargo.toml: the library depends on {name}; {fix}"));
                        }
                    }
                }
            }
            Err(error) => out.push(format!("Cargo.toml does not parse: {error}")),
        }
    }
    out
}

// ── programs ────────────────────────────────────────────────────────

/// Whether node `node`'s program exists, read without running anything.
fn program_problems(dir: &Path, node: &NodeDecl) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(program) = node.run.first() {
        if program == PYTHON || program.contains('{') {
            // The interpreter, or a placeholder the engine fills.
        } else if program.contains('/') || program.contains('\\') {
            if !dir.join(program).is_file() {
                out.push(format!(
                    "its program {program} is not in the folder; build it, and list it in \
                     `include` if git ignores it"
                ));
            }
        } else if which::which(program).is_err() {
            out.push(format!("its program {program} is not on PATH"));
        }
    }
    if let Some(call) = &node.call
        && let Err(error) = call_problem(dir, call)
    {
        out.push(format!("call = \"{call}\": {error:#}"));
    }
    out
}

/// Whether `call` (`module:function`) names a module file of the folder with
/// a top-level function of that name.
fn call_problem(dir: &Path, call: &str) -> anyhow::Result<()> {
    let Some((module, function)) = call.split_once(':') else {
        bail!("write it as module:function");
    };
    let rel: PathBuf = module.split('.').collect();
    let file = [".", "src"]
        .iter()
        .flat_map(|root| {
            let base = dir.join(root).join(&rel);
            [base.with_extension("py"), base.join("__init__.py")]
        })
        .find(|candidate| candidate.is_file());
    let Some(file) = file else {
        bail!(
            "no file of module {module} in the folder ({0}.py or {0}/__init__.py, at the top or \
             under src/)",
            rel.display()
        );
    };
    let python = which::which("python3").context(
        "python3 is not on PATH; the check reads the module with Python's parser (nothing is \
         imported)",
    )?;
    let facts = crate::snapshot::script::read(&python, &file)?;
    if !facts.functions.iter().any(|f| f == function) {
        bail!(
            "{} has no top-level function {function}",
            file.strip_prefix(dir).unwrap_or(&file).display()
        );
    }
    Ok(())
}

// ── rule 2: runs without BLUT ───────────────────────────────────────

#[cfg(unix)]
/// Folders of PATH that hold no `blut` program.
fn path_without_blut() -> String {
    let dirs: Vec<PathBuf> = std::env::var_os("PATH")
        .map(|p| std::env::split_paths(&p).collect())
        .unwrap_or_default();
    let kept: Vec<PathBuf> = dirs
        .into_iter()
        .filter(|d| !d.join("blut").exists() && !d.join("blut.exe").exists())
        .collect();
    std::env::join_paths(kept)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[cfg(unix)]
/// The values `--run` gives: the node's `smoke` arguments.
fn smoke_args(node: &NodeDecl) -> Map<String, Value> {
    node.smoke
        .iter()
        .filter(|(name, _)| node.args.contains_key(*name))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

#[cfg(unix)]
async fn run_standalone(
    dir: &Path,
    manifest: &CookbookManifest,
    node: &NodeDecl,
    code: &str,
) -> anyhow::Result<()> {
    let scratch = tempfile::tempdir().context("make a folder for the run")?;
    let base = scratch.path();
    let work = base.join("work");
    let out = base.join("out");
    let home = base.join("home");
    let tmp = base.join("tmp");
    for d in [&out, &home, &tmp] {
        std::fs::create_dir_all(d).with_context(|| format!("create {}", d.display()))?;
    }
    crate::snapshot::code::materialize(code, &work)?;
    for data in &node.data {
        if Path::new(data).is_absolute() || data.starts_with("~/") {
            continue;
        }
        let at = work.join(data);
        if let Some(parent) = at.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::os::unix::fs::symlink(dir.join(data), &at)
            .with_context(|| format!("link data {data}"))?;
    }
    let inputs: BTreeMap<String, PathBuf> = node
        .inputs
        .iter()
        .filter_map(|(name, input)| {
            input
                .sample
                .as_ref()
                .map(|sample| (name.clone(), work.join(sample)))
        })
        .collect();
    let outputs: BTreeMap<String, PathBuf> = node
        .outputs
        .iter()
        .map(|(name, decl)| (name.clone(), out.join(decl.path.as_deref().unwrap_or(name))))
        .collect();
    let python = python_path(dir, manifest, node)?;
    let args = smoke_args(node);
    let bindings = Bindings::new(&args, &node.args, &work, &out)
        .with_inputs(&inputs)
        .with_outputs(&outputs)
        .with_python(python.as_deref());
    let argv = crate::cookbooks::argv::render(&node.run, node.call.as_deref(), &bindings)?;

    let mut env: Vec<String> = vec![
        format!("HOME={}", home.display()),
        format!("PATH={}", path_without_blut()),
        "LANG=C.UTF-8".to_string(),
        format!("TMPDIR={}", tmp.display()),
    ];
    if python.is_some() {
        let mut roots = vec![work.clone()];
        if work.join("src").is_dir() {
            roots.push(work.join("src"));
        }
        env.push(format!(
            "PYTHONPATH={}",
            std::env::join_paths(roots)?.to_string_lossy()
        ));
        env.push("PYTHONDONTWRITEBYTECODE=1".to_string());
    }
    let clean = which::which("env").unwrap_or_else(|_| PathBuf::from("/usr/bin/env"));
    let mut words = vec!["-i".to_string()];
    words.extend(env);
    words.extend(argv);

    let backend = crate::containment::containment_for();
    let unit: String = format!("blut-cookbook-check-{}-{}", node.id, std::process::id())
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let caps = crate::containment::CapSpec::new();
    let mut wrapped = backend.wrap_command(&clean, &words, &work, &[], &unit, &caps)?;
    let log = base.join("output.log");
    let file = std::fs::File::create(&log)?;
    wrapped
        .command
        .stdin(std::process::Stdio::null())
        .stdout(file.try_clone()?)
        .stderr(file)
        .kill_on_drop(true);
    let mut child = crate::containment::spawn_attached(
        backend.as_ref(),
        &mut wrapped.command,
        &wrapped.teardown,
    )
    .await?;
    let status = match tokio::time::timeout(RUN_LIMIT, child.wait()).await {
        Ok(status) => Some(status?),
        Err(_) => {
            if let Some(mut stop) = backend.cancel(&unit, &wrapped.teardown) {
                let _ = stop.status().await;
            }
            let _ = child.start_kill();
            let _ = child.wait().await;
            None
        }
    };
    backend.cleanup(&wrapped.teardown);
    let tail = || {
        let text = std::fs::read_to_string(&log).unwrap_or_default();
        let lines: Vec<&str> = text.lines().collect();
        let start = lines.len().saturating_sub(10);
        lines[start..].join("\n")
    };
    match status {
        None => bail!(
            "did not finish within {} s; make its `smoke` arguments finish in seconds",
            RUN_LIMIT.as_secs()
        ),
        Some(status) if !status.success() => bail!(
            "failed without BLUT ({status}); its last lines:\n{}",
            tail()
        ),
        Some(_) => {}
    }
    let missing: Vec<&String> = outputs
        .iter()
        .filter(|(_, path)| !path.exists())
        .map(|(name, _)| name)
        .collect();
    if !missing.is_empty() {
        let names: Vec<&str> = missing.iter().map(|s| s.as_str()).collect();
        bail!(
            "ran without BLUT but did not write {}; its last lines:\n{}",
            names.join(", "),
            tail()
        );
    }
    Ok(())
}

#[cfg(not(unix))]
async fn run_standalone(
    _dir: &Path,
    _manifest: &CookbookManifest,
    _node: &NodeDecl,
    _code: &str,
) -> anyhow::Result<()> {
    bail!("`blut cookbook check --run` needs a Unix host in 0.4")
}

#[cfg(unix)]
/// The interpreter a node of the folder `dir` runs with, when it needs one.
fn python_path(
    dir: &Path,
    manifest: &CookbookManifest,
    node: &NodeDecl,
) -> anyhow::Result<Option<PathBuf>> {
    let declared = manifest
        .env
        .python
        .clone()
        .or_else(|| node.call.as_ref().map(|_| "python3".to_string()));
    declared
        .map(|python| crate::cookbooks::lower::interpreter(dir, &python))
        .transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requirement_names_are_normalized() {
        for (line, name) in [
            ("blut-sdk>=0.1", "blut-sdk"),
            ("Blut_SDK", "blut-sdk"),
            ("blut.types ; python_version>'3'", "blut-types"),
            ("numpy==2", "numpy"),
        ] {
            assert_eq!(requirement_name(line).as_deref(), Some(name), "{line}");
        }
        assert!(forbidden("blut_sdk") && forbidden("BLUT") && !forbidden("blutx"));
    }

    #[test]
    fn package_files_that_depend_on_blut_are_named() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        assert!(dependency_problems(root).is_empty());
        std::fs::write(
            root.join("pyproject.toml"),
            "[project]\nname = \"x\"\ndependencies = [\"numpy\", \"blut-sdk>=0.1\"]\n",
        )
        .unwrap();
        std::fs::write(root.join("requirements-dev.txt"), "# tools\n-e .\nblut\n").unwrap();
        std::fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"x\"\n[dependencies]\nengine = { package = \"blut-types\", \
             version = \"0.4\" }\n[dev-dependencies]\nblut = \"0.4\"\n",
        )
        .unwrap();
        let found = dependency_problems(root);
        assert_eq!(found.len(), 3, "{found:#?}");
        assert!(found[0].starts_with("pyproject.toml: the library depends on blut-sdk"));
        assert!(found[1].starts_with("requirements-dev.txt:3: the library depends on blut"));
        assert!(found[2].starts_with("Cargo.toml: the library depends on blut-types"));
    }
}
