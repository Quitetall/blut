// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Environment snapshots: what a Python environment holds, as a list to compare
//! with later. Nothing is copied. Written by package SA-snapshot.
//!
//! The interpreter runs once, as `python -I -c <probe_env.py>`, with a clean
//! environment, from an empty folder, for at most 30 s. The probe imports none
//! of the packages and does not call pip. This records an environment and
//! checks it later; it does not freeze it.
//!
//! Never resolve the interpreter with `paths::resolve_python`: it falls back to
//! another project's environment.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use blut_types::cookbook::{EnvSnapshot, PackageRef};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::code::{CALL_TIMEOUT, hex_of, run_bounded, sha256_file, store_dir};

/// The probe, run in the project's interpreter.
const PROBE: &str = include_str!("probe_env.py");

/// Lock files whose digest is recorded, first found wins.
const LOCK_FILES: [&str; 5] = [
    "uv.lock",
    "pylock.toml",
    "poetry.lock",
    "pdm.lock",
    "Pipfile.lock",
];

/// List the packages the interpreter `python` sees. An editable package outside
/// `root` is an error unless `allow_editable` names it.
#[allow(dead_code)] // read by SA-script, SA-score
pub(crate) fn probe(
    python: &Path,
    root: &Path,
    allow_editable: &[String],
) -> anyhow::Result<EnvSnapshot> {
    let root = root
        .canonicalize()
        .with_context(|| format!("open the project folder {}", root.display()))?;
    let python = absolute(python)?;
    let raw = run_probe(&python)?;
    let allowed: Vec<String> = allow_editable.iter().map(|n| canonical(n)).collect();
    let mut packages = Vec::with_capacity(raw.packages.len());
    for p in &raw.packages {
        let mut source = None;
        if p.editable {
            let outside: Vec<&String> = p
                .roots
                .iter()
                .filter(|r| !inside(&root, Path::new(r)))
                .collect();
            if !outside.is_empty() {
                if !allowed.contains(&p.name) {
                    bail!(
                        "{} is installed editable from {}, outside the project {}. Its files \
                         would not be in the snapshot. Install it normally, or name it in \
                         `allow_editable` to have its files hashed into the environment id",
                        p.name,
                        outside[0],
                        root.display()
                    );
                }
                source = Some(tree_digest(&p.roots)?);
            }
        }
        if p.is_local_copy() {
            source = Some(record_digest(&p.files)?);
        }
        packages.push(
            PackageRef::new(&p.name, &p.version)
                .with_source(source)
                .with_roots(p.roots.clone()),
        );
    }
    let lock = LOCK_FILES
        .iter()
        .map(|name| root.join(name))
        .find(|path| path.is_file())
        .map(|path| sha256_file(&path).map(|(_, sha)| sha))
        .transpose()?;
    let snapshot =
        EnvSnapshot::new(&raw.python_version, &raw.platform, packages).with_lock_sha256(lock);
    save(snapshot, &python)
}

/// The folders of `root` that Python must import from, relative to it, so that
/// a copy wins over an editable install of the live project.
#[allow(dead_code)] // read by SA-script, SA-score
pub(crate) fn import_roots(env: &EnvSnapshot, root: &Path) -> Vec<String> {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut out = vec![".".to_string()];
    if root.join("src").is_dir() {
        out.push("src".to_string());
    }
    for package in &env.packages {
        for dir in &package.roots {
            let dir = Path::new(dir);
            let dir = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
            let Ok(rel) = dir.strip_prefix(&root) else {
                continue;
            };
            let rel = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            let rel = if rel.is_empty() { ".".to_string() } else { rel };
            if !out.contains(&rel) {
                out.push(rel);
            }
        }
    }
    out
}

/// An interpreter that had the environment `id` and still exists.
#[allow(dead_code)] // read by SA-node, EX-champion-ops
pub(crate) fn interpreter(id: &str) -> anyhow::Result<PathBuf> {
    let record = load(id)?;
    record
        .python_paths
        .iter()
        .map(PathBuf::from)
        .find(|p| p.is_file())
        .with_context(|| {
            format!(
                "no interpreter of environment {id} exists any more (had: {}). Recreate the \
                 environment, then make a new arm",
                record.python_paths.join(", ")
            )
        })
}

/// How an environment differs from its snapshot.
#[allow(dead_code)] // read by SA-node, SA-preflight
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct EnvCheck {
    /// Packages that changed or are gone, such as `torch 2.9.0 -> 2.10.0`. A
    /// trial must not start.
    pub(crate) changed: Vec<String>,
    /// Packages that are new. A warning.
    pub(crate) added: Vec<String>,
}

/// Compare the environment `id` with what is installed now.
#[allow(dead_code)] // read by SA-node, SA-preflight
pub(crate) fn verify(id: &str) -> anyhow::Result<EnvCheck> {
    let old = load(id)?;
    let python = interpreter(id)?;
    let raw = run_probe(&python)?;
    let mut check = EnvCheck::default();
    if raw.python_version != old.python_version {
        check.changed.push(format!(
            "python {} -> {}",
            old.python_version, raw.python_version
        ));
    }
    if raw.platform != old.platform {
        check
            .changed
            .push(format!("platform {} -> {}", old.platform, raw.platform));
    }
    let now: BTreeMap<&str, &RawPackage> =
        raw.packages.iter().map(|p| (p.name.as_str(), p)).collect();
    for before in &old.packages {
        let Some(after) = now.get(before.name.as_str()) else {
            check
                .changed
                .push(format!("{} {} -> (removed)", before.name, before.version));
            continue;
        };
        let source = if after.is_local_copy() {
            Some(record_digest(&after.files)?)
        } else if after.editable && before.source.is_some() {
            Some(tree_digest(&after.roots)?)
        } else {
            None
        };
        if after.version != before.version {
            check.changed.push(format!(
                "{} {} -> {}",
                before.name, before.version, after.version
            ));
        } else if source != before.source {
            check.changed.push(format!(
                "{} {} -> {} (its files changed)",
                before.name, before.version, after.version
            ));
        }
    }
    for p in &raw.packages {
        if !old.packages.iter().any(|o| o.name == p.name) {
            check.added.push(format!("{} {}", p.name, p.version));
        }
    }
    Ok(check)
}

/// Where `env` differs from the lock file `lock`. Information, never an error
/// of the environment. Only `uv.lock` is read; other lock files are only
/// hashed. A package missing from either side is not a difference.
#[allow(dead_code)] // read by SA-preflight
pub(crate) fn lock_differences(env: &EnvSnapshot, lock: &Path) -> anyhow::Result<Vec<String>> {
    if lock.file_name().and_then(|n| n.to_str()) != Some("uv.lock") {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(lock).with_context(|| format!("read {}", lock.display()))?;
    let doc: toml::Value =
        toml::from_str(&text).with_context(|| format!("parse {}", lock.display()))?;
    let mut locked: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if let Some(packages) = doc.get("package").and_then(toml::Value::as_array) {
        for p in packages {
            let (Some(name), Some(version)) = (
                p.get("name").and_then(toml::Value::as_str),
                p.get("version").and_then(toml::Value::as_str),
            ) else {
                continue;
            };
            locked
                .entry(canonical(name))
                .or_default()
                .push(version.to_string());
        }
    }
    let mut out = Vec::new();
    for package in &env.packages {
        let Some(versions) = locked.get(&package.name) else {
            continue;
        };
        if !versions.contains(&package.version) {
            out.push(format!(
                "{} {} is installed; uv.lock has {}",
                package.name,
                package.version,
                versions.join(" or ")
            ));
        }
    }
    Ok(out)
}

// ── the probe ──────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct RawEnv {
    python_version: String,
    platform: String,
    packages: Vec<RawPackage>,
}

#[derive(Debug, Deserialize)]
struct RawPackage {
    name: String,
    version: String,
    #[serde(default)]
    direct_url: Option<serde_json::Value>,
    #[serde(default)]
    editable: bool,
    #[serde(default)]
    roots: Vec<String>,
    /// `[path in RECORD, absolute path]`, for a package from a local path.
    #[serde(default)]
    files: Vec<(String, String)>,
}

impl RawPackage {
    /// Installed from a local path as a copy (not editable, or editable
    /// without a .pth or finder): a rebuild may keep the version.
    fn is_local_copy(&self) -> bool {
        self.roots.is_empty()
            && self
                .direct_url
                .as_ref()
                .and_then(|d| d.get("url"))
                .and_then(serde_json::Value::as_str)
                .is_some_and(|u| u.starts_with("file://"))
    }
}

fn run_probe(python: &Path) -> anyhow::Result<RawEnv> {
    let cwd = tempfile::tempdir().context("create an empty folder for the probe")?;
    let mut cmd = std::process::Command::new(python);
    cmd.args(["-I", "-c", PROBE])
        .env_clear()
        .current_dir(cwd.path());
    if let Some(path) = std::env::var_os("PATH") {
        cmd.env("PATH", path);
    }
    let what = format!("the environment probe ({})", python.display());
    let out = run_bounded(&mut cmd, CALL_TIMEOUT, &what)?;
    if !out.status.success() {
        bail!(
            "{what} failed: {}",
            String::from_utf8_lossy(&out.stderr)
                .lines()
                .last()
                .unwrap_or("")
        );
    }
    serde_json::from_slice(&out.stdout).with_context(|| format!("read the output of {what}"))
}

/// The PEP 503 form of a distribution name.
fn canonical(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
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

fn absolute(path: &Path) -> anyhow::Result<PathBuf> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    if path.components().count() == 1 {
        // A bare name such as `python3`: where PATH finds it.
        return which::which(path).with_context(|| format!("find {} on PATH", path.display()));
    }
    Ok(std::env::current_dir()?.join(path))
}

fn inside(root: &Path, dir: &Path) -> bool {
    dir.canonicalize()
        .unwrap_or_else(|_| dir.to_path_buf())
        .starts_with(root)
}

/// A digest of the sizes and SHA-256 values of a package's RECORD files,
/// recomputed from the files.
fn record_digest(files: &[(String, String)]) -> anyhow::Result<String> {
    let mut hasher = Sha256::new();
    for (listed, path) in files {
        if listed.ends_with(".pyc") || listed.contains("__pycache__/") {
            continue;
        }
        let line = match sha256_file(Path::new(path)) {
            Ok((size, sha)) => format!("{listed}\t{size}\t{sha}\n"),
            Err(_) => format!("{listed}\tmissing\n"),
        };
        hasher.update(line.as_bytes());
    }
    Ok(format!(
        "sha256:{}",
        faster_hex::hex_string(&hasher.finalize())
    ))
}

/// A digest of the files under the folders `roots`.
fn tree_digest(roots: &[String]) -> anyhow::Result<String> {
    let mut hasher = Sha256::new();
    for root in roots {
        let root = Path::new(root);
        let mut files = Vec::new();
        collect(root, root, &mut files)?;
        files.sort();
        hasher.update(format!("{}\n", root.display()).as_bytes());
        for rel in files {
            let (size, sha) = sha256_file(&root.join(&rel))?;
            hasher.update(format!("{rel}\t{size}\t{sha}\n").as_bytes());
        }
    }
    Ok(format!(
        "sha256:{}",
        faster_hex::hex_string(&hasher.finalize())
    ))
}

fn collect(base: &Path, dir: &Path, out: &mut Vec<String>) -> anyhow::Result<()> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            if !matches!(
                name.as_str(),
                "__pycache__" | ".git" | ".venv" | "node_modules"
            ) {
                collect(base, &path, out)?;
            }
        } else if kind.is_file() && !name.ends_with(".pyc") {
            let rel = path.strip_prefix(base).unwrap_or(&path);
            out.push(rel.to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}

// ── records ────────────────────────────────────────────────────────────────

fn record_path(id: &str) -> anyhow::Result<PathBuf> {
    Ok(store_dir()?
        .join("env")
        .join(format!("{}.json", hex_of(id)?)))
}

fn load(id: &str) -> anyhow::Result<EnvSnapshot> {
    let path = record_path(id)?;
    let text = std::fs::read_to_string(&path).with_context(|| {
        format!(
            "environment {id} is not recorded ({}); probe it again",
            path.display()
        )
    })?;
    let env: EnvSnapshot =
        serde_json::from_str(&text).with_context(|| format!("read {}", path.display()))?;
    if env.id != id {
        bail!("{} does not hold environment {id}", path.display());
    }
    Ok(env)
}

/// Write the record of `env`, adding `python` to the interpreters seen with
/// its id.
fn save(env: EnvSnapshot, python: &Path) -> anyhow::Result<EnvSnapshot> {
    let path = record_path(&env.id)?;
    let dir = path.parent().context("the env record has no folder")?;
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let mut paths = load(&env.id)
        .map(|old| old.python_paths)
        .unwrap_or_default();
    let python = python.to_string_lossy().into_owned();
    if !paths.contains(&python) {
        paths.insert(0, python);
    }
    let env = env.with_python_paths(paths);
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec_pretty(&env)?)
        .with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, &path).with_context(|| format!("write {}", path.display()))?;
    Ok(env)
}

#[cfg(all(test, unix))]
mod tests;
