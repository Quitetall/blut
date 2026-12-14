// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The installed cookbooks. Installing pins a copy of a folder; it runs
//! nothing. Written by package CF-catalog, except for [`read_installed`].
//!
//! `cookbooks.json` ([`crate::paths::cookbooks_file`]) lists them. It is
//! written whole, to a new file renamed over the old one, while
//! `cookbooks.json.lock` is held, so two `blut cookbook` commands never lose
//! each other's change.
//!
//! At startup every entry is read from its pinned copy in the snapshot store,
//! never from the folder it was added from ([`load_into`]). A broken entry is
//! named in a warning and skipped; it is an error only when a plan names it.
//! Nothing is added to the process's code identity: a node's own arguments
//! carry its code id, so installing a cookbook moves no other cache key.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use blut_types::cookbook::{
    COOKBOOK_FILE, CookbookManifest, INSTALLED_SCHEMA, InstalledCookbook, InstalledCookbooks,
    NodeDecl, node_ref,
};
use sha2::{Digest, Sha256};

use crate::error::{Result, TrainError};
use crate::framework::cookbook::Registry;
use crate::framework::plan_spec::PlanSpec;
use crate::snapshot::code::CodeRules;

/// The folder of a cookbook's recipes, in its copy.
pub const RECIPES_DIR: &str = "recipes";

/// The installed cookbooks, from [`crate::paths::cookbooks_file`].
///
/// Without the file there are none. A file that cannot be read is an error and
/// not an empty list: `blut cache prune` removes the code of every cookbook
/// that is not on it.
pub fn read_installed() -> anyhow::Result<InstalledCookbooks> {
    Ok(read(&crate::paths::cookbooks_file()?)?)
}

fn read(path: &std::path::Path) -> Result<InstalledCookbooks> {
    let body = match std::fs::read(path) {
        Ok(body) => body,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(InstalledCookbooks::new(Vec::new()));
        }
        Err(source) => {
            let path = path.to_path_buf();
            return Err(TrainError::Io { path, source });
        }
    };
    let installed: InstalledCookbooks = serde_json::from_slice(&body)
        .map_err(|e| TrainError::other(format!("parse {}: {e}", path.display())))?;
    if installed.schema != INSTALLED_SCHEMA {
        return Err(TrainError::other(format!(
            "{} has schema '{}', not {INSTALLED_SCHEMA}",
            path.display(),
            installed.schema
        )));
    }
    Ok(installed)
}

// ── a loaded cookbook ───────────────────────────────────────────────

/// An installed cookbook, read from its pinned copy.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ManifestCookbook {
    /// Its entry in `cookbooks.json`.
    pub entry: InstalledCookbook,
    /// Its manifest, from the copy.
    pub manifest: CookbookManifest,
    /// The files of the copy (read-only).
    pub tree: PathBuf,
    /// The stems of `recipes/*.json` in the copy, sorted.
    pub recipes: Vec<String>,
}

impl ManifestCookbook {
    /// Read the cookbook `entry` pins from the snapshot store.
    pub fn load(entry: &InstalledCookbook) -> anyhow::Result<Self> {
        let (_, tree) = crate::snapshot::code::open(&entry.code)?;
        let file = tree.join(COOKBOOK_FILE);
        let bytes = std::fs::read(&file).with_context(|| {
            format!(
                "the pinned copy {} has no {COOKBOOK_FILE}",
                short_id(&entry.code)
            )
        })?;
        if manifest_sha256(&bytes) != entry.manifest_sha256 {
            bail!(
                "the {COOKBOOK_FILE} of the pinned copy {} is not the one that was installed",
                short_id(&entry.code)
            );
        }
        let manifest = crate::cookbooks::manifest::load(&tree)?;
        if manifest.name != entry.name {
            bail!(
                "the pinned copy names cookbook '{}', but it is installed as '{}'",
                manifest.name,
                entry.name
            );
        }
        let recipes = recipe_stems(&tree)?;
        Ok(Self {
            entry: entry.clone(),
            manifest,
            tree,
            recipes,
        })
    }

    /// Its name.
    pub fn name(&self) -> &str {
        &self.entry.name
    }

    /// Its node `id`.
    pub fn node(&self, id: &str) -> Option<&NodeDecl> {
        self.manifest.nodes.iter().find(|node| node.id == id)
    }

    /// The recipe `stem` (`recipes/<stem>.json` in the copy), named
    /// `<cookbook>.<stem>`. Its relative paths are made absolute inside the
    /// copy, so it reads the files that were pinned.
    pub fn recipe(&self, stem: &str) -> anyhow::Result<PlanSpec> {
        if !self.recipes.iter().any(|r| r == stem) {
            bail!(
                "cookbook {} has no recipe '{stem}'; its recipes are: {}",
                self.name(),
                list_or_none(&self.recipes)
            );
        }
        let file = self.tree.join(RECIPES_DIR).join(format!("{stem}.json"));
        let text =
            std::fs::read_to_string(&file).with_context(|| format!("read {}", file.display()))?;
        let mut spec: PlanSpec = serde_json::from_str(&text).with_context(|| {
            format!(
                "recipe {} ({RECIPES_DIR}/{stem}.json) is not a PlanSpec",
                node_ref(self.name(), stem)
            )
        })?;
        spec.name = node_ref(self.name(), stem);
        for node in &mut spec.nodes {
            absolute_input_paths(&mut node.args, &self.tree);
        }
        Ok(spec)
    }

    /// The interpreter its Python nodes run with, as written: the one given
    /// at install, else `[env] python`, else `python3` for a node declared
    /// with `call`. `None` for a node that needs none.
    pub fn python_for(&self, node: &NodeDecl) -> Option<String> {
        self.entry
            .python
            .clone()
            .or_else(|| self.manifest.env.python.clone())
            .or_else(|| node.call.as_ref().map(|_| "python3".to_string()))
    }
}

/// Make every relative `{"path": P}` binding under `args.in` absolute
/// against `base`.
fn absolute_input_paths(args: &mut serde_json::Value, base: &Path) {
    let Some(bindings) = args.get_mut("in").and_then(|v| v.as_object_mut()) else {
        return;
    };
    for binding in bindings.values_mut() {
        if let Some(serde_json::Value::String(path)) = binding.get_mut("path")
            && !Path::new(path.as_str()).is_absolute()
        {
            *path = base.join(path.as_str()).to_string_lossy().into_owned();
        }
    }
}

/// The stems of `recipes/*.json` under `tree`, sorted.
fn recipe_stems(tree: &Path) -> anyhow::Result<Vec<String>> {
    let dir = tree.join(RECIPES_DIR);
    let mut out = Vec::new();
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(e).with_context(|| format!("read {}", dir.display())),
    };
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_some_and(|e| e == "json")
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
        {
            out.push(stem.to_string());
        }
    }
    out.sort();
    Ok(out)
}

/// `sha256:` and the hex digest of a manifest's bytes.
pub fn manifest_sha256(bytes: &[u8]) -> String {
    format!("sha256:{}", faster_hex::hex_string(&Sha256::digest(bytes)))
}

/// The first 12 hex digits of a snapshot id, for people.
pub fn short_id(id: &str) -> &str {
    let hex = id.strip_prefix("sha256:").unwrap_or(id);
    &hex[..hex.len().min(12)]
}

fn list_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "none".to_string()
    } else {
        items.join(", ")
    }
}

/// Load every installed cookbook into `reg`. A cookbook that cannot be read,
/// or whose name a compiled cookbook has, is named in a warning and recorded
/// as broken: a plan that names it then says why. Reads the store only.
pub fn load_into(reg: &mut Registry) {
    let installed = match read_installed() {
        Ok(installed) => installed,
        Err(error) => {
            tracing::warn!(
                "installed cookbooks are not loaded: {error:#}. Fix or remove the file; `blut \
                 cookbook add` writes a new one"
            );
            return;
        }
    };
    for entry in &installed.entries {
        if reg.compiled_cookbook_names().any(|name| name == entry.name) {
            let reason = format!(
                "a cookbook compiled into this binary is also named '{}'",
                entry.name
            );
            tracing::warn!(
                "installed cookbook {} is skipped: {reason}. Run `blut cookbook remove {}`",
                entry.name,
                entry.name
            );
            reg.register_broken_manifest(&entry.name, reason);
            continue;
        }
        match ManifestCookbook::load(entry) {
            Ok(cookbook) => reg.register_manifest(cookbook),
            Err(error) => {
                let reason = format!("{error:#}");
                tracing::warn!(
                    "installed cookbook {} (added from {}) is skipped: {reason}. Run `blut \
                     cookbook update {}` or `blut cookbook remove {}`",
                    entry.name,
                    entry.source,
                    entry.name,
                    entry.name
                );
                reg.register_broken_manifest(&entry.name, reason);
            }
        }
    }
}

// ── changing the list ───────────────────────────────────────────────

/// Run `change` on the installed list while holding its lock, and write the
/// result whole, by rename.
fn modify<T>(
    change: impl FnOnce(&mut Vec<InstalledCookbook>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let path = crate::paths::cookbooks_file()?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let lock_path = path.with_extension("json.lock");
    let _guard = crate::fslock::lock_path(&lock_path)
        .with_context(|| format!("lock {}", lock_path.display()))?;
    let mut entries = read(&path)?.entries;
    let out = change(&mut entries)?;
    let installed = InstalledCookbooks::new(entries);
    let body = serde_json::to_vec_pretty(&installed)?;
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, &body).with_context(|| format!("write {}", tmp.display()))?;
    if let Err(error) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(error).with_context(|| format!("replace {}", path.display()));
    }
    Ok(out)
}

/// A pinned copy of the folder `dir`, and its manifest.
struct Pinned {
    manifest: CookbookManifest,
    code: String,
    manifest_sha256: String,
}

/// Read `dir`'s manifest and copy its files into the store. Runs nothing from
/// the folder: `git` lists its files with hooks and fsmonitor off.
fn pin(dir: &Path) -> anyhow::Result<Pinned> {
    let manifest = crate::cookbooks::manifest::load(dir)?;
    let bytes = std::fs::read(dir.join(COOKBOOK_FILE))
        .with_context(|| format!("read {}", dir.join(COOKBOOK_FILE).display()))?;
    let snapshot = crate::snapshot::code::take(dir, &code_rules(&manifest, dir))?;
    Ok(Pinned {
        manifest,
        code: snapshot.id,
        manifest_sha256: manifest_sha256(&bytes),
    })
}

/// Which files of a cookbook's folder are copied: `include` and `exclude`,
/// with every relative data path left out, and `src` as an import folder when
/// there is one.
pub(crate) fn code_rules(manifest: &CookbookManifest, dir: &Path) -> CodeRules {
    let mut exclude = manifest.exclude.clone();
    for node in &manifest.nodes {
        for data in &node.data {
            if !Path::new(data).is_absolute() && !data.starts_with("~/") && !exclude.contains(data)
            {
                exclude.push(data.clone());
            }
        }
    }
    let mut import_roots = Vec::new();
    if dir.join("src").is_dir() {
        import_roots.push("src".to_string());
    }
    CodeRules {
        include: manifest.include.clone(),
        exclude,
        only: Vec::new(),
        import_roots,
    }
}

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// What `blut cookbook add` did.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Added {
    /// The new entry.
    pub entry: InstalledCookbook,
    /// Its manifest.
    pub manifest: CookbookManifest,
    /// The stems of its recipes.
    pub recipes: Vec<String>,
}

/// Install the cookbook in `dir`: read its manifest, pin a copy, and add the
/// entry. `compiled` are the names of the cookbooks compiled in, which no
/// installed cookbook may take. Nothing from the folder runs.
pub fn add(dir: &Path, python: Option<String>, compiled: &[&str]) -> anyhow::Result<Added> {
    let dir = absolute_dir(dir)?;
    let pinned = pin(&dir)?;
    let name = pinned.manifest.name.clone();
    if compiled.contains(&name.as_str()) {
        bail!(
            "a cookbook compiled into this binary is already named '{name}'; rename the cookbook \
             in {}",
            dir.join(COOKBOOK_FILE).display()
        );
    }
    let entry = InstalledCookbook::new(
        &name,
        dir.to_string_lossy(),
        &pinned.code,
        &pinned.manifest_sha256,
        now(),
    )
    .with_python(python);
    let stored = entry.clone();
    modify(move |entries| {
        if let Some(other) = entries.iter().find(|e| e.name == name) {
            bail!(
                "cookbook {name} is already installed (from {}); run `blut cookbook update \
                 {name}`, or `blut cookbook remove {name}` first",
                other.source
            );
        }
        entries.push(stored);
        Ok(())
    })?;
    let (_, tree) = crate::snapshot::code::open(&entry.code)?;
    Ok(Added {
        recipes: recipe_stems(&tree)?,
        entry,
        manifest: pinned.manifest,
    })
}

/// What `blut cookbook update` did.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Updated {
    /// The entry before.
    pub old: InstalledCookbook,
    /// The entry now.
    pub new: InstalledCookbook,
    /// What changed in the manifest, one line each.
    pub changes: Vec<String>,
}

/// Pin the folder cookbook `name` was added from again, and replace the entry.
pub fn update(name: &str) -> anyhow::Result<Updated> {
    let installed = read_installed()?;
    let old = installed
        .entries
        .iter()
        .find(|e| e.name == name)
        .cloned()
        .with_context(|| not_installed(name, &installed.entries))?;
    let dir = absolute_dir(Path::new(&old.source))?;
    let pinned = pin(&dir)?;
    if pinned.manifest.name != name {
        bail!(
            "{} now names cookbook '{}'; to rename it, `blut cookbook remove {name}` and add it \
             again",
            dir.join(COOKBOOK_FILE).display(),
            pinned.manifest.name
        );
    }
    let changes = match ManifestCookbook::load(&old) {
        Ok(before) => manifest_changes(&before.manifest, &pinned.manifest),
        Err(error) => vec![format!("the old copy cannot be read ({error:#})")],
    };
    let new = InstalledCookbook::new(
        name,
        &old.source,
        &pinned.code,
        &pinned.manifest_sha256,
        now(),
    )
    .with_python(old.python.clone());
    let stored = new.clone();
    modify(move |entries| {
        match entries.iter_mut().find(|e| e.name == stored.name) {
            Some(slot) => *slot = stored,
            None => bail!("cookbook {name} was removed while it was being updated"),
        }
        Ok(())
    })?;
    Ok(Updated { old, new, changes })
}

/// Remove cookbook `name` from the list. Its pinned copy stays in the store,
/// because jobs that ran it need it to resume.
pub fn remove(name: &str) -> anyhow::Result<InstalledCookbook> {
    modify(|entries| {
        let Some(at) = entries.iter().position(|e| e.name == name) else {
            bail!("{}", not_installed(name, entries));
        };
        Ok(entries.remove(at))
    })
}

fn not_installed(name: &str, entries: &[InstalledCookbook]) -> String {
    let names: Vec<String> = entries.iter().map(|e| e.name.clone()).collect();
    format!(
        "cookbook {name} is not installed; installed: {} (see `blut cookbook list`)",
        list_or_none(&names)
    )
}

fn absolute_dir(dir: &Path) -> anyhow::Result<PathBuf> {
    let dir = dir
        .canonicalize()
        .with_context(|| format!("open the cookbook folder {}", dir.display()))?;
    if !dir.join(COOKBOOK_FILE).is_file() {
        bail!(
            "{} has no {COOKBOOK_FILE}; a cookbook is a folder with one (docs/COOKBOOK_FORMAT.md)",
            dir.display()
        );
    }
    Ok(dir)
}

/// The nodes, arguments and kinds that differ between two manifests.
pub fn manifest_changes(old: &CookbookManifest, new: &CookbookManifest) -> Vec<String> {
    let before: BTreeMap<&str, &NodeDecl> = old.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let after: BTreeMap<&str, &NodeDecl> = new.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let mut out = Vec::new();
    for (id, node) in &after {
        let Some(was) = before.get(id) else {
            out.push(format!("node {id}: added"));
            continue;
        };
        if was.run != node.run || was.call != node.call {
            out.push(format!("node {id}: its program changed"));
        }
        for (name, decl) in &node.args {
            match was.args.get(name) {
                None => out.push(format!("node {id}: argument {name} added")),
                Some(old) if old != decl => out.push(format!("node {id}: argument {name} changed")),
                _ => {}
            }
        }
        for name in was.args.keys().filter(|n| !node.args.contains_key(*n)) {
            out.push(format!("node {id}: argument {name} removed"));
        }
        for (what, old_ports, new_ports) in [
            ("input", kinds_in(was), kinds_in(node)),
            ("output", kinds_out(was), kinds_out(node)),
        ] {
            for (port, kind) in &new_ports {
                match old_ports.get(port) {
                    None => out.push(format!("node {id}: {what} {port} ({kind}) added")),
                    Some(old) if old != kind => {
                        out.push(format!("node {id}: {what} {port} is now {kind}, was {old}"))
                    }
                    _ => {}
                }
            }
            for port in old_ports.keys().filter(|p| !new_ports.contains_key(*p)) {
                out.push(format!("node {id}: {what} {port} removed"));
            }
        }
    }
    for id in before.keys().filter(|id| !after.contains_key(*id)) {
        out.push(format!("node {id}: removed"));
    }
    out
}

fn kinds_in(node: &NodeDecl) -> BTreeMap<String, String> {
    node.inputs
        .iter()
        .map(|(port, decl)| (port.clone(), decl.kind.clone()))
        .collect()
}

fn kinds_out(node: &NodeDecl) -> BTreeMap<String, String> {
    node.outputs
        .iter()
        .map(|(port, decl)| (port.clone(), decl.kind.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blut_types::cookbook::{ArgDecl, ArgType, InputDecl, OutputDecl};

    #[test]
    fn absent_is_empty_and_corrupt_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cookbooks.json");
        assert!(read(&path).unwrap().entries.is_empty());
        assert!(!path.exists(), "reading creates nothing");

        let one = InstalledCookbook::new("tinyclf", "/src/tinyclf", "sha256:00", "11", 1);
        let installed = InstalledCookbooks::new(vec![one]);
        std::fs::write(&path, serde_json::to_vec(&installed).unwrap()).unwrap();
        assert_eq!(read(&path).unwrap(), installed);

        let other_schema = r#"{"schema":"blut.cookbooks-installed/v9","entries":[]}"#;
        for bad in ["", "{", "[]", r#"{"entries":[]}"#, other_schema] {
            std::fs::write(&path, bad).unwrap();
            assert!(read(&path).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn changes_name_nodes_args_and_kinds() {
        let node = |kind: &str| {
            NodeDecl::calling("train", "m:f")
                .with_args(BTreeMap::from([(
                    "lr".to_string(),
                    ArgDecl::new(ArgType::Float),
                )]))
                .with_inputs(BTreeMap::from([("data".to_string(), InputDecl::new(kind))]))
                .with_outputs(BTreeMap::from([(
                    "model".to_string(),
                    OutputDecl::new("c.model"),
                )]))
        };
        let old =
            CookbookManifest::new("c", vec![node("c.table"), NodeDecl::calling("gone", "m:g")]);
        let mut changed = node("c.rows");
        changed
            .args
            .insert("steps".into(), ArgDecl::new(ArgType::Int));
        let new = CookbookManifest::new("c", vec![changed]);
        assert_eq!(
            manifest_changes(&old, &new),
            [
                "node train: argument steps added",
                "node train: input data is now c.rows, was c.table",
                "node gone: removed",
            ]
        );
        assert!(manifest_changes(&new, &new).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn recipe_paths_become_absolute_in_the_copy() {
        let mut args = serde_json::json!({
            "shrink": 0.1,
            "in": {"a": {"path": "samples/x.csv"}, "b": {"path": "/abs"}, "c": {"node": 0}}
        });
        absolute_input_paths(&mut args, Path::new("/tree"));
        assert_eq!(
            args["in"]["a"]["path"],
            Path::new("/tree")
                .join("samples/x.csv")
                .to_string_lossy()
                .as_ref()
        );
        assert_eq!(args["in"]["b"]["path"], "/abs");
        assert_eq!(args["in"]["c"], serde_json::json!({"node": 0}));
    }
}
