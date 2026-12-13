// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Code snapshots: a project's files, copied and named by their content.
//! Written by package SA-snapshot.
//!
//! The list of files is what git would show: tracked files, uncommitted edits
//! and new files, nothing ignored. Listing them runs nothing from the project:
//! git is called with `core.fsmonitor=false` and `core.hooksPath=/dev/null`,
//! because a repository can set `core.fsmonitor` to a program that a plain
//! `git ls-files` runs.
//!
//! The store holds `<hex>/manifest.json` and `<hex>/tree/`, where `<hex>` is
//! the id without its `sha256:` prefix. The tree is read-only.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, bail};
use blut_types::cookbook::{CodeFile, CodeOrigin, CodeSnapshot};
use sha2::{Digest, Sha256};

/// Which files of a project are copied.
#[allow(dead_code)] // read by SA-script, SA-score, CF-catalog
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CodeRules {
    /// Files to add although git ignores them.
    pub(crate) include: Vec<String>,
    /// Files to leave out.
    pub(crate) exclude: Vec<String>,
    /// When not empty, exactly these files.
    pub(crate) only: Vec<String>,
    /// Folders Python imports from. Compiled modules in them are copied
    /// although git ignores them.
    pub(crate) import_roots: Vec<String>,
}

/// The largest file copied that `include` does not name.
const FILE_LIMIT: u64 = 16 << 20;
/// The largest total of the files `include` does not name.
const TOTAL_LIMIT: u64 = 256 << 20;
/// The largest file named in `include`, or a compiled module.
const NAMED_LIMIT: u64 = 1 << 30;
/// How long a git or Python call may take.
pub(super) const CALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Folders a walk outside git never enters.
const WALK_SKIP: [&str; 5] = [".git", ".venv", "venv", "node_modules", "__pycache__"];
/// Suffixes of compiled Python modules.
const COMPILED: [&str; 3] = [".so", ".pyd", ".dylib"];

/// Copy the files of the project `root` that `rules` select. Nothing in it is
/// run.
///
/// Declared data is never copied: the caller lists its paths in `exclude`.
#[allow(dead_code)] // read by SA-script, SA-score, CF-catalog
pub(crate) fn take(root: &Path, rules: &CodeRules) -> anyhow::Result<CodeSnapshot> {
    let root = root
        .canonicalize()
        .with_context(|| format!("open the project folder {}", root.display()))?;
    let git = in_git(&root);
    let candidates = select(&root, rules, git)?;
    check_limits(&root, &candidates)?;
    let store = store_dir()?;
    let snapshot = copy_into_store(&root, &store, &candidates)?;
    let origin = if git {
        git_origin(&root)
    } else {
        CodeOrigin::new(root.display().to_string())
    };
    Ok(snapshot.with_origin(Some(origin)))
}

/// The snapshot `id` and the directory of its files.
#[allow(dead_code)] // read by SA-script, EX-champion-ops
pub(crate) fn open(id: &str) -> anyhow::Result<(CodeSnapshot, PathBuf)> {
    let dir = store_root_path()?.join(hex_of(id)?);
    let manifest = dir.join("manifest.json");
    let text = std::fs::read_to_string(&manifest).with_context(|| {
        format!(
            "code snapshot {id} is not in the store ({}); take it again",
            manifest.display()
        )
    })?;
    let snapshot: CodeSnapshot =
        serde_json::from_str(&text).with_context(|| format!("read {}", manifest.display()))?;
    if snapshot.id != id || CodeSnapshot::content_id(&snapshot.files) != id {
        bail!(
            "{} does not match the id {id}: the store is damaged. Remove {} and take the \
             snapshot again",
            manifest.display(),
            dir.display()
        );
    }
    touch(&manifest);
    Ok((snapshot, dir.join("tree")))
}

/// Write the files of snapshot `id` into `dest`, checking each against its
/// digest. `dest` must be missing or empty.
#[allow(dead_code)] // read by SA-node
pub(crate) fn materialize(id: &str, dest: &Path) -> anyhow::Result<()> {
    let (snapshot, tree) = open(id)?;
    if dest.exists()
        && std::fs::read_dir(dest)
            .with_context(|| format!("read {}", dest.display()))?
            .next()
            .is_some()
    {
        bail!(
            "{} is not empty; a snapshot is only written into an empty folder",
            dest.display()
        );
    }
    std::fs::create_dir_all(dest).with_context(|| format!("create {}", dest.display()))?;
    for file in &snapshot.files {
        let to = dest.join(&file.path);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        if let Some(link) = &file.link {
            make_link(link, &to)?;
            continue;
        }
        let from = tree.join(&file.path);
        // std::fs::copy uses copy_file_range, which shares blocks where the
        // filesystem can. The copy is read back and checked.
        std::fs::copy(&from, &to)
            .with_context(|| format!("copy {} to {}", from.display(), to.display()))?;
        set_mode(&to, file.mode)?;
        let (bytes, sha) = sha256_file(&to)?;
        if bytes != file.bytes || sha != file.sha256 {
            bail!(
                "{} in code snapshot {id} does not match its digest: the store is damaged. \
                 Remove {} and take the snapshot again",
                file.path,
                tree.parent().unwrap_or(&tree).display()
            );
        }
    }
    Ok(())
}

/// How a file differs between two snapshots.
#[non_exhaustive]
#[allow(dead_code)] // read by EX-arms, SA-preflight
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FileChange {
    /// Only the second has it.
    Added,
    /// Only the first has it.
    Removed,
    /// Both have it, with different content. For a file that is not UTF-8
    /// text, `plus` is its new size and `minus` its old size, in bytes.
    Changed {
        /// Lines added.
        plus: u64,
        /// Lines removed.
        minus: u64,
    },
}

/// What differs between the snapshots `from` and `to`, by path.
#[allow(dead_code)] // read by EX-arms, SA-preflight
pub(crate) fn diff(from: &str, to: &str) -> anyhow::Result<Vec<(String, FileChange)>> {
    let (a, a_tree) = open(from)?;
    let (b, b_tree) = open(to)?;
    let old: BTreeMap<&str, &CodeFile> = a.files.iter().map(|f| (f.path.as_str(), f)).collect();
    let new: BTreeMap<&str, &CodeFile> = b.files.iter().map(|f| (f.path.as_str(), f)).collect();
    let paths: BTreeSet<&str> = old.keys().chain(new.keys()).copied().collect();
    let mut out = Vec::new();
    for path in paths {
        match (old.get(path), new.get(path)) {
            (Some(_), None) => out.push((path.to_string(), FileChange::Removed)),
            (None, Some(_)) => out.push((path.to_string(), FileChange::Added)),
            (Some(x), Some(y)) if x.sha256 != y.sha256 || x.link != y.link => {
                let change = if x.link.is_some() || y.link.is_some() {
                    FileChange::Changed { plus: 1, minus: 1 }
                } else {
                    let before = std::fs::read(a_tree.join(path))
                        .with_context(|| format!("read {path} of {from}"))?;
                    let after = std::fs::read(b_tree.join(path))
                        .with_context(|| format!("read {path} of {to}"))?;
                    line_change(&before, &after)
                };
                out.push((path.to_string(), change));
            }
            _ => {}
        }
    }
    Ok(out)
}

/// Remove the snapshots that are not in `keep` and were not used for
/// `older_than`, and copies left behind by an interrupted [`take`]. Returns
/// the bytes freed.
pub(crate) fn prune_unprotected(
    keep: &HashSet<String>,
    older_than: Duration,
) -> anyhow::Result<u64> {
    let store = store_root_path()?;
    let Ok(entries) = std::fs::read_dir(&store) else {
        return Ok(0);
    };
    let now = SystemTime::now();
    let mut freed = 0;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let stamp = if is_hex64(&name) {
            if keep.contains(&format!("sha256:{name}")) {
                continue;
            }
            path.join("manifest.json")
        } else if name.starts_with(".tmp-") {
            path.clone()
        } else {
            continue;
        };
        let used = std::fs::symlink_metadata(&stamp)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        if now.duration_since(used).unwrap_or_default() < older_than {
            continue;
        }
        let bytes = tree_bytes(&path);
        make_writable(&path);
        std::fs::remove_dir_all(&path).with_context(|| format!("remove {}", path.display()))?;
        freed += bytes;
    }
    Ok(freed)
}

// ── selecting files ────────────────────────────────────────────────────────

/// A file to copy.
#[derive(Debug, Clone, Default)]
struct Candidate {
    /// Relative to the root, with `/`.
    rel: String,
    /// Tracked by git.
    tracked: bool,
    /// Named in `include`: exempt from the excludes and the secret rule.
    named: bool,
    /// May be up to [`NAMED_LIMIT`] and is not counted in the total.
    large: bool,
}

fn add(chosen: &mut BTreeMap<String, Candidate>, c: Candidate) {
    let slot = chosen.entry(c.rel.clone()).or_insert_with(|| Candidate {
        rel: c.rel.clone(),
        ..Candidate::default()
    });
    slot.tracked |= c.tracked;
    slot.named |= c.named;
    slot.large |= c.large;
}

fn select(root: &Path, rules: &CodeRules, git: bool) -> anyhow::Result<Vec<Candidate>> {
    let mut chosen: BTreeMap<String, Candidate> = BTreeMap::new();
    let user_excluded = |rel: &str| rules.exclude.iter().any(|p| matches(p, rel));

    if !rules.only.is_empty() {
        for rel in walk(root, root, true)? {
            if rules.only.iter().any(|p| matches(p, &rel)) && !user_excluded(&rel) {
                add(
                    &mut chosen,
                    Candidate {
                        rel,
                        ..Candidate::default()
                    },
                );
            }
        }
    } else {
        let listed = if git {
            git_files(root, "", &user_excluded)?
        } else {
            walk(root, root, false)?
                .into_iter()
                .filter(|rel| !user_excluded(rel))
                .map(|rel| (rel, false))
                .collect()
        };
        let experiment_dirs: Vec<String> = listed
            .iter()
            .filter_map(|(rel, _)| rel.strip_suffix("/experiment.toml").map(str::to_string))
            .collect();
        let default_excluded = |rel: &str| {
            rel == "experiment.toml"
                || rel.ends_with(".md")
                || rel.ends_with(".ipynb")
                || experiment_dirs.iter().any(|d| {
                    rel.len() > d.len()
                        && rel.starts_with(d.as_str())
                        && rel[d.len()..].starts_with('/')
                })
        };
        for (rel, tracked) in listed {
            if default_excluded(&rel) || user_excluded(&rel) {
                continue;
            }
            add(
                &mut chosen,
                Candidate {
                    rel,
                    tracked,
                    ..Candidate::default()
                },
            );
        }
        for import_root in &rules.import_roots {
            let dir = root.join(import_root);
            if !dir.is_dir() || !normalize(&dir).starts_with(root) {
                continue;
            }
            for rel in compiled_modules(root, &dir)? {
                if !user_excluded(&rel) {
                    add(
                        &mut chosen,
                        Candidate {
                            rel,
                            large: true,
                            ..Candidate::default()
                        },
                    );
                }
            }
        }
    }
    if !rules.include.is_empty() {
        for rel in walk(root, root, true)? {
            if rules.include.iter().any(|p| matches(p, &rel)) {
                add(
                    &mut chosen,
                    Candidate {
                        rel,
                        named: true,
                        large: true,
                        ..Candidate::default()
                    },
                );
            }
        }
    }
    let out: Vec<Candidate> = chosen.into_values().collect();
    for c in &out {
        if !c.named && secret_name(&c.rel) {
            refuse_or_warn_secret(root, c, "is named like a secret file")?;
        }
    }
    Ok(out)
}

fn refuse_or_warn_secret(root: &Path, c: &Candidate, why: &str) -> anyhow::Result<()> {
    if c.tracked {
        eprintln!(
            "warning: {} {why}, and git tracks it, so it is copied into the code snapshot. \
             If it holds a secret, remove it from git.",
            c.rel
        );
        return Ok(());
    }
    bail!(
        "refusing to copy {} from {}: it {why}. Move it out of the project, or add it to \
         .gitignore or to `exclude`; if it belongs in the snapshot, name it in `include`.",
        c.rel,
        root.display()
    )
}

/// `.env*`, `*.pem`, `*.key`, `id_*` without an extension (SSH keys),
/// `.netrc` and `credentials*.json`.
fn secret_name(rel: &str) -> bool {
    let name = rel.rsplit('/').next().unwrap_or(rel);
    name.starts_with(".env")
        || name.ends_with(".pem")
        || name.ends_with(".key")
        || (name.starts_with("id_") && !name.contains('.'))
        || name == ".netrc"
        || (name.starts_with("credentials") && name.ends_with(".json"))
}

/// Whether `head` has a PEM private-key line.
fn has_private_key(head: &[u8]) -> bool {
    String::from_utf8_lossy(head).lines().any(|line| {
        let line = line.trim();
        line.starts_with("-----BEGIN ") && line.ends_with("PRIVATE KEY-----")
    })
}

/// Refuse files over the limits, naming the five largest and the line to add.
fn check_limits(root: &Path, candidates: &[Candidate]) -> anyhow::Result<()> {
    let mut sizes = Vec::with_capacity(candidates.len());
    for c in candidates {
        let meta = std::fs::symlink_metadata(root.join(&c.rel))
            .with_context(|| format!("stat {}", root.join(&c.rel).display()))?;
        let bytes = if meta.is_file() { meta.len() } else { 0 };
        sizes.push((bytes, c));
    }
    let mut over: Vec<(u64, &Candidate)> = sizes
        .iter()
        .filter(|(bytes, c)| *bytes > if c.large { NAMED_LIMIT } else { FILE_LIMIT })
        .copied()
        .collect();
    let total: u64 = sizes.iter().filter(|(_, c)| !c.large).map(|(b, _)| b).sum();
    let problem = if !over.is_empty() {
        format!(
            "{} {} over the limit of 16 MiB a file (1 GiB for files named in `include`)",
            over.len(),
            if over.len() == 1 {
                "file is"
            } else {
                "files are"
            }
        )
    } else if total > TOTAL_LIMIT {
        over = sizes.iter().filter(|(_, c)| !c.large).copied().collect();
        format!(
            "the project's files come to {}, over the limit of 256 MiB",
            mib(total)
        )
    } else {
        return Ok(());
    };
    over.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.rel.cmp(&b.1.rel)));
    over.truncate(5);
    let largest: Vec<String> = over
        .iter()
        .map(|(bytes, c)| format!("  {} ({})", c.rel, mib(*bytes)))
        .collect();
    let line: Vec<String> = over.iter().map(|(_, c)| format!("{:?}", c.rel)).collect();
    bail!(
        "cannot snapshot {}: {problem}. The largest:\n{}\nLeave them out with\n  exclude = [{}]\n\
         in the [code] table of the experiment file, or list data files in `data`.",
        root.display(),
        largest.join("\n"),
        line.join(", ")
    )
}

fn mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / (1u64 << 20) as f64)
}

/// The files under `dir` (inside `root`), relative to `root`. With `all`, only
/// `.git` is skipped; otherwise the usual tool folders are too, and a folder
/// holding another repository is refused.
fn walk(root: &Path, dir: &Path, all: bool) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).with_context(|| format!("read {}", dir.display()))?;
        for entry in entries {
            let entry = entry.with_context(|| format!("read {}", dir.display()))?;
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let kind = entry
                .file_type()
                .with_context(|| format!("stat {}", path.display()))?;
            if kind.is_dir() {
                if name == ".git" || (!all && WALK_SKIP.contains(&name.as_str())) {
                    continue;
                }
                if !all && path.join(".git").exists() {
                    bail!(
                        "{} is another git repository inside the project. Add it as a git \
                         submodule, move it out, or list it in `exclude`.",
                        path.display()
                    );
                }
                stack.push(path);
            } else if all || !name.ends_with(".pyc") {
                out.push(relative(root, &path)?);
            }
        }
    }
    out.sort();
    Ok(out)
}

/// The compiled modules Python can import from the folder `dir`: those in it
/// and in the packages below it (folders with an `__init__.py`), relative to
/// `root`. Build folders and environments are not packages, so their compiled
/// files are not taken.
fn compiled_modules(root: &Path, dir: &Path) -> anyhow::Result<Vec<String>> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).with_context(|| format!("read {}", dir.display()))?;
        for entry in entries {
            let entry = entry.with_context(|| format!("read {}", dir.display()))?;
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let kind = entry
                .file_type()
                .with_context(|| format!("stat {}", path.display()))?;
            if kind.is_dir() {
                if !WALK_SKIP.contains(&name.as_str()) && path.join("__init__.py").is_file() {
                    stack.push(path);
                }
            } else if kind.is_file() && COMPILED.iter().any(|s| name.ends_with(s)) {
                out.push(relative(root, &path)?);
            }
        }
    }
    out.sort();
    Ok(out)
}

fn relative(root: &Path, path: &Path) -> anyhow::Result<String> {
    let rel = path
        .strip_prefix(root)
        .with_context(|| format!("{} is outside {}", path.display(), root.display()))?;
    let parts: Vec<String> = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    Ok(parts.join("/"))
}

/// Whether `pattern` matches the relative path `rel`. A pattern without `/`
/// matches a name at any depth; a pattern that matches a folder matches all of
/// it. `*` and `?` stay within one name, `**` crosses folders.
pub(super) fn matches(pattern: &str, rel: &str) -> bool {
    let pattern = pattern.trim_start_matches("./").trim_end_matches('/');
    if pattern.is_empty() {
        return false;
    }
    let segments: Vec<&str> = rel.split('/').collect();
    let pat: Vec<&str> = pattern.split('/').collect();
    if pat.len() == 1 {
        return segments.iter().any(|s| glob(pat[0], s));
    }
    (1..=segments.len()).any(|n| match_segments(&pat, &segments[..n]))
}

fn match_segments(pat: &[&str], path: &[&str]) -> bool {
    match pat.split_first() {
        None => path.is_empty(),
        Some((&"**", rest)) => (0..=path.len()).any(|skip| match_segments(rest, &path[skip..])),
        Some((first, rest)) => {
            !path.is_empty() && glob(first, path[0]) && match_segments(rest, &path[1..])
        }
    }
}

fn glob(pattern: &str, name: &str) -> bool {
    fn go(p: &[u8], n: &[u8]) -> bool {
        match p.split_first() {
            None => n.is_empty(),
            Some((b'*', rest)) => (0..=n.len()).any(|i| go(rest, &n[i..])),
            Some((b'?', rest)) => !n.is_empty() && go(rest, &n[1..]),
            Some((c, rest)) => n.first() == Some(c) && go(rest, &n[1..]),
        }
    }
    go(pattern.as_bytes(), name.as_bytes())
}

// ── git, without running anything from the repository ──────────────────────

/// `git` with the overrides that keep it from running a program the
/// repository names, and without any GIT_* variable of the caller.
pub(super) fn git(dir: &Path) -> Command {
    let mut cmd = Command::new("git");
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("GIT_") {
            cmd.env_remove(key);
        }
    }
    cmd.current_dir(dir)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_TERMINAL_PROMPT", "0")
        .args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.hooksPath=/dev/null",
        ]);
    cmd
}

fn in_git(root: &Path) -> bool {
    let mut cmd = git(root);
    cmd.args(["rev-parse", "--is-inside-work-tree"]);
    matches!(run_bounded(&mut cmd, CALL_TIMEOUT, "git rev-parse"), Ok(out)
        if out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "true")
}

fn git_list(dir: &Path, extra: &[&str]) -> anyhow::Result<Vec<String>> {
    let mut cmd = git(dir);
    cmd.args(["ls-files", "-z"]).args(extra);
    let out = run_bounded(&mut cmd, CALL_TIMEOUT, "git ls-files")?;
    if !out.status.success() {
        bail!(
            "git ls-files failed in {}: {}",
            dir.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let mut listed: Vec<String> = Vec::new();
    for raw in out.stdout.split(|b| *b == 0) {
        if raw.is_empty() {
            continue;
        }
        let path = String::from_utf8(raw.to_vec())
            .map_err(|_| anyhow::anyhow!("a file name in {} is not UTF-8", dir.display()))?;
        // An unmerged file is listed once per stage.
        if listed.last() != Some(&path) {
            listed.push(path);
        }
    }
    Ok(listed)
}

/// The files git shows under `prefix` of `root`, with whether each is
/// tracked. A submodule's files are listed the same way inside it.
fn git_files(
    root: &Path,
    prefix: &str,
    excluded: &dyn Fn(&str) -> bool,
) -> anyhow::Result<Vec<(String, bool)>> {
    let dir = if prefix.is_empty() {
        root.to_path_buf()
    } else {
        root.join(prefix)
    };
    let join = |rel: &str| {
        if prefix.is_empty() {
            rel.to_string()
        } else {
            format!("{prefix}/{rel}")
        }
    };
    let mut out = Vec::new();
    for rel in git_list(&dir, &["--cached"])? {
        let path = dir.join(&rel);
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue; // deleted, not yet committed
        };
        if meta.is_dir() {
            if path.join(".git").exists() && !excluded(&join(&rel)) {
                out.extend(git_files(root, &join(&rel), excluded)?);
            }
            continue;
        }
        out.push((join(&rel), true));
    }
    for rel in git_list(&dir, &["--others", "--exclude-standard"])? {
        if let Some(folder) = rel.strip_suffix('/') {
            if excluded(&join(folder)) {
                continue;
            }
            bail!(
                "{} is another git repository inside the project. Add it as a git submodule, \
                 move it out, or list it in `exclude`.",
                dir.join(folder).display()
            );
        }
        if std::fs::symlink_metadata(dir.join(&rel)).is_ok() {
            out.push((join(&rel), false));
        }
    }
    Ok(out)
}

fn git_text(root: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = git(root);
    cmd.args(args);
    let out = run_bounded(&mut cmd, CALL_TIMEOUT, "git").ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !text.is_empty()).then_some(text)
}

fn git_origin(root: &Path) -> CodeOrigin {
    let commit = git_text(root, &["rev-parse", "--verify", "-q", "HEAD"]);
    let branch = git_text(root, &["symbolic-ref", "--short", "-q", "HEAD"]);
    let dirty = git_text(
        root,
        &[
            "status",
            "--porcelain",
            "-z",
            "--untracked-files=normal",
            "--",
            ".",
        ],
    )
    .is_some();
    CodeOrigin::new(root.display().to_string())
        .with_commit(commit)
        .with_branch(branch)
        .with_dirty(dirty)
}

/// Where the project's `origin` remote points, without credentials. For
/// display only: CodeOrigin has no field for it, and it is never part of an id.
#[allow(dead_code)] // read by SA-script, SA-preflight
pub(crate) fn remote(root: &Path) -> Option<String> {
    git_text(root, &["config", "--get", "remote.origin.url"])
        .map(|url| crate::broker::history::strip_credentials(&url))
}

/// Run `cmd` with stdin closed, collect its output, and stop it after
/// `timeout`.
pub(super) fn run_bounded(
    cmd: &mut Command,
    timeout: Duration,
    what: &str,
) -> anyhow::Result<Output> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().with_context(|| format!("start {what}"))?;
    let reader = |pipe: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut pipe) = pipe {
                let _ = pipe.read_to_end(&mut buf);
            }
            buf
        })
    };
    let out_thread = reader(
        child
            .stdout
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
    );
    let err_thread = reader(
        child
            .stderr
            .take()
            .map(|p| Box::new(p) as Box<dyn Read + Send>),
    );
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child
            .try_wait()
            .with_context(|| format!("wait for {what}"))?
        {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            bail!(
                "{what} did not finish within {} s and was stopped",
                timeout.as_secs()
            );
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    Ok(Output {
        status,
        stdout: out_thread.join().unwrap_or_default(),
        stderr: err_thread.join().unwrap_or_default(),
    })
}

// ── copying ────────────────────────────────────────────────────────────────

/// A test's hook on a file just read.
#[cfg(test)]
type ReadHook = Option<Box<dyn FnMut(&Path)>>;

#[cfg(test)]
thread_local! {
    /// Called after a file is read and before it is checked again; a test
    /// changes the file here.
    pub(super) static AFTER_READ: std::cell::RefCell<ReadHook> =
        const { std::cell::RefCell::new(None) };
}

fn copy_into_store(
    root: &Path,
    store: &Path,
    candidates: &[Candidate],
) -> anyhow::Result<CodeSnapshot> {
    let tmp = store.join(format!(
        ".tmp-{}-{}",
        std::process::id(),
        uuid::Uuid::new_v4().simple()
    ));
    let discard = |tmp: &Path| {
        make_writable(tmp);
        let _ = std::fs::remove_dir_all(tmp);
    };
    let snapshot = match fill(root, &tmp, candidates) {
        Ok(s) => s,
        Err(e) => {
            discard(&tmp);
            return Err(e);
        }
    };
    let dir = store.join(hex_of(&snapshot.id)?);
    if dir.join("manifest.json").exists() {
        discard(&tmp);
        touch(&dir.join("manifest.json"));
        return Ok(snapshot);
    }
    if let Err(e) = std::fs::rename(&tmp, &dir) {
        discard(&tmp);
        if !dir.join("manifest.json").exists() {
            return Err(e).with_context(|| format!("move the snapshot into {}", dir.display()));
        }
    }
    Ok(snapshot)
}

fn fill(root: &Path, tmp: &Path, candidates: &[Candidate]) -> anyhow::Result<CodeSnapshot> {
    let tree = tmp.join("tree");
    std::fs::create_dir_all(&tree).with_context(|| format!("create {}", tree.display()))?;
    let mut files = Vec::with_capacity(candidates.len());
    for c in candidates {
        let from = root.join(&c.rel);
        let to = tree.join(&c.rel);
        if let Some(parent) = to.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        let meta =
            std::fs::symlink_metadata(&from).with_context(|| format!("stat {}", from.display()))?;
        if meta.file_type().is_symlink() {
            files.push(copy_link(root, &from, &to, &c.rel)?);
            continue;
        }
        if !meta.is_file() {
            continue;
        }
        let (file, key) = match copy_file(&from, &to, &c.rel)? {
            Some(done) => done,
            None => copy_file(&from, &to, &c.rel)?.with_context(|| {
                format!(
                    "{} changed while it was copied, twice. Stop whatever is writing it and \
                     take the snapshot again.",
                    from.display()
                )
            })?,
        };
        if key && !c.named {
            refuse_or_warn_secret(root, c, "holds a private key")?;
        }
        files.push(file);
    }
    let snapshot = CodeSnapshot::new(files);
    let manifest = tmp.join("manifest.json");
    std::fs::write(&manifest, serde_json::to_vec_pretty(&snapshot)?)
        .with_context(|| format!("write {}", manifest.display()))?;
    make_read_only(&tree);
    Ok(snapshot)
}

fn stamp(meta: &std::fs::Metadata) -> (u64, Option<SystemTime>) {
    (meta.len(), meta.modified().ok())
}

/// Copy one file while hashing it. `None` when it changed meanwhile; else the
/// file and whether its head holds a private key.
fn copy_file(from: &Path, to: &Path, rel: &str) -> anyhow::Result<Option<(CodeFile, bool)>> {
    let mut src = std::fs::File::open(from).with_context(|| format!("open {}", from.display()))?;
    let before = src
        .metadata()
        .with_context(|| format!("stat {}", from.display()))?;
    let mut dst = std::fs::File::create(to).with_context(|| format!("create {}", to.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    let mut key = false;
    loop {
        let n = src
            .read(&mut buf)
            .with_context(|| format!("read {}", from.display()))?;
        if n == 0 {
            break;
        }
        if total == 0 {
            key = has_private_key(&buf[..n.min(64 << 10)]);
        }
        hasher.update(&buf[..n]);
        dst.write_all(&buf[..n])
            .with_context(|| format!("write {}", to.display()))?;
        total += n as u64;
    }
    drop(dst);
    #[cfg(test)]
    AFTER_READ.with(|hook| {
        if let Some(hook) = hook.borrow_mut().as_mut() {
            hook(from);
        }
    });
    let after = std::fs::metadata(from).with_context(|| format!("stat {}", from.display()))?;
    if stamp(&before) != stamp(&after) || total != before.len() {
        return Ok(None);
    }
    let mode = if executable(&before) { 0o755 } else { 0o644 };
    let sha = faster_hex::hex_string(&hasher.finalize());
    Ok(Some((CodeFile::new(rel, mode, total, sha), key)))
}

fn copy_link(root: &Path, from: &Path, to: &Path, rel: &str) -> anyhow::Result<CodeFile> {
    let target =
        std::fs::read_link(from).with_context(|| format!("read the link {}", from.display()))?;
    let resolved = if target.is_absolute() {
        target.clone()
    } else {
        from.parent().unwrap_or(root).join(&target)
    };
    if !normalize(&resolved).starts_with(root) {
        bail!(
            "{rel} links to {}, outside the project {}. List that path in `data` in the \
             experiment file instead, or replace the link with the file.",
            target.display(),
            root.display()
        );
    }
    let text = target.to_string_lossy().replace('\\', "/");
    make_link(&text, to)?;
    let sha = faster_hex::hex_string(&Sha256::digest(text.as_bytes()));
    Ok(CodeFile::new(rel, 0o644, 0, sha).with_link(Some(text)))
}

/// `path` with `.` and `..` resolved by name.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(unix)]
fn make_link(target: &str, at: &Path) -> anyhow::Result<()> {
    std::os::unix::fs::symlink(target, at).with_context(|| format!("link {}", at.display()))
}

#[cfg(not(unix))]
fn make_link(target: &str, at: &Path) -> anyhow::Result<()> {
    bail!(
        "{} links to {target}; links in snapshots need a Unix host",
        at.display()
    )
}

#[cfg(unix)]
fn executable(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    meta.permissions().mode() & 0o111 != 0
}

#[cfg(not(unix))]
fn executable(_meta: &std::fs::Metadata) -> bool {
    false
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) -> anyhow::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
        .with_context(|| format!("set the mode of {}", path.display()))
}

#[cfg(not(unix))]
fn set_mode(path: &Path, _mode: u32) -> anyhow::Result<()> {
    set_tree_writable(path, true);
    Ok(())
}

/// Make every file and folder under `dir` read-only.
fn make_read_only(dir: &Path) {
    set_tree_writable(dir, false);
}

/// Make every file and folder under `dir` writable again, so it can be
/// removed.
fn make_writable(dir: &Path) {
    set_tree_writable(dir, true);
}

#[cfg(unix)]
fn set_tree_writable(path: &Path, writable: bool) {
    use std::os::unix::fs::PermissionsExt;
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if meta.file_type().is_symlink() {
        return;
    }
    if meta.is_dir() {
        if writable {
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700));
        }
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                set_tree_writable(&entry.path(), writable);
            }
        }
        if !writable {
            let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o555));
        }
    } else {
        let mode = meta.permissions().mode() & 0o777;
        let mode = if writable { mode | 0o200 } else { mode & 0o555 };
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode));
    }
}

#[cfg(not(unix))]
fn set_tree_writable(path: &Path, writable: bool) {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if meta.is_dir() {
        if let Ok(entries) = std::fs::read_dir(path) {
            for entry in entries.flatten() {
                set_tree_writable(&entry.path(), writable);
            }
        }
    } else {
        let mut perms = meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        perms.set_readonly(!writable);
        let _ = std::fs::set_permissions(path, perms);
    }
}

fn tree_bytes(path: &Path) -> u64 {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return 0;
    };
    if !meta.is_dir() {
        return meta.len();
    }
    std::fs::read_dir(path)
        .map(|entries| entries.flatten().map(|e| tree_bytes(&e.path())).sum())
        .unwrap_or(0)
}

/// Mark `path` as used now. Best effort.
fn touch(path: &Path) {
    if let Ok(file) = std::fs::File::open(path) {
        let _ = file.set_times(std::fs::FileTimes::new().set_modified(SystemTime::now()));
    }
}

// ── the store and digests ──────────────────────────────────────────────────

/// The store, without creating it.
fn store_root_path() -> anyhow::Result<PathBuf> {
    Ok(super::store_root()?)
}

/// The store, created with mode 0700 when it is missing. It holds source
/// code, and is never under a cache directory.
pub(super) fn store_dir() -> anyhow::Result<PathBuf> {
    let store = store_root_path()?;
    if !store.is_dir() {
        std::fs::create_dir_all(&store).with_context(|| format!("create {}", store.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&store, std::fs::Permissions::from_mode(0o700))
                .with_context(|| format!("set the mode of {}", store.display()))?;
        }
    }
    Ok(store)
}

fn is_hex64(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The hex part of `sha256:<hex>`, checked.
pub(super) fn hex_of(id: &str) -> anyhow::Result<&str> {
    match id.strip_prefix("sha256:") {
        Some(hex) if is_hex64(hex) => Ok(hex),
        _ => bail!("{id} is not a snapshot id (sha256: and 64 hex digits)"),
    }
}

/// The size and SHA-256 of the file at `path`.
pub(super) fn sha256_file(path: &Path) -> anyhow::Result<(u64, String)> {
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, faster_hex::hex_string(&hasher.finalize())))
}

// ── line counts ────────────────────────────────────────────────────────────

fn line_change(before: &[u8], after: &[u8]) -> FileChange {
    let text = |b: &[u8]| !b.contains(&0) && std::str::from_utf8(b).is_ok();
    if !text(before) || !text(after) {
        return FileChange::Changed {
            plus: after.len() as u64,
            minus: before.len() as u64,
        };
    }
    fn lines(b: &[u8]) -> Vec<&[u8]> {
        let b = b.strip_suffix(b"\n").unwrap_or(b);
        if b.is_empty() {
            Vec::new()
        } else {
            b.split(|c| *c == b'\n').collect()
        }
    }
    let (a, b) = (lines(before), lines(after));
    let common = common_lines(&a, &b);
    FileChange::Changed {
        plus: (b.len() - common) as u64,
        minus: (a.len() - common) as u64,
    }
}

/// The length of the longest common subsequence of `a` and `b`, by Myers'
/// algorithm. Past 20 000 edits it counts shared lines instead.
fn common_lines(a: &[&[u8]], b: &[&[u8]]) -> usize {
    let (n, m) = (a.len() as isize, b.len() as isize);
    let max = (n + m).min(20_000);
    let offset = max + 1;
    let mut v = vec![0isize; (2 * max + 3) as usize];
    for d in 0..=max {
        let mut k = -d;
        while k <= d {
            let idx = (k + offset) as usize;
            let mut x = if k == -d || (k != d && v[idx - 1] < v[idx + 1]) {
                v[idx + 1]
            } else {
                v[idx - 1] + 1
            };
            let mut y = x - k;
            while x < n && y < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if x >= n && y >= m {
                return ((n + m - d) / 2) as usize;
            }
            k += 2;
        }
    }
    let mut counts: HashMap<&[u8], isize> = HashMap::new();
    for line in a {
        *counts.entry(line).or_default() += 1;
    }
    b.iter()
        .filter(|line| match counts.get_mut(**line) {
            Some(c) if *c > 0 => {
                *c -= 1;
                true
            }
            _ => false,
        })
        .count()
}

#[cfg(all(test, unix))]
pub(super) mod tests;
