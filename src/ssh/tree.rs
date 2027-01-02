// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Sending a command node's checkout to the SSH host it is placed on, before
//! it runs there (#144, a node's `sync = "git"`): the host and this one share
//! no filesystem, and the node runs in its `cwd` on both, so its code must be
//! at the same path there.
//!
//! - The submitter ([`prepare`]) finds the git checkout that holds the
//!   node's `cwd`, refuses one whose tracked files hold uncommitted changes,
//!   and packs the commit it is at with `git archive --format=tar.gz`:
//!   tracked files only, no `.git`, no untracked or ignored files. The
//!   submitter judged the checkout Open by its own stores first; nothing
//!   else is sent.
//! - The host ([`serve_receive`], `blut node-exec --receive-tree PATH
//!   --commit SHA`, the archive on standard input) judges `PATH` by its own
//!   stores: it must be Open there as a place to write (in an open root),
//!   like the node's `cwd` is judged when the node comes. It then unpacks
//!   the archive with `tar` beside `PATH` and swaps it in, and writes the
//!   commit into `.<name>.blut-tree` beside it. It replaces only a tree it
//!   received before (that file names one); a directory it did not put
//!   there is refused. A tree already at the commit is kept and the archive
//!   is read and dropped. One receive (or prune) at a time on the host:
//!   an index-wide lock (`received-trees/.lock`) covers each whole. Each
//!   tree holds a random token (`.blut-tree-id`) that the marker names; a
//!   folder whose token does not match is never replaced or deleted.
//! - A tree is in use while a node runs in it ([`hold_for_node`]: a shared
//!   lock on `.<name>.blut-tree.use` for the node's life) and from the
//!   moment it is sent for a node until that node starts (a pin, in
//!   `.<name>.blut-tree.pins/`, which the node removes; one older than
//!   [`PIN_GRACE`] no longer counts). Another commit for a path in use is
//!   answered [`TreeResult::Busy`] and nothing is replaced: the submitter
//!   holds the node and sends again. A node whose tree is no longer at its
//!   commit when it starts is refused, never run in another tree.
//! - The marker names a commit only over a whole tree: it is rewritten to
//!   `unsettled` before a tree is swapped in or pruned, and names the new
//!   commit only once the tree is in place. A tree is never received inside
//!   or around another indexed tree.
//! - Every tree received is listed in the host's index
//!   (`<admission state dir>/received-trees/`), and each receive prunes
//!   ([`prune`]) by the host's own `[trees]` (`broker.toml`): a tree unused
//!   for `max_age` goes, then the least recently used go until all fit in
//!   `max_bytes`. A tree in use, and the one just received, are kept.
//!
//! The reply is one [`TreeReply`] line, after an empty line, like every
//! `node-exec` answer. A refusal names only reason codes.

use std::path::{Component, Path, PathBuf};
use std::process::Stdio;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use super::ServeConfig;
use super::protocol::write_line;

/// The most archive bytes a host reads.
const MAX_ARCHIVE_BYTES: u64 = 4 << 30;

/// A checkout to send: the path it has on both hosts, its commit and the
/// commit's tree as a gzipped tar.
#[derive(Clone)]
pub(crate) struct TreeShip {
    /// The checkout's top directory, here and there.
    pub path: PathBuf,
    /// The commit sent (hex).
    pub commit: String,
    /// `git archive --format=tar.gz <commit>`.
    pub archive: Vec<u8>,
    /// Every path of the commit, as it lies in the checkout here: what the
    /// archive holds. [`prepare`] proved each lies inside `path` (no
    /// submodule, no symlink out of it), so the judgement of `path` as a
    /// whole covers them ([`judge`]).
    pub files: Vec<PathBuf>,
    /// The judgement of the checkout by this host's stores, asked again
    /// right before each send; `None` until [`judge`]d, and a tree never
    /// judged is never sent.
    pub judged: Option<std::sync::Arc<crate::custody::gate::HostJudged>>,
}

impl std::fmt::Debug for TreeShip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeShip")
            .field("path", &self.path)
            .field("commit", &self.commit)
            .field("archive_bytes", &self.archive.len())
            .field("files", &self.files.len())
            .field(
                "judged",
                &self.judged.as_ref().map(|judged| judged.verdict()),
            )
            .finish()
    }
}

/// What a host answers a tree with.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TreeReply {
    /// Hex digest of the host's code identity.
    pub code_identity: String,
    /// The host's name.
    pub host: String,
    /// What it did.
    #[serde(flatten)]
    pub result: TreeResult,
    /// The pin that keeps the tree for the node it was sent for, which the
    /// node names when it starts ([`TreeUse::pin`]); `None` unless the tree
    /// is in place.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<String>,
}

/// The tree a node runs in, as its request names it: the path, the commit it
/// was sent at and the pin the host answered with. The host runs the node
/// only while the tree there is still at that commit, and keeps it there
/// while the node runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TreeUse {
    /// The checkout's top directory.
    pub path: String,
    /// The commit sent (hex).
    pub commit: String,
    /// The pin the host answered with, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<String>,
}

/// What a host did with a tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tree", rename_all = "snake_case")]
pub(crate) enum TreeResult {
    /// It held that commit at that path already.
    Present,
    /// It unpacked the archive (`bytes` read) there.
    Received {
        /// Archive bytes read.
        bytes: u64,
    },
    /// Another commit is in use at that path (a node runs in it, or was
    /// sent it and has not started): nothing was replaced. Send again later.
    Busy {
        /// Why.
        message: String,
    },
    /// It refused, saying why.
    Refused {
        /// Why.
        message: String,
    },
}

/// A git command in `dir`, its standard output; the git environment of this
/// process (a hook's `GIT_DIR`) is not passed on.
fn git(dir: &Path, args: &[&str]) -> Result<Vec<u8>, String> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_COMMON_DIR")
        .stdin(Stdio::null())
        .output()
        .map_err(|e| format!("run git: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "git {} in {}: {}",
            args.first().copied().unwrap_or_default(),
            dir.display(),
            stderr.trim()
        ));
    }
    Ok(out.stdout)
}

/// [`git`] with `input` on its standard input.
fn git_with_input(dir: &Path, args: &[&str], input: &[u8]) -> Result<Vec<u8>, String> {
    use std::io::Write as _;
    let mut child = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_COMMON_DIR")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("run git: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("git has no input")?;
    let input = input.to_vec();
    let writer = std::thread::spawn(move || stdin.write_all(&input));
    let out = child
        .wait_with_output()
        .map_err(|e| format!("wait for git: {e}"))?;
    let _ = writer.join();
    if !out.status.success() {
        return Err(format!(
            "git {} in {}: {}",
            args.first().copied().unwrap_or_default(),
            dir.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

fn git_line(dir: &Path, args: &[&str]) -> Result<String, String> {
    git(dir, args).map(|out| String::from_utf8_lossy(&out).trim().to_string())
}

/// The checkout that holds `cwd`, packed at its commit, with the paths the
/// archive holds as they lie here (to [`judge`]). What is sent is what the
/// files here hold, so it refuses, failing closed:
/// - a `cwd` in no git checkout;
/// - an index entry git does not compare with the file (skip-worktree,
///   assume-unchanged) or that is not plainly cached (`git ls-files -v`);
/// - tracked files that hold uncommitted changes, or are missing;
/// - a submodule, and a symlink whose target leaves the checkout;
/// - a path whose `export-subst` or `export-ignore` attribute is set, which
///   `git archive` would rewrite or leave out.
///
/// Blocking.
pub(crate) fn prepare(cwd: &Path) -> Result<TreeShip, String> {
    let top = git_line(cwd, &["rev-parse", "--show-toplevel"])
        .map_err(|e| format!("sync = \"git\" needs its cwd in a git checkout: {e}"))?;
    let path = PathBuf::from(&top);
    let refuse = |why: String| {
        Err(format!(
            "sync = \"git\" sends the commit {} is at only when it is what the files there \
             hold: {why}",
            path.display()
        ))
    };
    let index = git(&path, &["ls-files", "-v", "-z"])?;
    for entry in index.split(|b| *b == 0).filter(|e| !e.is_empty()) {
        if !entry.starts_with(b"H ") {
            return refuse(format!(
                "{} is not plainly tracked (skip-worktree, assume-unchanged or unmerged)",
                String::from_utf8_lossy(entry.get(2..).unwrap_or_default())
            ));
        }
    }
    let changed = git(&path, &["status", "--porcelain", "--untracked-files=no"])?;
    if !changed.trim_ascii().is_empty() {
        return Err(format!(
            "sync = \"git\" sends the commit {} is at, and its tracked files hold uncommitted \
             changes; commit them first",
            path.display()
        ));
    }
    let commit = git_line(&path, &["rev-parse", "--verify", "HEAD^{commit}"])?;
    let listed = git(&path, &["ls-tree", "-r", "-z", "--full-tree", &commit])?;
    let mut names = Vec::new();
    for entry in listed.split(|b| *b == 0).filter(|e| !e.is_empty()) {
        let text = String::from_utf8(entry.to_vec())
            .map_err(|_| "a path in the commit is not UTF-8".to_string())?;
        let (meta, name) = text
            .split_once('\t')
            .ok_or_else(|| format!("git ls-tree: {text}"))?;
        let mut meta = meta.split(' ');
        let (mode, object) = (
            meta.next().unwrap_or_default(),
            meta.nth(1).unwrap_or_default(),
        );
        match mode {
            "100644" | "100755" => {}
            "120000" => {
                let target = git_line(&path, &["cat-file", "blob", object])?;
                if !inside(Path::new(name), &target) {
                    return refuse(format!("the symlink {name} points out of it ({target})"));
                }
            }
            "160000" => return refuse(format!("{name} is a submodule")),
            other => return refuse(format!("{name} has mode {other}")),
        }
        names.push(name.to_string());
    }
    let mut input = Vec::new();
    for name in &names {
        input.extend_from_slice(name.as_bytes());
        input.push(0);
    }
    let attrs = git_with_input(
        &path,
        &[
            "check-attr",
            "-z",
            "--stdin",
            "export-subst",
            "export-ignore",
        ],
        &input,
    )?;
    let fields: Vec<&[u8]> = attrs.split(|b| *b == 0).collect();
    for triple in fields.chunks(3) {
        if let [name, attr, value] = triple
            && !matches!(*value, b"unspecified" | b"unset")
        {
            return refuse(format!(
                "{} has {} set, which git archive would apply",
                String::from_utf8_lossy(name),
                String::from_utf8_lossy(attr)
            ));
        }
    }
    let archive = git(&path, &["archive", "--format=tar.gz", &commit])?;
    let files = names.iter().map(|name| path.join(name)).collect();
    Ok(TreeShip {
        path,
        commit,
        archive,
        files,
        judged: None,
    })
}

/// Whether the symlink `link` (a path in the checkout) pointing at `target`
/// stays in the checkout: a relative target that never climbs above its
/// root.
fn inside(link: &Path, target: &str) -> bool {
    if target.is_empty() || target.starts_with('/') {
        return false;
    }
    let mut depth = link.components().count().saturating_sub(1);
    for name in target.split('/') {
        match name {
            "" | "." => {}
            ".." => match depth.checked_sub(1) {
                Some(up) => depth = up,
                None => return false,
            },
            _ => depth += 1,
        }
    }
    true
}

/// Judge `tree` by this host's stores (`judge`): its checkout, a read of
/// the whole directory. That read is withheld for a record the stores
/// withhold at or inside it, for a job directory inside or around it that
/// is not Open, and for a symlink inside it to what is not Open
/// (docs/EXPORT_BOUNDARY.md §3.4), so it covers every path of the commit,
/// all of which [`prepare`] proved lie inside it. Each path is not judged
/// as a read of its own: that would read each JSON, YAML or TOML file as a
/// config the command reads and judge what its text names, which is not
/// what sending the file does. Keeps the judgement in `tree`, which
/// [`RemoteExecutor::ship_tree`] asks again right before each send; the
/// verdict now.
///
/// [`RemoteExecutor::ship_tree`]: crate::framework::remote_exec::RemoteExecutor::ship_tree
pub(crate) fn judge(
    tree: &mut TreeShip,
    judge: std::sync::Arc<dyn crate::custody::gate::LaunchJudge>,
    tenant: &crate::tenant::Tenant,
    scope: &crate::custody::JobScope,
) -> crate::custody::Verdict {
    let value = serde_json::json!({ "checkout": tree.path.display().to_string() });
    let judged = std::sync::Arc::new(crate::custody::gate::HostJudged::launch_option(
        judge, &value, tenant, scope,
    ));
    let verdict = judged.verdict();
    tree.judged = Some(judged);
    verdict
}

/// Serve `node-exec --receive-tree PATH --commit COMMIT`: read the archive
/// from `reader`, answer one [`TreeReply`] line on `writer`.
pub(crate) async fn serve_receive<R, W>(
    path: &str,
    commit: &str,
    reader: R,
    writer: W,
    cfg: &ServeConfig,
) -> Result<()>
where
    R: AsyncRead + Unpin + Send,
    W: AsyncWrite + Unpin + Send,
{
    let mut writer = writer;
    writer.write_all(b"\n").await?;
    let (result, pin) = match receive(path, commit, reader, cfg).await {
        Ok(done) => done,
        Err(message) => (TreeResult::Refused { message }, None),
    };
    match &result {
        TreeResult::Refused { message } => {
            tracing::warn!("node-exec --receive-tree {path}: {message}");
        }
        TreeResult::Busy { message } => {
            tracing::info!("node-exec --receive-tree {path}: {message}");
        }
        _ => {}
    }
    let reply = TreeReply {
        code_identity: cfg.code_identity.clone(),
        host: cfg.host.clone(),
        result,
        pin,
    };
    write_line(&mut writer, &reply).await?;
    writer.flush().await?;
    Ok(())
}

/// `text` as a plain absolute path: no `.`, `..` or empty name, not `/`.
fn plain_path(text: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(text);
    let mut names = text.split('/');
    let plain = names.next() == Some("")
        && text.len() > 1
        && names.all(|name| !name.is_empty() && name != "." && name != "..")
        && path
            .components()
            .all(|c| matches!(c, Component::RootDir | Component::Normal(_)));
    if plain {
        Ok(path)
    } else {
        Err(format!("{text} is not a plain absolute path"))
    }
}

/// `path` (plain) as this host finds it: its deepest existing ancestor
/// resolved (symlinks followed), the rest appended. Every check and file
/// operation on a received tree uses it, so two spellings of one folder
/// are one tree. Refuses a name of the files kept beside a tree
/// (`.<name>.blut-tree*`) anywhere in it.
pub(crate) fn resolve(path: &Path) -> Result<PathBuf, String> {
    for name in path.iter().filter_map(|name| name.to_str()) {
        if name.starts_with('.') && name.contains(".blut-tree") {
            return Err(format!(
                "{} names {name}, which is kept beside a received tree",
                path.display()
            ));
        }
    }
    let mut existing = path.to_path_buf();
    let mut rest = Vec::new();
    while std::fs::symlink_metadata(&existing).is_err() {
        let Some(name) = existing.file_name().map(|n| n.to_os_string()) else {
            break;
        };
        rest.push(name);
        if !existing.pop() {
            break;
        }
    }
    let mut resolved = existing
        .canonicalize()
        .map_err(|e| format!("resolve {}: {e}", existing.display()))?;
    for name in rest.into_iter().rev() {
        resolved.push(name);
    }
    for name in resolved.iter().filter_map(|name| name.to_str()) {
        if name.starts_with('.') && name.contains(".blut-tree") {
            return Err(format!(
                "{} resolves into {name}, which is kept beside a received tree",
                path.display()
            ));
        }
    }
    Ok(resolved)
}

/// The file in every tree this host installs that holds its token: proof
/// the directory at a path is the one this host put there (an inode number
/// can be reused; a random token is not).
const TOKEN_FILE: &str = ".blut-tree-id";

/// The token in the directory at `dir` (not a symlink), if it has one.
fn token_of(dir: &Path) -> Option<String> {
    std::fs::symlink_metadata(dir).ok().filter(|m| m.is_dir())?;
    std::fs::read_to_string(dir.join(TOKEN_FILE))
        .ok()
        .map(|text| text.trim().to_string())
        .filter(|token| !token.is_empty())
}

/// Remove the tree at `dir`, its [`TOKEN_FILE`] last: everything else, then
/// the token, then the directory. A removal that stops part way (an entry
/// it cannot remove) leaves the token, so what is left is still a tree this
/// host made, and the next prune or receive removes the rest. Removed in
/// readdir order, the token could go before the entry that stops it.
fn remove_tree_dir(dir: &Path) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_name() == TOKEN_FILE {
            continue;
        }
        if entry.file_type()?.is_dir() {
            std::fs::remove_dir_all(entry.path())?;
        } else {
            std::fs::remove_file(entry.path())?;
        }
    }
    if let Err(e) = std::fs::remove_file(dir.join(TOKEN_FILE))
        && e.kind() != std::io::ErrorKind::NotFound
    {
        return Err(e);
    }
    std::fs::remove_dir(dir)
}

/// The reason codes of `verdict`, as words.
fn codes(verdict: &crate::custody::Verdict) -> String {
    verdict
        .reasons()
        .iter()
        .filter_map(|reason| {
            serde_json::to_value(reason.code)
                .ok()
                .and_then(|code| code.as_str().map(str::to_string))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// How long a pin keeps a tree for the node it was sent for, if that node
/// never starts: long enough for the node's request to follow over ssh.
pub(crate) const PIN_GRACE: std::time::Duration = std::time::Duration::from_secs(300);

/// The files a received tree at `path` keeps beside it.
#[derive(Debug, Clone)]
struct Beside {
    path: PathBuf,
    /// `.<name>.blut-tree`: the commit the tree is at.
    marker: PathBuf,
    /// `.<name>.blut-tree.use`: shared by every node running in the tree;
    /// its modification time is when it was last used.
    usage: PathBuf,
    /// `.<name>.blut-tree.pins/`: one file per node it was sent for that
    /// has not started yet.
    pins: PathBuf,
    staging: PathBuf,
    old: PathBuf,
}

impl Beside {
    fn of(path: &Path) -> Result<Self, String> {
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| format!("{} has no name", path.display()))?;
        let parent = path.parent().unwrap_or(Path::new("/"));
        let at = |suffix: &str| parent.join(format!(".{name}.blut-tree{suffix}"));
        Ok(Self {
            path: path.to_path_buf(),
            marker: at(""),
            usage: at(".use"),
            pins: at(".pins"),
            staging: at(".new"),
            old: at(".old"),
        })
    }

    /// Mark the tree as no tree at any commit before it is changed: the
    /// marker names [`UNSETTLED`] and the tokens of the trees this host
    /// put or is putting there, durably, so a stop part way through a swap
    /// or a removal never leaves a marker naming a commit over a partial
    /// tree. A tree so marked is never run in; the next receive or prune
    /// replaces or removes what there is ours.
    fn unsettle(&self, tokens: &[String]) -> Result<(), String> {
        self.write_marker(&format!("{UNSETTLED} {}", tokens.join(" ")))
    }

    /// The marker names `commit`, of the tree with `token`.
    fn settle(&self, commit: &str, token: &str) -> Result<(), String> {
        self.write_marker(&format!("{commit} {token}"))
    }

    fn write_marker(&self, text: &str) -> Result<(), String> {
        crate::framework::cache::write_atomic(&self.marker, format!("{text}\n").as_bytes())
            .and_then(|()| sync_dir(self.marker.parent().unwrap_or(Path::new("/"))))
            .map_err(|e| format!("write {}: {e}", self.marker.display()))
    }

    /// The marker: the commit (`None` while unsettled) and the tokens it
    /// names; `None` when there is none.
    fn marker(&self) -> Option<(Option<String>, Vec<String>)> {
        let text = std::fs::read_to_string(&self.marker).ok()?;
        let mut words = text.split_whitespace().map(str::to_string);
        let first = words.next()?;
        let commit = (first != UNSETTLED).then_some(first);
        Some((commit, words.collect()))
    }

    /// The commit the tree is at, when the marker names one.
    fn held(&self) -> Option<String> {
        self.marker().and_then(|(commit, _)| commit)
    }

    /// Whether the marker is unsettled.
    fn unsettled(&self) -> bool {
        self.marker().is_some_and(|(commit, _)| commit.is_none())
    }

    /// Whether the directory at the path is one this host put there: its
    /// token is one the marker names.
    fn ours(&self) -> bool {
        match (token_of(&self.path), self.marker()) {
            (Some(token), Some((_, tokens))) => tokens.contains(&token),
            _ => false,
        }
    }

    /// Remove the `.new` and `.old` leftovers of an install: only a
    /// directory that carries a token (one this host made); anything else
    /// under those names is refused.
    fn remove_leftovers(&self) -> Result<(), String> {
        for leftover in [&self.staging, &self.old] {
            if std::fs::symlink_metadata(leftover).is_err() {
                continue;
            }
            if token_of(leftover).is_none() {
                return Err(format!(
                    "{} is not a tree this host made; it is left alone",
                    leftover.display()
                ));
            }
            remove_tree_dir(leftover).map_err(|e| format!("remove {}: {e}", leftover.display()))?;
        }
        Ok(())
    }

    fn open(path: &Path) -> std::io::Result<std::fs::File> {
        std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
    }

    /// Mark the tree used now.
    fn touch(&self) {
        if let Ok(file) = Self::open(&self.usage) {
            let _ = file.set_modified(std::time::SystemTime::now());
        }
    }

    /// When the tree was last used: its `.use` file's time, else its
    /// marker's.
    fn used(&self) -> std::time::SystemTime {
        [&self.usage, &self.marker]
            .iter()
            .find_map(|file| std::fs::metadata(file).and_then(|m| m.modified()).ok())
            .unwrap_or(std::time::UNIX_EPOCH)
    }

    /// Add a pin for one node; its name.
    fn pin(&self) -> Option<String> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let name = format!("{nanos:x}-{:x}-{seq:x}", std::process::id());
        std::fs::create_dir_all(&self.pins).ok()?;
        std::fs::write(self.pins.join(&name), b"").ok()?;
        Some(name)
    }

    /// How many pins are younger than [`PIN_GRACE`]; older ones are
    /// removed.
    fn fresh_pins(&self, now: std::time::SystemTime) -> usize {
        let Ok(entries) = std::fs::read_dir(&self.pins) else {
            return 0;
        };
        let mut fresh = 0;
        for entry in entries.flatten() {
            let made = entry.metadata().and_then(|m| m.modified()).ok();
            match made.and_then(|made| now.duration_since(made).ok()) {
                Some(age) if age > PIN_GRACE => {
                    let _ = std::fs::remove_file(entry.path());
                }
                // Made now or in the future (a clock step): fresh.
                _ => fresh += 1,
            }
        }
        fresh
    }

    /// Why the tree is in use now, if it is, while `usage` is held
    /// exclusively by the caller (so no node runs in it).
    fn pinned(&self, now: std::time::SystemTime) -> Option<String> {
        match self.fresh_pins(now) {
            0 => None,
            n => Some(format!(
                "{} was sent to {n} node(s) that have not started there yet",
                self.path.display()
            )),
        }
    }
}

/// What a marker names while its tree is being swapped or removed: never a
/// commit id (those are hex).
const UNSETTLED: &str = "unsettled";

/// Make the renames and the marker in `dir` durable.
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

/// The indexed tree that lies inside `path` or holds it, other than
/// `path` itself: a tree is never received there, since pruning or
/// replacing one would remove the other under its nodes.
fn nested_tree(index: &Path, path: &Path) -> Option<PathBuf> {
    std::fs::read_dir(index)
        .ok()?
        .flatten()
        .filter_map(|entry| std::fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<TreeRecord>(&bytes).ok())
        .map(|record| record.path)
        .find(|other| other != path && (other.starts_with(path) || path.starts_with(other)))
}

/// The index-wide lock: held for a whole receive (nesting check, unpack,
/// swap, record) and a whole prune.
fn lock_index(index: &Path) -> std::io::Result<crate::fslock::Guard> {
    std::fs::create_dir_all(index)?;
    crate::fslock::lock_path(&index.join(".lock"))
}

/// The record of one received tree in the host's index.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct TreeRecord {
    path: PathBuf,
    commit: String,
}

/// The index file of the tree at `path`.
fn record_path(index: &Path, path: &Path) -> PathBuf {
    use sha2::Digest as _;
    let digest = sha2::Sha256::digest(path.as_os_str().as_encoded_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    index.join(format!("{hex}.json"))
}

fn write_record(index: &Path, path: &Path, commit: &str) -> Result<(), String> {
    let record = TreeRecord {
        path: path.to_path_buf(),
        commit: commit.to_string(),
    };
    let file = record_path(index, path);
    let text = serde_json::to_vec(&record).map_err(|e| format!("index {}: {e}", path.display()))?;
    crate::framework::cache::write_atomic(&file, &text)
        .map_err(|e| format!("write {}: {e}", file.display()))
}

/// The bytes of the files under `dir`, symlinks not followed.
fn dir_bytes(dir: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.is_dir() {
                stack.push(entry.path());
            } else {
                total += meta.len();
            }
        }
    }
    total
}

/// What [`prune`] did.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Pruned {
    /// The trees removed.
    pub removed: Vec<PathBuf>,
    /// The trees that would have gone but are in use.
    pub in_use: Vec<PathBuf>,
    /// Paths dropped from the index without touching what is there: it is
    /// not a tree this host put there (its token does not match).
    pub not_ours: Vec<PathBuf>,
}

/// [`prune_locked`] under the index lock (tests; a receive prunes with the
/// lock it holds). Blocking. The tests that prune receive a tree first, so
/// they are Unix-only.
#[cfg(all(test, unix))]
pub(crate) fn prune(
    index: &Path,
    policy: &crate::config::broker::trees::TreesConfig,
    keep: Option<&Path>,
    now: std::time::SystemTime,
) -> Pruned {
    match lock_index(index) {
        Ok(_lock) => prune_locked(index, policy, keep, now),
        Err(_) => Pruned::default(),
    }
}

/// Prune the trees in `index` by `policy`, keeping `keep` (the tree being
/// received), with the index lock held: first every tree unused for longer
/// than `max_age`, then the least recently used until all trees together
/// hold at most `max_bytes`; an unsettled path (a stop part way) always. A
/// tree in use (a node runs in it, a fresh pin) is kept. A record whose
/// path has no marker, or a marker naming another commit, is dropped.
fn prune_locked(
    index: &Path,
    policy: &crate::config::broker::trees::TreesConfig,
    keep: Option<&Path>,
    now: std::time::SystemTime,
) -> Pruned {
    let mut pruned = Pruned::default();
    let Ok(entries) = std::fs::read_dir(index) else {
        return pruned;
    };
    let mut total = 0u64;
    let mut candidates = Vec::new();
    for entry in entries.flatten() {
        let file = entry.path();
        if file.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let record = std::fs::read(&file)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<TreeRecord>(&bytes).ok());
        let Some(record) = record else {
            let _ = std::fs::remove_file(&file);
            continue;
        };
        let Ok(beside) = Beside::of(&record.path) else {
            let _ = std::fs::remove_file(&file);
            continue;
        };
        let unsettled = beside.unsettled();
        if !unsettled && beside.held().as_deref() != Some(record.commit.as_str()) {
            let _ = std::fs::remove_file(&file);
            continue;
        }
        if !unsettled && std::fs::symlink_metadata(&record.path).is_err() {
            // Its tree was deleted by hand: the marker and record go too.
            let _ = std::fs::remove_file(&beside.marker);
            let _ = std::fs::remove_file(&file);
            continue;
        }
        let bytes = dir_bytes(&record.path);
        total = total.saturating_add(bytes);
        if keep == Some(record.path.as_path()) {
            continue;
        }
        candidates.push((beside.used(), bytes, unsettled, beside, record, file));
    }
    candidates.sort_by_key(|(used, ..)| *used);
    let max_age = policy.max_age.get();
    for (used, bytes, unsettled, beside, record, file) in candidates {
        let expired = now.duration_since(used).is_ok_and(|age| age > max_age);
        if !unsettled && !expired && total <= policy.max_bytes {
            continue;
        }
        match remove_tree(&beside, now) {
            Removal::Removed => {
                let _ = std::fs::remove_file(&file);
                total = total.saturating_sub(bytes);
                pruned.removed.push(record.path);
            }
            Removal::NotOurs => {
                let _ = std::fs::remove_file(&file);
                pruned.not_ours.push(record.path);
            }
            Removal::InUse => pruned.in_use.push(record.path),
        }
    }
    pruned
}

/// What [`remove_tree`] did.
enum Removal {
    Removed,
    InUse,
    NotOurs,
}

/// Remove the tree `beside` describes (the index lock held) unless it is in
/// use. Only a directory whose token the marker names is deleted; anything
/// else at the path stays, and only token-bearing `.new`/`.old` leftovers
/// and the marker go. Its `.use` file stays (empty): a node waiting on it
/// must not find a second file in its place.
fn remove_tree(beside: &Beside, now: std::time::SystemTime) -> Removal {
    let Ok(Some(_usage)) = Beside::open(&beside.usage).and_then(crate::fslock::try_lock_exclusive)
    else {
        return Removal::InUse;
    };
    if beside.pinned(now).is_some() {
        return Removal::InUse;
    }
    let ours = beside.ours();
    if ours {
        // The marker stops naming the commit first; then the tree goes.
        let token = token_of(&beside.path).unwrap_or_default();
        if beside.unsettle(&[token]).is_err() || remove_tree_dir(&beside.path).is_err() {
            return Removal::InUse;
        }
    }
    if beside.remove_leftovers().is_err() {
        return Removal::InUse;
    }
    let _ = std::fs::remove_file(&beside.marker);
    let _ = std::fs::remove_dir_all(&beside.pins);
    let gone = std::fs::symlink_metadata(&beside.path).is_err();
    if ours || gone {
        Removal::Removed
    } else {
        Removal::NotOurs
    }
}

/// Prune with the index lock held, logging what went.
fn prune_logged(cfg: &ServeConfig, keep: Option<&Path>) {
    let policy = cfg
        .broker
        .as_ref()
        .map(|broker| broker.trees)
        .unwrap_or_default();
    let pruned = prune_locked(&cfg.tree_index, &policy, keep, std::time::SystemTime::now());
    for path in &pruned.removed {
        tracing::info!("node-exec --receive-tree: pruned {}", path.display());
    }
    for path in &pruned.in_use {
        tracing::info!(
            "node-exec --receive-tree: {} is past [trees] but in use; kept",
            path.display()
        );
    }
    for path in &pruned.not_ours {
        tracing::warn!(
            "node-exec --receive-tree: {} holds a folder this host did not put there; \
             dropped from the index and left alone",
            path.display()
        );
    }
}

/// A node's hold on the tree it runs in ([`hold_for_node`]): while it
/// lives, the tree is not replaced or pruned.
pub(crate) struct TreeHold {
    _usage: crate::fslock::Guard,
}

impl std::fmt::Debug for TreeHold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TreeHold")
    }
}

/// Hold the tree a node is about to run in: a shared lock on its `.use`
/// file, taken before the commit there is read, so no receive replaces it
/// while the node runs. The node's pin is removed (the hold takes its
/// place) and the tree is marked used now. Refused when no tree this host
/// received is at `tree.commit` there: the node is never run in another
/// tree. Blocking (waits out a receive swapping the tree).
pub(crate) fn hold_for_node(tree: &TreeUse, host: &str) -> Result<TreeHold, String> {
    let path = resolve(&plain_path(&tree.path)?)?;
    let beside = Beside::of(&path)?;
    let usage = Beside::open(&beside.usage)
        .and_then(crate::fslock::lock_shared)
        .map_err(|e| format!("hold the checkout {}: {e}", path.display()))?;
    if let Some(pin) = &tree.pin
        && !pin.contains('/')
        && !pin.starts_with('.')
    {
        let _ = std::fs::remove_file(beside.pins.join(pin));
    }
    let at_commit = beside.held().as_deref() == Some(tree.commit.as_str()) && beside.ours();
    if !at_commit {
        return Err(format!(
            "the checkout {} on {host} is no longer at commit {}, which the node was sent \
             with (it was replaced or pruned before the node started); send it again",
            path.display(),
            tree.commit
        ));
    }
    beside.touch();
    Ok(TreeHold { _usage: usage })
}

/// Receive the tree; what was done and the node's pin, or why not.
async fn receive<R>(
    path: &str,
    commit: &str,
    mut reader: R,
    cfg: &ServeConfig,
) -> Result<(TreeResult, Option<String>), String>
where
    R: AsyncRead + Unpin + Send,
{
    let asked = plain_path(path)?;
    let path = resolve(&asked)?;
    if !(commit.len() == 40 || commit.len() == 64) || !commit.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(format!("{commit} is not a commit id"));
    }
    let beside = Beside::of(&path)?;
    let parent = path.parent().unwrap_or(Path::new("/")).to_path_buf();

    // Only where this host's stores say it may be written: the tree and
    // the file naming its commit (an open root holds both).
    let judged = {
        let judge = cfg.judge.clone();
        let values = serde_json::json!([
            asked.display().to_string(),
            path.display().to_string(),
            beside.marker.display().to_string()
        ]);
        let scope = crate::custody::JobScope {
            job_id: "node-exec-tree".into(),
            job_dir: cfg.jobs_root.join("node-exec-tree"),
        };
        tokio::task::spawn_blocking(move || {
            crate::custody::gate::HostJudged::launch_option(
                judge,
                &values,
                &crate::tenant::Tenant::default(),
                &scope,
            )
            .verdict()
        })
        .await
        .map_err(|e| format!("judge {}: {e}", path.display()))?
    };
    if judged != crate::custody::Verdict::Open {
        return Err(format!(
            "{} is not Open by {}'s own stores as a place to write ({}); a tree goes only into \
             an open root there (blut export open-root list)",
            path.display(),
            cfg.host,
            codes(&judged)
        ));
    }

    // One receive (and prune) at a time on this host, from the nesting
    // check to the record: receives are seconds and rare.
    let _index = {
        let index = cfg.tree_index.clone();
        tokio::task::spawn_blocking(move || lock_index(&index))
            .await
            .map_err(|e| format!("lock {}: {e}", cfg.tree_index.display()))?
            .map_err(|e| format!("lock {}: {e}", cfg.tree_index.display()))?
    };
    if let Some(other) = nested_tree(&cfg.tree_index, &path) {
        return Err(format!(
            "{} lies inside or around {}, a tree this host received; a tree is never \
             received inside another",
            path.display(),
            other.display()
        ));
    }
    std::fs::create_dir_all(&parent).map_err(|e| format!("create {}: {e}", parent.display()))?;

    let exists = std::fs::symlink_metadata(&path).is_ok();
    let ours = beside.ours();
    if exists && ours && beside.held().as_deref() == Some(commit) {
        let pin = beside.pin();
        beside.touch();
        write_record(&cfg.tree_index, &path, commit)?;
        prune_logged(cfg, Some(&path));
        drop(_index);
        let mut sink = tokio::io::sink();
        let _ = tokio::io::copy(&mut (&mut reader).take(MAX_ARCHIVE_BYTES), &mut sink).await;
        return Ok((TreeResult::Present, pin));
    }
    if exists && !ours {
        return Err(format!(
            "{} exists and holds no tree this host received; it is left alone",
            path.display()
        ));
    }
    // Installing a tree: only while no node runs in what is there or was
    // just sent it. Taken on every install, so no node starts in the path
    // while it changes.
    let usage = {
        let usage = Beside::open(&beside.usage)
            .and_then(crate::fslock::try_lock_exclusive)
            .map_err(|e| format!("lock {}: {e}", beside.usage.display()))?;
        let Some(usage) = usage else {
            return Ok((
                TreeResult::Busy {
                    message: format!(
                        "a node runs in {} at another commit; it is kept until that node ends",
                        path.display()
                    ),
                },
                None,
            ));
        };
        if let Some(why) = beside.pinned(std::time::SystemTime::now()) {
            return Ok((
                TreeResult::Busy {
                    message: format!("{why}; it is kept at its commit until they do"),
                },
                None,
            ));
        }
        usage
    };
    // Room first: what [trees] lets go goes before the new tree comes.
    prune_logged(cfg, Some(&path));

    beside.remove_leftovers()?;
    let token = uuid::Uuid::new_v4().simple().to_string();
    std::fs::create_dir(&beside.staging)
        .map_err(|e| format!("create {}: {e}", beside.staging.display()))?;
    let unpacked = match std::fs::write(beside.staging.join(TOKEN_FILE), format!("{token}\n")) {
        Ok(()) => unpack(&mut reader, &beside.staging).await,
        Err(e) => Err(format!("write {TOKEN_FILE}: {e}")),
    };
    let unpacked = unpacked.and_then(|bytes| {
        if token_of(&beside.staging).as_deref() == Some(token.as_str()) {
            Ok(bytes)
        } else {
            Err(format!(
                "the commit holds {TOKEN_FILE}, which this host keeps in each tree"
            ))
        }
    });
    let bytes = match unpacked {
        Ok(bytes) => bytes,
        Err(error) => {
            let _ = remove_tree_dir(&beside.staging);
            return Err(error);
        }
    };
    // Indexed first, so a prune finds the path if this stops part way; the
    // marker stops naming the old commit (durably) before the swap, and
    // names the new one only once the tree is whole in place.
    let mut tokens: Vec<String> = token_of(&path).into_iter().collect();
    tokens.push(token.clone());
    if let Err(error) =
        write_record(&cfg.tree_index, &path, commit).and_then(|()| beside.unsettle(&tokens))
    {
        let _ = remove_tree_dir(&beside.staging);
        return Err(error);
    }
    install(&beside, exists)?;
    beside.settle(commit, &token)?;
    let pin = beside.pin();
    beside.touch();
    drop(usage);
    prune_logged(cfg, Some(&path));
    Ok((TreeResult::Received { bytes }, pin))
}

/// Swap the unpacked tree in at its path (the marker already unsettled).
/// A test seam stops it part way ([`STOP_INSTALL`]).
fn install(beside: &Beside, exists: bool) -> Result<(), String> {
    if exists {
        std::fs::rename(&beside.path, &beside.old)
            .map_err(|e| format!("move the old tree aside: {e}"))?;
    }
    #[cfg(test)]
    if STOP_INSTALL.with(|stop| stop.get()) {
        return Err("stopped part way (test)".into());
    }
    std::fs::rename(&beside.staging, &beside.path)
        .map_err(|e| format!("put the tree in place: {e}"))?;
    if exists {
        let _ = remove_tree_dir(&beside.old);
    }
    sync_dir(beside.path.parent().unwrap_or(Path::new("/")))
        .map_err(|e| format!("sync {}: {e}", beside.path.display()))
}

#[cfg(test)]
thread_local! {
    /// Stop [`install`] after moving the old tree aside: a crash there.
    static STOP_INSTALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Unpack the gzipped tar on `reader` into `dir` with `tar`; the bytes read.
async fn unpack<R>(reader: &mut R, dir: &Path) -> Result<u64, String>
where
    R: AsyncRead + Unpin + Send,
{
    let mut child = tokio::process::Command::new("tar")
        .args(["-xzf", "-", "--no-same-owner", "-C"])
        .arg(dir)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("run tar: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("tar has no input")?;
    let copied = tokio::io::copy(&mut reader.take(MAX_ARCHIVE_BYTES), &mut stdin).await;
    drop(stdin);
    let out = child
        .wait_with_output()
        .await
        .map_err(|e| format!("wait for tar: {e}"))?;
    let bytes = copied.map_err(|e| format!("read the archive: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail: String = stderr.trim().chars().rev().take(400).collect();
        return Err(format!(
            "tar could not unpack the archive: {}",
            tail.chars().rev().collect::<String>()
        ));
    }
    if bytes == 0 {
        return Err("no archive came".to_string());
    }
    Ok(bytes)
}

#[cfg(test)]
// Every test that receives a tree is Unix-only: a tree is received only at
// a plain `/` path (`plain_path`), and no Windows directory is one.
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::sync::Arc;

    /// Everything in the checkout at `dir`, committed.
    fn commit_all(dir: &Path, message: &str) {
        git(dir, &["add", "-A"]).unwrap();
        commit_index(dir, message);
    }

    /// The index of the checkout at `dir`, committed as it is.
    fn commit_index(dir: &Path, message: &str) {
        git(
            dir,
            &[
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.org",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null",
                "commit",
                "-q",
                "-m",
                message,
            ],
        )
        .unwrap();
    }

    fn checkout(dir: &Path) -> PathBuf {
        std::fs::create_dir_all(dir.join("src")).unwrap();
        git(dir, &["init", "-q"]).unwrap();
        std::fs::write(dir.join("src/lib.rs"), "fn a() {}\n").unwrap();
        std::fs::write(dir.join(".gitignore"), "target/\n").unwrap();
        commit_all(dir, "one");
        dir.canonicalize().unwrap()
    }

    #[cfg(unix)]
    fn cfg(td: &Path, judge: Arc<crate::custody::gate::testing::RuleJudge>) -> ServeConfig {
        ServeConfig {
            admission: None,
            broker: None,
            jobs_root: td.join("remote-jobs"),
            host: "tree-host".into(),
            code_identity: "id".into(),
            judge,
            tree_index: td.join("received-trees"),
        }
    }

    /// Send `tree` to `path` under `cfg`: the host's reply.
    #[cfg(unix)]
    async fn send(cfg: &ServeConfig, path: &Path, tree: &TreeShip) -> TreeReply {
        let mut out = Vec::new();
        serve_receive(
            path.to_str().unwrap(),
            &tree.commit,
            &tree.archive[..],
            &mut out,
            cfg,
        )
        .await
        .unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with('\n'), "{text:?}");
        super::super::protocol::parse(text.trim().as_bytes()).expect("a reply line")
    }

    /// The node `reply` sent `tree` to `dest` for starts: its hold.
    #[cfg(unix)]
    fn start(dest: &Path, tree: &TreeShip, reply: &TreeReply) -> Result<TreeHold, String> {
        hold_for_node(
            &TreeUse {
                path: dest.display().to_string(),
                commit: tree.commit.clone(),
                pin: reply.pin.clone(),
            },
            "tree-host",
        )
    }

    /// The file contents of `dest/src/lib.rs`.
    #[cfg(unix)]
    fn lib(dest: &Path) -> String {
        std::fs::read_to_string(dest.join("src/lib.rs")).unwrap()
    }

    /// Item 2 (2026-12-27): another commit sent to a path replaced the tree
    /// under a node still running there. Now a tree is kept at its commit
    /// while a node runs in it or was sent it and has not started (a pin):
    /// the host answers Busy and replaces nothing. A node whose tree moved
    /// is refused, never run in another tree. A pin older than PIN_GRACE no
    /// longer counts.
    #[cfg(unix)]
    #[tokio::test]
    async fn another_commit_waits_while_a_node_uses_the_tree() {
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let one = prepare(&src).unwrap();
        std::fs::write(src.join("src/lib.rs"), "fn b() {}\n").unwrap();
        commit_all(&src, "two");
        let two = prepare(&src).unwrap();
        let cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        let dest = td.path().join("there/work");

        // Sent for a node that has not started: kept.
        let sent = send(&cfg, &dest, &one).await;
        assert!(
            matches!(sent.result, TreeResult::Received { .. }),
            "{sent:?}"
        );
        assert!(sent.pin.is_some());
        let busy = send(&cfg, &dest, &two).await;
        assert!(
            matches!(&busy.result, TreeResult::Busy { message } if message.contains("not started")),
            "{busy:?}"
        );
        assert_eq!(busy.pin, None);
        assert_eq!(lib(&dest), "fn a() {}\n");

        // The node runs: still kept, and a node of the other commit is
        // refused.
        let hold = start(&dest, &one, &sent).unwrap();
        let busy = send(&cfg, &dest, &two).await;
        assert!(
            matches!(&busy.result, TreeResult::Busy { message } if message.contains("a node runs")),
            "{busy:?}"
        );
        assert_eq!(lib(&dest), "fn a() {}\n");
        let moved = start(&dest, &two, &busy).unwrap_err();
        assert!(moved.contains("no longer at commit"), "{moved}");

        // It ends: the other commit replaces it, and a node of the first
        // commit no longer starts there.
        drop(hold);
        let replaced = send(&cfg, &dest, &two).await;
        assert!(
            matches!(replaced.result, TreeResult::Received { .. }),
            "{replaced:?}"
        );
        assert_eq!(lib(&dest), "fn b() {}\n");
        let moved = start(&dest, &one, &sent).unwrap_err();
        assert!(moved.contains("no longer at commit"), "{moved}");

        // A pin past PIN_GRACE (its node never came) does not keep it.
        let pins = td.path().join("there/.work.blut-tree.pins");
        for pin in std::fs::read_dir(&pins).unwrap().flatten() {
            let file = std::fs::File::options()
                .write(true)
                .open(pin.path())
                .unwrap();
            file.set_modified(std::time::SystemTime::now() - PIN_GRACE * 2)
                .unwrap();
        }
        let back = send(&cfg, &dest, &one).await;
        assert!(
            matches!(back.result, TreeResult::Received { .. }),
            "{back:?}"
        );
        assert_eq!(lib(&dest), "fn a() {}\n");
    }

    /// Item 1 (2026-12-27): received trees were never pruned, and a host
    /// keeping them in RAM filled up. Each receive now prunes by the host's
    /// own `[trees]`: past `max_bytes` the least recently used go, never one
    /// in use, never the one just received, and never a directory the host
    /// did not receive.
    #[cfg(unix)]
    #[tokio::test]
    async fn receiving_prunes_by_the_hosts_trees_config() {
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let tree = prepare(&src).unwrap();
        let mut cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        cfg.broker = Some(crate::config::broker::BrokerConfig {
            trees: crate::config::broker::trees::TreesConfig::new().with_max_bytes(0),
            ..Default::default()
        });
        let there = td.path().join("there");
        let mine = there.join("mine");
        std::fs::create_dir_all(&mine).unwrap();
        std::fs::write(mine.join("keep.txt"), b"mine").unwrap();

        // a runs a node; b comes: a is in use and kept.
        let a = there.join("a");
        let sent = send(&cfg, &a, &tree).await;
        let hold = start(&a, &tree, &sent).unwrap();
        let b = there.join("b");
        let sent_b = send(&cfg, &b, &tree).await;
        assert!(matches!(sent_b.result, TreeResult::Received { .. }));
        drop(start(&b, &tree, &sent_b).unwrap());
        assert!(a.join("src/lib.rs").exists() && b.join("src/lib.rs").exists());

        // a's node ends; c comes: a and b go (least recently used first),
        // c stays though it alone is over max_bytes.
        drop(hold);
        let c = there.join("c");
        let sent_c = send(&cfg, &c, &tree).await;
        assert!(matches!(sent_c.result, TreeResult::Received { .. }));
        for gone in [&a, &b] {
            assert!(!gone.exists(), "{} was kept", gone.display());
            let marker = there.join(format!(
                ".{}.blut-tree",
                gone.file_name().unwrap().to_str().unwrap()
            ));
            assert!(!marker.exists());
        }
        assert!(c.join("src/lib.rs").exists());
        assert_eq!(std::fs::read(mine.join("keep.txt")).unwrap(), b"mine");
        // A pruned path is received again from scratch.
        let again = send(&cfg, &a, &tree).await;
        assert!(
            matches!(again.result, TreeResult::Received { .. }),
            "{again:?}"
        );
    }

    /// Review finding (2026-12-27): the marker named its commit while the
    /// tree under it was half swapped (install) or half deleted (prune). It
    /// now names no commit before either starts, so a stop part way leaves
    /// a tree no node runs in, which the next receive or prune clears.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_marker_never_names_a_commit_over_a_partial_tree() {
        use std::os::unix::fs::PermissionsExt as _;
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let one = prepare(&src).unwrap();
        std::fs::write(src.join("src/lib.rs"), "fn b() {}\n").unwrap();
        commit_all(&src, "two");
        let two = prepare(&src).unwrap();
        let cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        let dest = td.path().join("there/work");
        let marker = td.path().join("there/.work.blut-tree");
        let sent = send(&cfg, &dest, &one).await;
        drop(start(&dest, &one, &sent).unwrap());

        // Install stops after the old tree moved aside.
        STOP_INSTALL.with(|stop| stop.set(true));
        let stopped = send(&cfg, &dest, &two).await;
        STOP_INSTALL.with(|stop| stop.set(false));
        assert!(
            matches!(stopped.result, TreeResult::Refused { .. }),
            "{stopped:?}"
        );
        assert!(
            std::fs::read_to_string(&marker)
                .unwrap()
                .starts_with(UNSETTLED)
        );
        for tree in [&one, &two] {
            let refused = start(&dest, tree, &stopped).unwrap_err();
            assert!(refused.contains("no longer at commit"), "{refused}");
        }
        // The next receive puts it right.
        let sent = send(&cfg, &dest, &two).await;
        assert!(
            matches!(sent.result, TreeResult::Received { .. }),
            "{sent:?}"
        );
        assert_eq!(lib(&dest), "fn b() {}\n");
        drop(start(&dest, &two, &sent).unwrap());

        // Prune stops part way through deleting (a directory it cannot
        // empty): the marker already names no commit.
        let stuck = dest.join("stuck");
        std::fs::create_dir(&stuck).unwrap();
        std::fs::write(stuck.join("f"), b"x").unwrap();
        std::fs::set_permissions(&stuck, std::fs::Permissions::from_mode(0o500)).unwrap();
        // The token written again is the newest entry, so a filesystem that
        // lists newest first (tmpfs) reaches it before `stuck`, as one that
        // lists by name hash (ext4) may: a removal in readdir order would
        // drop the token and leave a tree no longer ours.
        let token = std::fs::read(dest.join(TOKEN_FILE)).unwrap();
        std::fs::remove_file(dest.join(TOKEN_FILE)).unwrap();
        std::fs::write(dest.join(TOKEN_FILE), &token).unwrap();
        let all = crate::config::broker::trees::TreesConfig::new().with_max_bytes(0);
        let pruned = prune(&cfg.tree_index, &all, None, std::time::SystemTime::now());
        assert!(pruned.removed.is_empty(), "{pruned:?}");
        assert!(pruned.not_ours.is_empty(), "{pruned:?}");
        assert!(dest.join(TOKEN_FILE).exists(), "the token goes last");
        assert!(
            std::fs::read_to_string(&marker)
                .unwrap()
                .starts_with(UNSETTLED)
        );
        let refused = start(&dest, &two, &sent).unwrap_err();
        assert!(refused.contains("no longer at commit"), "{refused}");
        // An unsettled tree goes at the next prune, whatever [trees] says.
        std::fs::set_permissions(&stuck, std::fs::Permissions::from_mode(0o700)).unwrap();
        let keep_all = crate::config::broker::trees::TreesConfig::new();
        let pruned = prune(
            &cfg.tree_index,
            &keep_all,
            None,
            std::time::SystemTime::now(),
        );
        assert_eq!(pruned.removed, vec![dest.clone()], "{pruned:?}");
        assert!(pruned.not_ours.is_empty(), "{pruned:?}");
        assert!(!dest.exists() && !marker.exists());
    }

    /// Review finding (2026-12-27): pruning or replacing a tree removed any
    /// tree received inside it, in use or not. A tree is never received
    /// inside or around another indexed tree.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_tree_is_never_received_inside_or_around_another() {
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let tree = prepare(&src).unwrap();
        let cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        let outer = td.path().join("there/outer");
        let sent = send(&cfg, &outer, &tree).await;
        assert!(matches!(sent.result, TreeResult::Received { .. }));
        for nested in [outer.join("src/inner"), td.path().join("there")] {
            let reply = send(&cfg, &nested, &tree).await;
            assert!(
                matches!(&reply.result, TreeResult::Refused { message }
                    if message.contains("never received inside another")),
                "{reply:?}"
            );
        }
        assert!(!outer.join("src/inner").exists());
        // A sibling is fine, and so is the same path again.
        let sibling = send(&cfg, &td.path().join("there/outer2"), &tree).await;
        assert!(
            matches!(sibling.result, TreeResult::Received { .. }),
            "{sibling:?}"
        );
        assert_eq!(send(&cfg, &outer, &tree).await.result, TreeResult::Present);
    }

    /// Review findings (2026-12-27): two receives could both pass the
    /// nesting check before either wrote its record. One index-wide lock
    /// now covers a whole receive, so a second receive waits until the
    /// first is done, then sees its tree.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn receives_wait_for_each_other() {
        use tokio::io::AsyncWriteExt as _;
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let tree = prepare(&src).unwrap();
        let cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        let outer = td.path().join("there/outer");
        let (mut feed, reader) = tokio::io::duplex(1 << 16);
        let first = {
            let (cfg, outer, commit) = (cfg.clone(), outer.clone(), tree.commit.clone());
            tokio::spawn(async move {
                let mut out = Vec::new();
                serve_receive(outer.to_str().unwrap(), &commit, reader, &mut out, &cfg)
                    .await
                    .unwrap();
                String::from_utf8(out).unwrap()
            })
        };
        // The first is unpacking (waiting for its archive).
        let staging = td.path().join("there/.outer.blut-tree.new");
        for _ in 0..200 {
            if staging.exists() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(staging.exists(), "the first receive is under way");
        let second = {
            let (cfg, tree) = (cfg.clone(), tree.clone());
            let inner = outer.join("src/inner");
            tokio::spawn(async move { send(&cfg, &inner, &tree).await })
        };
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        assert!(!second.is_finished(), "the second waits for the first");
        feed.write_all(&tree.archive).await.unwrap();
        drop(feed);
        let reply = first.await.unwrap();
        assert!(reply.contains("received"), "{reply}");
        let inner = second.await.unwrap();
        assert!(
            matches!(&inner.result, TreeResult::Refused { message }
                if message.contains("never received inside another")),
            "{inner:?}"
        );
    }

    /// Review finding (2026-12-27): ownership by device and inode breaks
    /// when an inode is reused. Each tree carries a random token
    /// (`.blut-tree-id`) the marker names; a folder at the path without it
    /// is not this host's, is never replaced or deleted, and is dropped
    /// from the index.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_folder_without_the_trees_token_is_never_replaced_or_pruned() {
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let one = prepare(&src).unwrap();
        std::fs::write(src.join("src/lib.rs"), "fn b() {}\n").unwrap();
        commit_all(&src, "two");
        let two = prepare(&src).unwrap();
        let cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        let dest = td.path().join("there/work");
        let sent = send(&cfg, &dest, &one).await;
        drop(start(&dest, &one, &sent).unwrap());
        assert!(token_of(&dest).is_some());
        // Someone puts their own folder there, marker untouched.
        std::fs::remove_dir_all(&dest).unwrap();
        std::fs::create_dir(&dest).unwrap();
        std::fs::write(dest.join("mine.txt"), b"mine").unwrap();
        let refused = start(&dest, &one, &sent).unwrap_err();
        assert!(refused.contains("no longer at commit"), "{refused}");
        for tree in [&one, &two] {
            let reply = send(&cfg, &dest, tree).await;
            assert!(
                matches!(&reply.result, TreeResult::Refused { message } if message.contains("left alone")),
                "{reply:?}"
            );
        }
        let all = crate::config::broker::trees::TreesConfig::new().with_max_bytes(0);
        let pruned = prune(&cfg.tree_index, &all, None, std::time::SystemTime::now());
        assert_eq!(pruned.not_ours, vec![resolve(&dest).unwrap()], "{pruned:?}");
        assert_eq!(std::fs::read(dest.join("mine.txt")).unwrap(), b"mine");
        // A commit that holds the token file itself is refused.
        std::fs::write(src.join(TOKEN_FILE), "forged\n").unwrap();
        commit_all(&src, "forged");
        let forged = prepare(&src).unwrap();
        let reply = send(&cfg, &td.path().join("there/forged"), &forged).await;
        assert!(
            matches!(&reply.result, TreeResult::Refused { message } if message.contains(TOKEN_FILE)),
            "{reply:?}"
        );
    }

    /// Review finding 2b: a symlink alias of a received tree's folder is the
    /// same tree, and a path through the files kept beside a tree is
    /// refused.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_alias_of_a_tree_is_the_same_tree() {
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let tree = prepare(&src).unwrap();
        let cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        let there = td.path().join("there");
        let outer = there.join("outer");
        let sent = send(&cfg, &outer, &tree).await;
        assert!(matches!(sent.result, TreeResult::Received { .. }));
        let alias = td.path().join("alias");
        std::os::unix::fs::symlink(&there, &alias).unwrap();
        let nested = send(&cfg, &alias.join("outer/src/inner"), &tree).await;
        assert!(
            matches!(&nested.result, TreeResult::Refused { message }
                if message.contains("never received inside another")),
            "{nested:?}"
        );
        assert_eq!(
            send(&cfg, &alias.join("outer"), &tree).await.result,
            TreeResult::Present
        );
        let beside = send(&cfg, &there.join(".outer.blut-tree.new/x"), &tree).await;
        assert!(
            matches!(&beside.result, TreeResult::Refused { message }
                if message.contains("kept beside a received tree")),
            "{beside:?}"
        );
        assert_eq!(
            std::fs::read_dir(&cfg.tree_index)
                .unwrap()
                .flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                .count(),
            1
        );
    }

    /// Review finding: an unsettled path is removed or replaced only when
    /// it is the directory this host put there (its token in the marker); a
    /// directory someone else put there stays, and only the install's
    /// token-bearing leftovers go.
    #[cfg(unix)]
    #[tokio::test]
    async fn an_unsettled_path_someone_else_filled_is_left_alone() {
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let one = prepare(&src).unwrap();
        std::fs::write(src.join("src/lib.rs"), "fn b() {}\n").unwrap();
        commit_all(&src, "two");
        let two = prepare(&src).unwrap();
        let cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        let dest = td.path().join("there/work");
        let sent = send(&cfg, &dest, &one).await;
        drop(start(&dest, &one, &sent).unwrap());
        STOP_INSTALL.with(|stop| stop.set(true));
        let stopped = send(&cfg, &dest, &two).await;
        STOP_INSTALL.with(|stop| stop.set(false));
        assert!(matches!(stopped.result, TreeResult::Refused { .. }));
        let old = td.path().join("there/.work.blut-tree.old");
        assert!(old.exists() && !dest.exists());
        // Someone else makes a folder there.
        std::fs::create_dir(&dest).unwrap();
        std::fs::write(dest.join("mine.txt"), b"mine").unwrap();
        let refused = send(&cfg, &dest, &two).await;
        assert!(
            matches!(&refused.result, TreeResult::Refused { message } if message.contains("left alone")),
            "{refused:?}"
        );
        let pruned = prune(
            &cfg.tree_index,
            &crate::config::broker::trees::TreesConfig::new(),
            None,
            std::time::SystemTime::now(),
        );
        assert_eq!(pruned.not_ours.len(), 1, "{pruned:?}");
        assert_eq!(std::fs::read(dest.join("mine.txt")).unwrap(), b"mine");
        assert!(!old.exists(), "the leftover went");
        assert!(!td.path().join("there/.work.blut-tree").exists());
        let refused = send(&cfg, &dest, &two).await;
        assert!(
            matches!(&refused.result, TreeResult::Refused { message } if message.contains("left alone")),
            "{refused:?}"
        );
    }

    /// `[trees] max_age`: a tree unused that long goes even under
    /// `max_bytes`; a younger one stays; a record whose tree is gone is
    /// dropped.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_tree_unused_past_max_age_is_pruned() {
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        let tree = prepare(&src).unwrap();
        let cfg = cfg(td.path(), crate::custody::gate::testing::RuleJudge::new());
        let (old, young) = (td.path().join("there/old"), td.path().join("there/young"));
        for dest in [&old, &young] {
            let sent = send(&cfg, dest, &tree).await;
            drop(start(dest, &tree, &sent).unwrap());
        }
        let now = std::time::SystemTime::now();
        let used = Beside::of(&old).unwrap();
        for file in [&used.usage, &used.marker] {
            std::fs::File::options()
                .write(true)
                .open(file)
                .unwrap()
                .set_modified(now - std::time::Duration::from_secs(3 * 86_400))
                .unwrap();
        }
        let policy = crate::config::broker::trees::TreesConfig::new()
            .with_max_age(std::time::Duration::from_secs(86_400));
        let pruned = prune(&cfg.tree_index, &policy, None, now);
        assert_eq!(pruned.removed, vec![old.clone()]);
        assert!(!old.exists() && young.exists());
        let records = || {
            std::fs::read_dir(&cfg.tree_index)
                .unwrap()
                .flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                .count()
        };
        assert_eq!(records(), 1);
        std::fs::remove_dir_all(&young).unwrap();
        assert_eq!(
            prune(&cfg.tree_index, &policy, None, now),
            Pruned::default()
        );
        assert_eq!(records(), 0);
    }

    /// A checkout is packed at its commit, tracked files only; one whose
    /// tracked files changed is refused; the host unpacks it at the path,
    /// keeps a tree already at that commit, replaces only a tree it
    /// received, and refuses a path its stores do not hold open.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_checkout_goes_to_the_same_path_once_per_commit() {
        let td = tempfile::tempdir().unwrap();
        let src = checkout(&td.path().join("src-repo"));
        std::fs::create_dir_all(src.join("target")).unwrap();
        std::fs::write(src.join("target/big.bin"), b"ignored").unwrap();
        std::fs::write(src.join("notes.txt"), b"untracked").unwrap();
        let tree = prepare(&src.join("src")).unwrap();
        assert_eq!(tree.path, src);
        assert_eq!(tree.commit.len(), 40);

        std::fs::write(src.join("src/lib.rs"), "fn b() {}\n").unwrap();
        let dirty = prepare(&src).unwrap_err();
        assert!(dirty.contains("uncommitted"), "{dirty}");
        assert!(prepare(td.path()).unwrap_err().contains("git checkout"));

        let judge = crate::custody::gate::testing::RuleJudge::new();
        let cfg = cfg(td.path(), judge.clone());
        let dest = td.path().join("there/work");
        let reply = send(&cfg, &dest, &tree).await;
        assert_eq!(reply.host, "tree-host");
        assert!(
            matches!(reply.result, TreeResult::Received { bytes } if bytes == tree.archive.len() as u64),
            "{reply:?}"
        );
        // The node it was sent for starts and ends.
        drop(start(&dest, &tree, &reply).unwrap());
        assert_eq!(
            std::fs::read_to_string(dest.join("src/lib.rs")).unwrap(),
            "fn a() {}\n"
        );
        for absent in [".git", "target", "notes.txt"] {
            assert!(!dest.join(absent).exists(), "{absent} was sent");
        }
        let marker = td.path().join("there/.work.blut-tree");
        assert_eq!(
            std::fs::read_to_string(&marker)
                .unwrap()
                .split_whitespace()
                .collect::<Vec<_>>(),
            [tree.commit.clone(), token_of(&dest).unwrap()]
        );

        // The same commit again: kept.
        std::fs::write(dest.join("built.txt"), b"from a node").unwrap();
        let present = send(&cfg, &dest, &tree).await;
        assert_eq!(present.result, TreeResult::Present);
        drop(start(&dest, &tree, &present).unwrap());
        assert!(dest.join("built.txt").exists());

        // Another commit: replaced, and nothing of the old tree is left.
        commit_all(&src, "two");
        let two = prepare(&src).unwrap();
        assert_ne!(two.commit, tree.commit);
        let sent_two = send(&cfg, &dest, &two).await;
        assert!(matches!(sent_two.result, TreeResult::Received { .. }));
        drop(start(&dest, &two, &sent_two).unwrap());
        assert_eq!(
            std::fs::read_to_string(dest.join("src/lib.rs")).unwrap(),
            "fn b() {}\n"
        );
        assert!(!dest.join("built.txt").exists());
        let leftovers: Vec<_> = std::fs::read_dir(td.path().join("there"))
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".new") || name.ends_with(".old"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");

        // A directory this host did not receive is left alone.
        let mine = td.path().join("there/mine");
        std::fs::create_dir_all(&mine).unwrap();
        std::fs::write(mine.join("keep.txt"), b"mine").unwrap();
        let reply = send(&cfg, &mine, &two).await;
        assert!(
            matches!(&reply.result, TreeResult::Refused { message } if message.contains("left alone")),
            "{reply:?}"
        );
        assert_eq!(std::fs::read(mine.join("keep.txt")).unwrap(), b"mine");

        // A path this host's stores do not hold open: refused, with the
        // reason codes only, and nothing is made.
        let ward = td.path().join("ward");
        judge.restrict(ward.to_string_lossy().into_owned());
        let reply = send(&cfg, &ward.join("work"), &two).await;
        assert!(
            matches!(&reply.result, TreeResult::Refused { message }
                if message.contains("not Open by tree-host's own stores")
                    && message.contains("restricted-record")),
            "{reply:?}"
        );
        assert!(!ward.exists());

        // An archive tar cannot read leaves the tree as it was.
        let broken = TreeShip {
            archive: b"not a tarball".to_vec(),
            commit: "a".repeat(40),
            ..two.clone()
        };
        let reply = send(&cfg, &dest, &broken).await;
        assert!(
            matches!(&reply.result, TreeResult::Refused { message } if message.contains("tar")),
            "{reply:?}"
        );
        assert_eq!(
            std::fs::read_to_string(dest.join("src/lib.rs")).unwrap(),
            "fn b() {}\n"
        );
        assert!(!td.path().join("there/.work.blut-tree.new").exists());
    }

    /// A fresh checkout set up by `setup`, which [`prepare`] refuses,
    /// saying `what`.
    fn refused(setup: impl FnOnce(&Path), what: &str) {
        let td = tempfile::tempdir().unwrap();
        let dir = checkout(&td.path().join("c"));
        setup(&dir);
        let err = prepare(&dir).unwrap_err();
        assert!(err.contains(what), "{what}: {err}");
    }

    /// An index entry git does not compare with its file is refused: the
    /// file may differ from the commit sent.
    #[test]
    fn a_skip_worktree_or_assume_unchanged_entry_is_refused() {
        for flag in ["--skip-worktree", "--assume-unchanged"] {
            refused(
                |dir| {
                    git(dir, &["update-index", flag, "src/lib.rs"]).unwrap();
                    std::fs::write(dir.join("src/lib.rs"), "fn other() {}\n").unwrap();
                },
                "not plainly tracked",
            );
        }
    }

    /// A tracked file missing here is a change: refused.
    #[test]
    fn a_missing_tracked_file_is_refused() {
        refused(
            |dir| std::fs::remove_file(dir.join("src/lib.rs")).unwrap(),
            "uncommitted",
        );
    }

    /// A submodule is not in the archive's judged paths: refused.
    #[test]
    fn a_submodule_is_refused() {
        refused(
            |dir| {
                let head = git_line(dir, &["rev-parse", "HEAD"]).unwrap();
                let info = format!("160000,{head},sub");
                git(dir, &["update-index", "--add", "--cacheinfo", &info]).unwrap();
                commit_index(dir, "sub");
                // An unpopulated submodule: its folder, empty.
                std::fs::create_dir(dir.join("sub")).unwrap();
            },
            "sub is a submodule",
        );
    }

    /// A symlink whose target leaves the checkout is refused.
    #[cfg(unix)]
    #[test]
    fn a_symlink_out_of_the_checkout_is_refused() {
        for target in ["../../outside", "/etc/passwd"] {
            refused(
                |dir| {
                    std::os::unix::fs::symlink(target, dir.join("src/out")).unwrap();
                    commit_all(dir, "link");
                },
                "symlink src/out points out of it",
            );
        }
    }

    /// A path git archive would rewrite or leave out is refused.
    #[test]
    fn an_archive_attribute_is_refused() {
        for (attrs, what) in [
            ("*.rs export-subst\n", "export-subst"),
            ("src/** export-ignore\n", "export-ignore"),
        ] {
            refused(
                |dir| {
                    std::fs::write(dir.join(".gitattributes"), attrs).unwrap();
                    commit_all(dir, "attrs");
                },
                what,
            );
        }
    }

    /// A symlink inside the checkout is sent, every path of the commit is
    /// listed, and the checkout is judged as a whole: restricted, the tree
    /// is Restricted. (That a whole-directory read is withheld for a record
    /// or link inside it is the stores' rule, tested in
    /// `export::tests::a_record_at_inside_or_around_a_restricted_record_is_withheld`
    /// and `custody::tests::findings::a_directory_read_judges_the_links_inside_it`.)
    #[cfg(unix)]
    #[test]
    fn every_path_of_the_commit_is_listed_and_the_checkout_judged() {
        let td = tempfile::tempdir().unwrap();
        let dir = checkout(&td.path().join("inside"));
        std::os::unix::fs::symlink("../.gitignore", dir.join("src/ignore")).unwrap();
        commit_all(&dir, "link");
        let mut tree = prepare(&dir).unwrap();
        let mut files: Vec<_> = tree
            .files
            .iter()
            .map(|f| f.strip_prefix(&dir).unwrap().to_path_buf())
            .collect();
        files.sort();
        assert_eq!(
            files,
            [".gitignore", "src/ignore", "src/lib.rs"].map(PathBuf::from)
        );

        let judge = crate::custody::gate::testing::RuleJudge::new();
        let scope = crate::custody::JobScope {
            job_id: "j".into(),
            job_dir: td.path().join("jobs/j"),
        };
        let tenant = crate::tenant::Tenant::default();
        assert_eq!(
            super::judge(&mut tree, judge.clone(), &tenant, &scope),
            crate::custody::Verdict::Open
        );
        assert!(tree.judged.is_some());
        judge.restrict(dir.display().to_string());
        let verdict = super::judge(&mut tree, judge.clone(), &tenant, &scope);
        assert!(
            verdict
                .reasons()
                .iter()
                .any(|reason| reason.code == crate::custody::ReasonCode::RestrictedRecord),
            "{verdict:?}"
        );
    }

    #[test]
    fn only_plain_absolute_paths_are_received() {
        assert!(plain_path("/mnt/4tb/tmp/blut-worktrees/x").is_ok());
        for bad in [
            "relative/x",
            "/",
            "/a/../b",
            "/a/./b",
            "/a/",
            "//a",
            "/a//b",
        ] {
            assert!(plain_path(bad).is_err(), "{bad}");
        }
    }
}
