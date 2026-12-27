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
//!   is read and dropped. One receive at a time per path
//!   (`.<name>.blut-tree.lock`).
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
    /// archive holds, judged before it is sent ([`judge`]).
    pub files: Vec<PathBuf>,
    /// The judgement of the checkout and `files` by this host's stores, in
    /// parts of at most [`FILES_PER_JUDGEMENT`] paths, each asked again
    /// right before each send; empty until [`judge`]d, and a tree never
    /// judged is never sent.
    pub judged: Vec<std::sync::Arc<crate::custody::gate::HostJudged>>,
}

impl std::fmt::Debug for TreeShip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeShip")
            .field("path", &self.path)
            .field("commit", &self.commit)
            .field("archive_bytes", &self.archive.len())
            .field("files", &self.files.len())
            .field("judged", &self.judged.len())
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
        judged: Vec::new(),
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

/// The most paths of a checkout one judgement covers. A judgement spends a
/// bounded number of candidate spans (§3.6), and each absolute path spends
/// several: a checkout of a few thousand files judged whole is `bound`.
pub(crate) const FILES_PER_JUDGEMENT: usize = 256;

/// Judge `tree` by this host's stores (`judge`): the checkout and every path
/// of its commit as it lies here, which is what the archive holds, in parts
/// of at most [`FILES_PER_JUDGEMENT`] paths. Keeps the judgements in `tree`,
/// which [`RemoteExecutor::ship_tree`] asks again right before each send;
/// the verdict now: Open when every part is, else the first part's that is
/// not.
///
/// [`RemoteExecutor::ship_tree`]: crate::framework::remote_exec::RemoteExecutor::ship_tree
pub(crate) fn judge(
    tree: &mut TreeShip,
    judge: std::sync::Arc<dyn crate::custody::gate::LaunchJudge>,
    tenant: &crate::tenant::Tenant,
    scope: &crate::custody::JobScope,
) -> crate::custody::Verdict {
    let checkout = tree.path.display().to_string();
    let files: Vec<String> = tree
        .files
        .iter()
        .map(|file| file.display().to_string())
        .collect();
    let mut parts: Vec<&[String]> = files.chunks(FILES_PER_JUDGEMENT).collect();
    if parts.is_empty() {
        parts.push(&[]);
    }
    tree.judged = parts
        .into_iter()
        .map(|part| {
            let value = serde_json::json!({ "checkout": checkout, "files": part });
            std::sync::Arc::new(crate::custody::gate::HostJudged::launch_option(
                judge.clone(),
                &value,
                tenant,
                scope,
            ))
        })
        .collect();
    tree.judged
        .iter()
        .map(|judged| judged.verdict())
        .find(|verdict| *verdict != crate::custody::Verdict::Open)
        .unwrap_or(crate::custody::Verdict::Open)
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
    let result = match receive(path, commit, reader, cfg).await {
        Ok(result) => result,
        Err(message) => TreeResult::Refused { message },
    };
    if let TreeResult::Refused { message } = &result {
        tracing::warn!("node-exec --receive-tree {path}: {message}");
    }
    let reply = TreeReply {
        code_identity: cfg.code_identity.clone(),
        host: cfg.host.clone(),
        result,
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

/// Receive the tree; what was done, or why not.
async fn receive<R>(
    path: &str,
    commit: &str,
    mut reader: R,
    cfg: &ServeConfig,
) -> Result<TreeResult, String>
where
    R: AsyncRead + Unpin + Send,
{
    let path = plain_path(path)?;
    if !(commit.len() == 40 || commit.len() == 64) || !commit.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(format!("{commit} is not a commit id"));
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("{} has no name", path.display()))?
        .to_string();
    let parent = path.parent().unwrap_or(Path::new("/")).to_path_buf();
    let marker = parent.join(format!(".{name}.blut-tree"));

    // Only where this host's stores say it may be written: the tree and
    // the file naming its commit (an open root holds both).
    let judged = {
        let judge = cfg.judge.clone();
        let values = serde_json::json!([path.display().to_string(), marker.display().to_string()]);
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

    let lock = {
        let parent = parent.clone();
        let lock_path = parent.join(format!(".{name}.blut-tree.lock"));
        tokio::task::spawn_blocking(move || {
            std::fs::create_dir_all(&parent)?;
            let file = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(&lock_path)?;
            crate::fslock::lock_exclusive(file)
        })
        .await
        .map_err(|e| format!("lock {}: {e}", path.display()))?
        .map_err(|e| format!("lock {}: {e}", path.display()))?
    };

    let held = std::fs::read_to_string(&marker).ok();
    let exists = std::fs::symlink_metadata(&path).is_ok();
    if exists && held.as_deref().map(str::trim) == Some(commit) && path.is_dir() {
        let mut sink = tokio::io::sink();
        let _ = tokio::io::copy(&mut (&mut reader).take(MAX_ARCHIVE_BYTES), &mut sink).await;
        drop(lock);
        return Ok(TreeResult::Present);
    }
    if exists && held.is_none() {
        return Err(format!(
            "{} exists and holds no tree this host received; it is left alone",
            path.display()
        ));
    }

    let staging = parent.join(format!(".{name}.blut-tree.new"));
    let old = parent.join(format!(".{name}.blut-tree.old"));
    for leftover in [&staging, &old] {
        if std::fs::symlink_metadata(leftover).is_ok() {
            std::fs::remove_dir_all(leftover)
                .map_err(|e| format!("remove {}: {e}", leftover.display()))?;
        }
    }
    std::fs::create_dir(&staging).map_err(|e| format!("create {}: {e}", staging.display()))?;
    let unpacked = unpack(&mut reader, &staging).await;
    let bytes = match unpacked {
        Ok(bytes) => bytes,
        Err(error) => {
            let _ = std::fs::remove_dir_all(&staging);
            return Err(error);
        }
    };
    if exists {
        std::fs::rename(&path, &old).map_err(|e| format!("move the old tree aside: {e}"))?;
    }
    std::fs::rename(&staging, &path).map_err(|e| format!("put the tree in place: {e}"))?;
    if exists {
        let _ = std::fs::remove_dir_all(&old);
    }
    crate::framework::cache::write_atomic(&marker, format!("{commit}\n").as_bytes())
        .map_err(|e| format!("write {}: {e}", marker.display()))?;
    drop(lock);
    Ok(TreeResult::Received { bytes })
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
mod tests {
    use super::*;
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

    fn cfg(td: &Path, judge: Arc<crate::custody::gate::testing::RuleJudge>) -> ServeConfig {
        ServeConfig {
            admission: None,
            broker: None,
            jobs_root: td.join("remote-jobs"),
            host: "tree-host".into(),
            code_identity: "id".into(),
            judge,
        }
    }

    /// Send `tree` to `path` under `cfg`: the host's reply.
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

    /// A checkout is packed at its commit, tracked files only; one whose
    /// tracked files changed is refused; the host unpacks it at the path,
    /// keeps a tree already at that commit, replaces only a tree it
    /// received, and refuses a path its stores do not hold open.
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
        assert_eq!(
            std::fs::read_to_string(dest.join("src/lib.rs")).unwrap(),
            "fn a() {}\n"
        );
        for absent in [".git", "target", "notes.txt"] {
            assert!(!dest.join(absent).exists(), "{absent} was sent");
        }
        let marker = td.path().join("there/.work.blut-tree");
        assert_eq!(
            std::fs::read_to_string(&marker).unwrap().trim(),
            tree.commit
        );

        // The same commit again: kept.
        std::fs::write(dest.join("built.txt"), b"from a node").unwrap();
        assert_eq!(send(&cfg, &dest, &tree).await.result, TreeResult::Present);
        assert!(dest.join("built.txt").exists());

        // Another commit: replaced, and nothing of the old tree is left.
        commit_all(&src, "two");
        let two = prepare(&src).unwrap();
        assert_ne!(two.commit, tree.commit);
        assert!(matches!(
            send(&cfg, &dest, &two).await.result,
            TreeResult::Received { .. }
        ));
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

    /// A symlink inside the checkout is sent, and the judgement covers every
    /// path of the commit: a restricted file in it makes the tree
    /// Restricted.
    #[test]
    fn every_path_of_the_commit_is_judged() {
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
        assert_eq!(tree.judged.len(), 1);
        judge.restrict(dir.join("src/lib.rs").display().to_string());
        let verdict = super::judge(&mut tree, judge.clone(), &tenant, &scope);
        assert!(
            verdict
                .reasons()
                .iter()
                .any(|reason| reason.code == crate::custody::ReasonCode::RestrictedRecord),
            "{verdict:?}"
        );
    }

    /// A checkout of more paths than one judgement covers is judged in
    /// parts, and a restricted path in the last part still restricts it.
    #[test]
    fn a_large_checkout_is_judged_in_parts() {
        let td = tempfile::tempdir().unwrap();
        let dir = checkout(&td.path().join("large"));
        for i in 0..FILES_PER_JUDGEMENT + 10 {
            std::fs::write(dir.join(format!("src/f{i:04}.txt")), "x\n").unwrap();
        }
        commit_all(&dir, "many");
        let mut tree = prepare(&dir).unwrap();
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
        assert_eq!(tree.judged.len(), 2);
        let mut last = tree.files.clone();
        last.sort();
        judge.restrict(last.last().unwrap().display().to_string());
        let verdict = super::judge(&mut tree, judge.clone(), &tenant, &scope);
        assert_ne!(verdict, crate::custody::Verdict::Open);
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
