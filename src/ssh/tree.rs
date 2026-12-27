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
}

impl std::fmt::Debug for TreeShip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeShip")
            .field("path", &self.path)
            .field("commit", &self.commit)
            .field("archive_bytes", &self.archive.len())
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

fn git_line(dir: &Path, args: &[&str]) -> Result<String, String> {
    git(dir, args).map(|out| String::from_utf8_lossy(&out).trim().to_string())
}

/// The checkout that holds `cwd`, packed at its commit. Refuses a `cwd` in
/// no git checkout and a checkout whose tracked files hold uncommitted
/// changes: the host gets the commit, so the node would run other code
/// than the files here hold. Blocking.
pub(crate) fn prepare(cwd: &Path) -> Result<TreeShip, String> {
    let top = git_line(cwd, &["rev-parse", "--show-toplevel"])
        .map_err(|e| format!("sync = \"git\" needs its cwd in a git checkout: {e}"))?;
    let path = PathBuf::from(&top);
    let changed = git(&path, &["status", "--porcelain", "--untracked-files=no"])?;
    if !changed.trim_ascii().is_empty() {
        return Err(format!(
            "sync = \"git\" sends the commit {} is at, and its tracked files hold uncommitted \
             changes; commit them first",
            path.display()
        ));
    }
    let commit = git_line(&path, &["rev-parse", "--verify", "HEAD^{commit}"])?;
    let archive = git(&path, &["archive", "--format=tar.gz", &commit])?;
    Ok(TreeShip {
        path,
        commit,
        archive,
    })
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

    /// A git checkout at `dir` with `files`, committed.
    fn commit_all(dir: &Path, message: &str) {
        for args in [
            &["add", "-A"][..],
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
            ][..],
        ] {
            git(dir, args).unwrap();
        }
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
