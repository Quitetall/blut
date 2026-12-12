// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Data pins: large files are used where they are and named by their content.
//! Written by package SA-snapshot.
//!
//! A file's digest is its SHA-256. A folder's is the SHA-256 of one line per
//! file, `<path>\t<sha256>\n`, sorted by path relative to the folder; links to
//! folders are not followed. Digests are cached in `<store>/data.json` by path,
//! size, modification time and inode, so pinning an unchanged file again reads
//! none of its content.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use blut_types::cookbook::DataPin;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Hashing more than this prints progress.
const PROGRESS_FROM: u64 = 1 << 30;

/// Pin `path`, which is relative to `root`, absolute, or starts with `~/`.
#[allow(dead_code)] // read by SA-script, SA-score
pub(crate) fn pin(root: &Path, path: &str) -> anyhow::Result<DataPin> {
    let (written, full) = resolve(root, path)?;
    let (sha256, bytes) = digest(&full)?;
    Ok(DataPin::new(written, sha256, bytes))
}

/// The file `pin` names, when its content is still what was pinned.
#[allow(dead_code)] // read by SA-node
pub(crate) fn locate(root: &Path, pin: &DataPin) -> anyhow::Result<PathBuf> {
    let (_, full) = resolve(root, &pin.path)?;
    let (sha256, _) = digest(&full)?;
    if sha256 != pin.sha256 {
        bail!(
            "{} changed since this arm was submitted. Put the old data back, or make a new \
             arm with the new data",
            pin.path
        );
    }
    Ok(full)
}

/// `path` as it is kept (with `~/` expanded) and as an absolute path.
fn resolve(root: &Path, path: &str) -> anyhow::Result<(String, PathBuf)> {
    let written = match path.strip_prefix("~/") {
        Some(rest) => {
            let home = dirs::home_dir().context("expand ~/: no home folder")?;
            home.join(rest).to_string_lossy().into_owned()
        }
        None => path.to_string(),
    };
    let full = if Path::new(&written).is_absolute() {
        PathBuf::from(&written)
    } else {
        root.join(&written)
    };
    if !full.exists() {
        bail!(
            "data {path} does not exist (looked for {}). Fix the path in `data`",
            full.display()
        );
    }
    Ok((written, full))
}

/// One cached digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Cached {
    size: u64,
    mtime_ns: i128,
    inode: u64,
    sha256: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Cache {
    #[serde(default)]
    files: BTreeMap<String, Cached>,
}

fn cache_path() -> anyhow::Result<PathBuf> {
    Ok(super::code::store_dir()?.join("data.json"))
}

fn load_cache() -> anyhow::Result<Cache> {
    let path = cache_path()?;
    match std::fs::read(&path) {
        Ok(bytes) => Ok(serde_json::from_slice(&bytes).unwrap_or_default()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Cache::default()),
        Err(e) => Err(e).with_context(|| format!("read {}", path.display())),
    }
}

fn save_cache(cache: &Cache) -> anyhow::Result<()> {
    let path = cache_path()?;
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec(cache)?)
        .with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, &path).with_context(|| format!("write {}", path.display()))
}

/// The stat key of a file: size, modification time in nanoseconds, inode.
fn stat_key(meta: &std::fs::Metadata) -> (u64, i128, u64) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mtime = i128::from(meta.mtime()) * 1_000_000_000 + i128::from(meta.mtime_nsec());
        (meta.len(), mtime, meta.ino())
    }
    #[cfg(not(unix))]
    {
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as i128);
        (meta.len(), mtime, 0)
    }
}

/// The digest and size of the file or folder `full`.
fn digest(full: &Path) -> anyhow::Result<(String, u64)> {
    let mut cache = load_cache()?;
    let mut progress = Progress::default();
    let meta = std::fs::metadata(full).with_context(|| format!("stat {}", full.display()))?;
    let mut changed = false;
    let result = if meta.is_dir() {
        let mut files = Vec::new();
        list_files(full, full, &mut files)?;
        progress.total = files
            .iter()
            .filter_map(|(_, p)| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum();
        let mut hasher = Sha256::new();
        let mut bytes = 0;
        for (rel, path) in &files {
            let (sha, size) = file_digest(path, &mut cache, &mut changed, &mut progress)?;
            hasher.update(format!("{rel}\t{sha}\n").as_bytes());
            bytes += size;
        }
        (faster_hex::hex_string(&hasher.finalize()), bytes)
    } else {
        progress.total = meta.len();
        file_digest(full, &mut cache, &mut changed, &mut progress)?
    };
    if changed {
        save_cache(&cache)?;
    }
    Ok(result)
}

fn list_files(base: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> anyhow::Result<()> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("read {}", dir.display()))?
        .collect::<Result<_, _>>()
        .with_context(|| format!("read {}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let kind = entry
            .file_type()
            .with_context(|| format!("stat {}", path.display()))?;
        if kind.is_dir() {
            list_files(base, &path, out)?;
        } else if path.is_file() {
            let rel = path
                .strip_prefix(base)
                .unwrap_or(&path)
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel, path));
        }
    }
    out.sort();
    Ok(())
}

#[derive(Default)]
struct Progress {
    total: u64,
    done: u64,
    shown: u64,
}

impl Progress {
    fn add(&mut self, bytes: u64, path: &Path) {
        self.done += bytes;
        if self.total > PROGRESS_FROM && self.done - self.shown >= 256 << 20 {
            self.shown = self.done;
            eprintln!(
                "hashing data: {} of {} MiB ({})",
                self.done >> 20,
                self.total >> 20,
                path.display()
            );
        }
    }
}

fn file_digest(
    path: &Path,
    cache: &mut Cache,
    changed: &mut bool,
    progress: &mut Progress,
) -> anyhow::Result<(String, u64)> {
    let key = path
        .canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let meta = std::fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    let (size, mtime_ns, inode) = stat_key(&meta);
    if let Some(hit) = cache.files.get(&key)
        && hit.size == size
        && hit.mtime_ns == mtime_ns
        && hit.inode == inode
    {
        progress.add(size, path);
        return Ok((hit.sha256.clone(), size));
    }
    let (bytes, sha256) = super::code::sha256_file(path)?;
    progress.add(bytes, path);
    let after = std::fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    if stat_key(&after) == (size, mtime_ns, inode) && bytes == size {
        cache.files.insert(
            key,
            Cached {
                size,
                mtime_ns,
                inode,
                sha256: sha256.clone(),
            },
        );
        *changed = true;
    }
    Ok((sha256, bytes))
}

#[cfg(all(test, unix))]
mod tests;
