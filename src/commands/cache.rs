// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Content-addressed caching of command nodes (#143).
//!
//! A command node's cache key covers its spec (the node's args: the command,
//! `cwd`, node id, literal `env` and declared paths) and the
//! [`NodeCacheExtras`] that [`cache_extras`] resolves before the lookup:
//! - `env`: a digest of each `env` and `env_pass` value, by name. Values are
//!   never stored; an `env_pass` variable that is not set keys as `unset`.
//! - `toolchain`: the SHA-256 of each probe command's stdout (such as
//!   `rustc -Vv`), run in the node's `cwd` with the node's environment. A
//!   probe runs once per process for the same command line, directory,
//!   environment and program file (size and modification time).
//! - `input_digests`: the SHA-256 of each declared input. A directory is
//!   walked in sorted order, hashing each entry's relative path, type and
//!   content; a symlink inside it is hashed as its target, not followed.
//! - `key_args`: when `cwd` is inside a git repository (the nearest
//!   ancestor holding a `.git` directory or file), the spec with `cwd`
//!   replaced by `cwd_in_repo`, its path relative to that root, so the same
//!   repository checked out at another path keys the same. Outside a
//!   repository the spec keys with its absolute `cwd`. Entries made under
//!   the other form are not found: the node runs and is stored again.
//!
//! [`cacheable`] says whether a node may be cached at all: only when it
//! declares outputs, every input exists, no input or output is a glob
//! pattern (globs are deferred) and every toolchain probe succeeded.
//!
//! After the command exits, [`capture`] reads its outputs into
//! [`OutputBlob`]s when they total at most [`MAX_CAPTURE_BYTES`] and hold no
//! symlink. On a hit, [`restore`] writes each output back atomically and
//! checks it against the digest recorded when it was produced; any mismatch
//! is an error, and the executor then runs the node as a miss.
//! [`record_hit`] writes `<job_dir>/logs/<idx>-<stage>/cache_hit.json`.

use std::collections::{BTreeMap, HashMap};
use std::io::{Read as _, Write as _};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use super::output::{CommandOutput, OutputBlob, normalise_mode};
use super::spec::CommandSpec;
use crate::framework::artifact::ContentHash;
use crate::framework::invocation_identity::NodeCacheExtras;

/// The most output bytes a command node's cache entry holds. Larger outputs
/// are not captured, so a hit on them runs the node again.
pub(crate) const MAX_CAPTURE_BYTES: u64 = 256 * 1024 * 1024;

/// Bytes counted per captured file on top of its content: its path and the
/// payload's length prefixes.
const PER_FILE_OVERHEAD: u64 = 64;

// The payload of an inline artifact is part of its cache manifest.
const _: () = assert!(
    MAX_CAPTURE_BYTES + 8 * 1024 * 1024 <= crate::framework::cache::MAX_CACHE_MANIFEST_BYTES
);

/// How long a toolchain probe may run.
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// Characters that make an input or output a glob pattern.
const GLOB_CHARS: &[char] = &['*', '?', '[', ']', '{', '}'];

/// The digest of an `env_pass` variable that is not set.
const UNSET: &str = "unset";

fn hex(digest: impl Into<[u8; 32]>) -> String {
    ContentHash(digest.into()).to_hex()
}

/// Refuse glob patterns in `inputs` and `outputs`: they are deferred, and a
/// pattern must not be taken for a file name.
pub(crate) fn check_patterns(spec: &CommandSpec) -> Result<(), String> {
    for (field, paths) in [("inputs", &spec.inputs), ("outputs", &spec.outputs)] {
        if let Some(path) = paths.iter().find(|path| path.contains(GLOB_CHARS)) {
            return Err(format!(
                "{field} entry '{path}' is a glob pattern: glob patterns are deferred and not \
                 supported yet; list the files, or name a directory"
            ));
        }
    }
    Ok(())
}

/// The identity of a node outside its spec (see the module docs). Raw
/// environment values never leave this function.
pub(crate) fn cache_extras(spec: &CommandSpec) -> NodeCacheExtras {
    let mut extras = NodeCacheExtras::new();
    for (name, digest) in env_digests(spec) {
        extras = extras.with_env(name, digest);
    }
    if !spec.toolchain.is_empty() {
        let env = super::stage::spec_env(spec);
        for probe in &spec.toolchain {
            let digest = match run_probe_memoised(probe, &spec.cwd, &env) {
                Ok(digest) => digest,
                // `cacheable` refuses the node, so this value keys nothing.
                Err(_) => "failed".to_string(),
            };
            extras = extras.with_toolchain(probe.clone(), digest);
        }
    }
    for input in &spec.inputs {
        let digest = if input.contains(GLOB_CHARS) {
            "glob".to_string()
        } else {
            match input_digest(&spec.resolve(input)) {
                Ok(digest) => digest,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => "missing".into(),
                // Unreadable for this user, so unreadable for the command too.
                Err(error) => format!("unreadable: {:?}", error.kind()),
            }
        };
        extras = extras.with_input_digest(input.clone(), digest);
    }
    if let Some(key_args) = repo_relative_key_args(spec) {
        extras = extras.with_key_args(key_args);
    }
    extras
}

/// The spec with `cwd` replaced by `cwd_in_repo`, its path relative to the
/// root of the git repository it is in, or `None` outside a repository.
fn repo_relative_key_args(spec: &CommandSpec) -> Option<serde_json::Value> {
    let relative = repo_relative(&spec.cwd)?;
    let mut value = serde_json::to_value(spec).ok()?;
    let object = value.as_object_mut()?;
    object.remove("cwd");
    object.insert("cwd_in_repo".into(), relative.into());
    Some(value)
}

/// `dir` relative to the nearest ancestor (itself included) that holds a
/// `.git` directory or file, with `/` separators, `.` for the root itself.
/// `None` when no ancestor does, or `dir` is relative or not UTF-8.
fn repo_relative(dir: &Path) -> Option<String> {
    if !dir.is_absolute() {
        return None;
    }
    let root = dir
        .ancestors()
        .find(|ancestor| ancestor.join(".git").symlink_metadata().is_ok())?;
    let parts = dir
        .strip_prefix(root)
        .ok()?
        .components()
        .map(|part| match part {
            Component::Normal(name) => name.to_str(),
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    Some(if parts.is_empty() {
        ".".into()
    } else {
        parts.join("/")
    })
}

/// Why `spec` may not be cached, or `None` when it may.
pub(crate) fn uncacheable_reason(spec: &CommandSpec) -> Option<String> {
    if spec.outputs.is_empty() {
        return Some("it declares no outputs".into());
    }
    if let Err(error) = check_patterns(spec) {
        return Some(error);
    }
    if let Some(input) = spec.inputs.iter().find(|i| !spec.resolve(i).exists()) {
        return Some(format!("declared input missing: {input}"));
    }
    if !spec.toolchain.is_empty() {
        let env = super::stage::spec_env(spec);
        for probe in &spec.toolchain {
            // Memoised: `cache_extras` ran it just before.
            if let Err(reason) = run_probe_memoised(probe, &spec.cwd, &env) {
                return Some(format!("toolchain probe `{probe}` failed: {reason}"));
            }
        }
    }
    None
}

/// Whether `spec` may be cached: see [`uncacheable_reason`].
pub(crate) fn cacheable(spec: &CommandSpec) -> bool {
    match uncacheable_reason(spec) {
        None => true,
        Some(why) => {
            tracing::debug!("command node {}: not cached: {why}", spec.node_id);
            false
        }
    }
}

fn env_digest(name: &str, value: &str) -> String {
    let mut h = Sha256::new();
    h.update(b"blut.command.env/v1\0");
    h.update(name.as_bytes());
    h.update([0u8]);
    h.update(value.as_bytes());
    hex(h.finalize())
}

/// A digest of each `env_pass` and `env` value, by name. `env` wins over
/// `env_pass` for the same name, as it does in the command's environment.
fn env_digests(spec: &CommandSpec) -> BTreeMap<String, String> {
    let mut digests = BTreeMap::new();
    for name in &spec.env_pass {
        let digest = match std::env::var(name) {
            Ok(value) => env_digest(name, &value),
            Err(_) => UNSET.to_string(),
        };
        digests.insert(name.clone(), digest);
    }
    for (name, value) in &spec.env {
        digests.insert(name.clone(), env_digest(name, value));
    }
    digests
}

/// SHA-256 of a file's bytes, or of a directory walked in sorted order.
pub(crate) fn input_digest(path: &Path) -> std::io::Result<String> {
    let meta = std::fs::metadata(path)?;
    if meta.is_file() {
        return Ok(ContentHash::hash_file(path)?.to_hex());
    }
    if !meta.is_dir() {
        // A FIFO or device: never read it.
        return Ok("special".into());
    }
    let mut entries = Vec::new();
    walk_input(path, "", &mut entries)?;
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut h = Sha256::new();
    h.update(b"blut.command.input-dir/v1\0");
    for (rel, entry) in &entries {
        let (tag, body): (&[u8], &[u8]) = match entry {
            InputEntry::Dir => (b"d", b""),
            InputEntry::File(digest) => (b"f", digest.0.as_slice()),
            InputEntry::Link(target) => (b"l", target.as_slice()),
            InputEntry::Special => (b"s", b""),
        };
        h.update(tag);
        h.update((rel.len() as u64).to_le_bytes());
        h.update(rel.as_bytes());
        h.update((body.len() as u64).to_le_bytes());
        h.update(body);
    }
    Ok(hex(h.finalize()))
}

enum InputEntry {
    Dir,
    File(ContentHash),
    Link(Vec<u8>),
    Special,
}

/// Every entry under `dir` with its `/`-joined path relative to the walk's
/// root. Symlinks are recorded by target and not followed.
fn walk_input(
    dir: &Path,
    prefix: &str,
    out: &mut Vec<(String, InputEntry)>,
) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_symlink() {
            let target = std::fs::read_link(&path)?;
            out.push((
                rel,
                InputEntry::Link(target.to_string_lossy().into_owned().into_bytes()),
            ));
        } else if kind.is_dir() {
            walk_input(&path, &rel, out)?;
            out.push((rel, InputEntry::Dir));
        } else if kind.is_file() {
            out.push((rel, InputEntry::File(ContentHash::hash_file(&path)?)));
        } else {
            out.push((rel, InputEntry::Special));
        }
    }
    Ok(())
}

/// Probe results (stdout digest, or why it failed) by [`probe_memo_key`].
type ProbeMemo = Mutex<HashMap<[u8; 32], Result<String, String>>>;

fn probe_memo() -> &'static ProbeMemo {
    static MEMO: OnceLock<ProbeMemo> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The probe's program, resolved as the child would find it: a path with a
/// separator against `cwd`, a bare name along the probe's `PATH`.
fn resolve_program(program: &str, cwd: &Path, env: &[(String, String)]) -> Option<PathBuf> {
    let as_path = Path::new(program);
    if as_path.is_absolute() {
        return Some(as_path.to_path_buf());
    }
    if as_path.components().count() > 1 || program.contains('/') {
        return Some(cwd.join(as_path));
    }
    let path_var = env.iter().find(|(name, _)| name == "PATH")?;
    std::env::split_paths(&path_var.1)
        .map(|dir| dir.join(program))
        .find(|candidate| candidate.is_file())
}

/// Everything a probe's result depends on that this process can see: the
/// command line, directory and environment, and the program file's identity.
fn probe_memo_key(probe: &str, cwd: &Path, env: &[(String, String)]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"blut.command.probe/v1\0");
    h.update(probe.as_bytes());
    h.update([0u8]);
    h.update(cwd.as_os_str().to_string_lossy().as_bytes());
    h.update([0u8]);
    for (name, value) in env {
        h.update(name.as_bytes());
        h.update([0u8]);
        h.update(value.as_bytes());
        h.update([0u8]);
    }
    let program = probe.split_whitespace().next().unwrap_or("");
    if let Some(path) = resolve_program(program, cwd, env) {
        h.update(path.as_os_str().to_string_lossy().as_bytes());
        if let Ok(meta) = std::fs::metadata(&path) {
            h.update(meta.len().to_le_bytes());
            let modified = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            h.update(modified.to_le_bytes());
        }
    }
    h.finalize().into()
}

/// The hex SHA-256 of `probe`'s stdout, or why it failed. Memoised per
/// process (see [`probe_memo_key`]); a failure is memoised too.
fn run_probe_memoised(probe: &str, cwd: &Path, env: &[(String, String)]) -> Result<String, String> {
    let key = probe_memo_key(probe, cwd, env);
    if let Some(known) = probe_memo()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .get(&key)
    {
        return known.clone();
    }
    let result = run_probe(probe, cwd, env);
    if let Err(reason) = &result {
        tracing::warn!("toolchain probe `{probe}` failed: {reason}; its node is not cached");
    }
    probe_memo()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .insert(key, result.clone());
    result
}

/// Run `probe` (split on whitespace, no shell) and hash its stdout.
fn run_probe(probe: &str, cwd: &Path, env: &[(String, String)]) -> Result<String, String> {
    let words: Vec<&str> = probe.split_whitespace().collect();
    let Some((program, args)) = words.split_first() else {
        return Err("the probe is empty".into());
    };
    let program = resolve_program(program, cwd, env).unwrap_or_else(|| PathBuf::from(program));
    let mut command = std::process::Command::new(&program);
    command
        .args(args)
        .current_dir(cwd)
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    // A program just written may still be open for writing in a process
    // forked meanwhile (ETXTBSY); that clears within milliseconds.
    let mut attempts = 0;
    let mut child = loop {
        match command.spawn() {
            Ok(child) => break child,
            Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && attempts < 20 => {
                attempts += 1;
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(e) => return Err(format!("start {}: {e}", program.display())),
        }
    };
    let Some(mut stdout) = child.stdout.take() else {
        return Err("no stdout pipe".into());
    };
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut h = Sha256::new();
        let mut buf = [0u8; 8192];
        let read = loop {
            match stdout.read(&mut buf) {
                Ok(0) => break Ok(<[u8; 32]>::from(h.finalize())),
                Ok(n) => h.update(&buf[..n]),
                Err(e) => break Err(e),
            }
        };
        let _ = sender.send(read);
    });
    let deadline = Instant::now() + PROBE_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("timed out after {}s", PROBE_TIMEOUT.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(e) => return Err(format!("wait: {e}")),
        }
    };
    if !status.success() {
        return Err(format!("exited with {status}"));
    }
    let remaining = deadline.saturating_duration_since(Instant::now());
    match receiver.recv_timeout(remaining.max(Duration::from_secs(1))) {
        Ok(Ok(digest)) => Ok(hex(digest)),
        Ok(Err(e)) => Err(format!("read stdout: {e}")),
        Err(_) => Err("its stdout stayed open after it exited".into()),
    }
}

/// `declared` without trailing separators: the prefix of the blobs inside a
/// declared directory.
fn dir_prefix(declared: &str) -> &str {
    let trimmed = declared.trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        declared
    } else {
        trimmed
    }
}

/// Read every declared output of `spec` into blobs, sorted by path. `Err`
/// says why they were not captured: over `cap` bytes, a symlink, or a read
/// error.
pub(crate) fn capture(spec: &CommandSpec, cap: u64) -> Result<Vec<OutputBlob>, String> {
    let mut blobs = Vec::new();
    let mut total = 0u64;
    for declared in &spec.outputs {
        let path = spec.resolve(declared);
        let meta = std::fs::symlink_metadata(&path).map_err(|e| format!("{declared}: {e}"))?;
        if meta.file_type().is_symlink() {
            return Err(format!("output {declared} is a symlink"));
        }
        if meta.is_dir() {
            capture_dir(&path, dir_prefix(declared), cap, &mut total, &mut blobs)?;
        } else if meta.is_file() {
            capture_file(&path, declared.clone(), &meta, cap, &mut total, &mut blobs)?;
        } else {
            return Err(format!(
                "output {declared} is not a regular file or directory"
            ));
        }
    }
    blobs.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    // Overlapping declarations (`dist` and `dist/app`) capture a file twice.
    blobs.dedup_by(|a, b| a.rel_path == b.rel_path);
    Ok(blobs)
}

fn capture_dir(
    dir: &Path,
    prefix: &str,
    cap: u64,
    total: &mut u64,
    blobs: &mut Vec<OutputBlob>,
) -> Result<(), String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = entry.path();
        let rel = format!("{prefix}/{}", entry.file_name().to_string_lossy());
        let meta = std::fs::symlink_metadata(&path).map_err(|e| format!("{rel}: {e}"))?;
        if meta.file_type().is_symlink() {
            return Err(format!("output {rel} is a symlink"));
        }
        if meta.is_dir() {
            capture_dir(&path, &rel, cap, total, blobs)?;
        } else if meta.is_file() {
            capture_file(&path, rel, &meta, cap, total, blobs)?;
        } else {
            return Err(format!("output {rel} is not a regular file or directory"));
        }
    }
    Ok(())
}

fn capture_file(
    path: &Path,
    rel: String,
    meta: &std::fs::Metadata,
    cap: u64,
    total: &mut u64,
    blobs: &mut Vec<OutputBlob>,
) -> Result<(), String> {
    let over = || {
        format!(
            "the outputs are over {} MiB, the cache's cap",
            cap / (1024 * 1024)
        )
    };
    *total = total.saturating_add(meta.len() + rel.len() as u64 + PER_FILE_OVERHEAD);
    if *total > cap {
        return Err(over());
    }
    let bytes = std::fs::read(path).map_err(|e| format!("{rel}: {e}"))?;
    if bytes.len() as u64 != meta.len() {
        // It grew after the command exited: count what was read.
        *total = total
            .saturating_add(bytes.len() as u64)
            .saturating_sub(meta.len());
        if *total > cap {
            return Err(over());
        }
    }
    blobs.push(OutputBlob::new(rel, file_mode(meta), bytes));
    Ok(())
}

#[cfg(unix)]
fn file_mode(meta: &std::fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt as _;
    meta.permissions().mode()
}

#[cfg(not(unix))]
fn file_mode(_meta: &std::fs::Metadata) -> u32 {
    0o644
}

/// What `blob` holds relative to a declared output.
enum Owner<'a> {
    /// The declared output is this file.
    File,
    /// The blob is this file inside the declared directory.
    Inside(&'a str),
}

/// How `blob_path` relates to the output declared as `declared`, if at all.
/// A path inside a directory must be plain: no `..`, `.`, root or prefix.
fn owner_of<'a>(blob_path: &'a str, declared: &str) -> Result<Option<Owner<'a>>, String> {
    if blob_path == declared {
        return Ok(Some(Owner::File));
    }
    let Some(inside) = blob_path
        .strip_prefix(dir_prefix(declared))
        .and_then(|rest| rest.strip_prefix('/'))
    else {
        return Ok(None);
    };
    let plain = !inside.is_empty()
        && !inside.contains('\\')
        && Path::new(inside)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
        && inside
            .split('/')
            .all(|part| !part.is_empty() && part != "..");
    if plain {
        Ok(Some(Owner::Inside(inside)))
    } else {
        Err(format!(
            "cached path {blob_path} leaves its output {declared}"
        ))
    }
}

/// The digest `ContentHash::hash_dir` gives a directory holding `files`
/// (path inside it, `/`-separated; content digest).
fn dir_digest(files: &[(String, ContentHash)]) -> String {
    let mut native: Vec<(String, ContentHash)> = files
        .iter()
        .map(|(rel, digest)| {
            let path: PathBuf = rel.split('/').collect();
            (path.to_string_lossy().into_owned(), *digest)
        })
        .collect();
    native.sort_by(|a, b| a.0.cmp(&b.0));
    let mut h = Sha256::new();
    for (rel, digest) in &native {
        h.update(rel.as_bytes());
        h.update([0u8]);
        h.update(digest.0);
    }
    hex(h.finalize())
}

/// Put every output of `cached` back where `spec` declares it, verifying
/// each against the digest recorded when it was produced. Returns how many
/// files are in place. Nothing is written when the entry does not match its
/// own digests; an output on disk that differs after the writes (a stale
/// extra file in an output directory, say) is an error too.
pub(crate) fn restore(spec: &CommandSpec, cached: &CommandOutput) -> Result<usize, String> {
    if !cached.captured {
        return Err(
            "the cache entry holds no output bytes (outputs over the size cap, or \
                    holding a symlink, are not captured)"
                .into(),
        );
    }
    let recorded: Vec<&str> = cached.outputs.iter().map(|o| o.path.as_str()).collect();
    if recorded != spec.outputs.iter().map(String::as_str).collect::<Vec<_>>() {
        return Err(format!(
            "the cache entry records outputs {recorded:?}, the node declares {:?}",
            spec.outputs
        ));
    }
    let digests: Vec<ContentHash> = cached
        .blobs
        .iter()
        .map(|blob| ContentHash::of_bytes(&blob.bytes))
        .collect();

    // Check every output against its recorded digest before writing.
    let mut directories = Vec::new();
    let mut owned = vec![false; cached.blobs.len()];
    for (output, declared) in cached.outputs.iter().zip(&spec.outputs) {
        let mut file = None;
        let mut inside = Vec::new();
        for (i, blob) in cached.blobs.iter().enumerate() {
            match owner_of(&blob.rel_path, declared)? {
                Some(Owner::File) => file = Some(i),
                Some(Owner::Inside(rel)) => inside.push((rel.to_string(), digests[i])),
                None => continue,
            }
            owned[i] = true;
        }
        let actual = match file {
            Some(i) if inside.is_empty() => digests[i].to_hex(),
            Some(_) => {
                return Err(format!(
                    "output {declared} is cached as a file and a directory"
                ));
            }
            None => {
                directories.push(spec.resolve(declared));
                dir_digest(&inside)
            }
        };
        if actual != output.sha256 {
            return Err(format!(
                "cached bytes of output {declared} do not match its recorded sha256"
            ));
        }
    }
    if let Some(stray) = owned.iter().position(|owned| !owned) {
        return Err(format!(
            "the cache entry holds {}, which is no declared output",
            cached.blobs[stray].rel_path
        ));
    }

    for dir in &directories {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    }
    for (blob, digest) in cached.blobs.iter().zip(&digests) {
        let dest = spec.resolve(&blob.rel_path);
        put_file(&dest, blob, *digest).map_err(|e| format!("write {}: {e}", dest.display()))?;
    }

    for (output, declared) in cached.outputs.iter().zip(&spec.outputs) {
        let path = spec.resolve(declared);
        let (_, on_disk) =
            super::stage::digest_output(&path).map_err(|e| format!("verify {declared}: {e}"))?;
        if on_disk != output.sha256 {
            return Err(format!(
                "restored output {declared} does not match its recorded sha256"
            ));
        }
    }
    Ok(cached.blobs.len())
}

/// Write `blob` to `dest` through a temp file and a rename, unless `dest`
/// already holds the same bytes with the same execute bit.
fn put_file(dest: &Path, blob: &OutputBlob, digest: ContentHash) -> std::io::Result<()> {
    if let Ok(meta) = std::fs::symlink_metadata(dest)
        && meta.is_file()
        && meta.len() == blob.bytes.len() as u64
        && normalise_mode(file_mode(&meta)) == blob.mode
        && ContentHash::hash_file(dest)? == digest
    {
        return Ok(());
    }
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let parent = dest.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let name = dest
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = parent.join(format!(
        ".{name}.blut-restore-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let written = (|| {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(&blob.bytes)?;
        drop(file);
        set_mode(&tmp, blob.mode)?;
        std::fs::rename(&tmp, dest)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
}

#[cfg(not(unix))]
fn set_mode(_path: &Path, _mode: u32) -> std::io::Result<()> {
    Ok(())
}

/// `<job_dir>/logs/<idx>-<stage>` for the stage directory the executor
/// passes a hit (`<job_dir>/stages/<idx>-<stage>`, or its
/// `.tmp-<idx>-<stage>-<key>` form).
fn hit_log_dir(stage_dir: &Path) -> Option<PathBuf> {
    let name = stage_dir.file_name()?.to_str()?;
    let job_dir = stage_dir.parent()?.parent()?;
    let name = match name.strip_prefix(".tmp-") {
        Some(rest) => match rest.rsplit_once('-') {
            Some((head, key)) if key.len() == 64 && key.chars().all(|c| c.is_ascii_hexdigit()) => {
                head
            }
            _ => rest,
        },
        None => name,
    };
    Some(job_dir.join("logs").join(name))
}

/// Write `cache_hit.json` (`{tier, restored}`) into the node's log directory.
/// Best effort: the hit stands when the record cannot be written.
pub(crate) fn record_hit(stage_dir: &Path, tier: Option<&str>, restored: usize) {
    let Some(dir) = hit_log_dir(stage_dir) else {
        tracing::warn!(
            "cache hit at {}: no log directory to record it in",
            stage_dir.display()
        );
        return;
    };
    let body = serde_json::json!({ "tier": tier, "restored": restored });
    let path = dir.join("cache_hit.json");
    let written = std::fs::create_dir_all(&dir)
        .and_then(|()| std::fs::write(&path, serde_json::to_vec_pretty(&body).unwrap_or_default()));
    if let Err(error) = written {
        tracing::warn!("write {}: {error}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::output::OutputFile;

    fn spec_in(dir: &Path) -> CommandSpec {
        CommandSpec::from_argv("n", vec!["true".into()], dir)
    }

    #[test]
    fn the_key_holds_cwd_relative_to_the_repository_root() {
        let td = tempfile::tempdir().unwrap();
        let (a, b) = (td.path().join("a"), td.path().join("b"));
        std::fs::create_dir_all(a.join(".git")).unwrap();
        std::fs::create_dir_all(a.join("x/y")).unwrap();
        std::fs::create_dir_all(b.join("x/y")).unwrap();
        std::fs::write(b.join(".git"), "gitdir: /elsewhere\n").unwrap();
        assert_eq!(repo_relative(&a).as_deref(), Some("."));
        assert_eq!(repo_relative(&a.join("x/y")).as_deref(), Some("x/y"));
        assert_eq!(repo_relative(&b.join("x/y")).as_deref(), Some("x/y"));
        assert_eq!(repo_relative(Path::new("x/y")), None, "relative");

        let key = |dir: &Path| cache_extras(&spec_in(dir)).key_args;
        let here = key(&a.join("x/y")).expect("inside a repository");
        assert_eq!(here.get("cwd"), None);
        assert_eq!(here["cwd_in_repo"], "x/y");
        assert_eq!(Some(here), key(&b.join("x/y")), "another checkout");
        assert_ne!(key(&a), key(&a.join("x/y")), "another directory");
    }

    #[test]
    fn outside_a_repository_the_key_keeps_the_absolute_cwd() {
        let td = tempfile::tempdir().unwrap();
        if repo_relative(td.path()).is_some() {
            // The temp dir is itself inside a repository: nothing to check.
            return;
        }
        assert_eq!(cache_extras(&spec_in(td.path())).key_args, None);
    }

    #[test]
    fn globs_are_refused_naming_the_deferral() {
        let td = tempfile::tempdir().unwrap();
        let spec = spec_in(td.path()).with_inputs(vec!["src/*.rs".into()]);
        let err = check_patterns(&spec).unwrap_err();
        assert!(
            err.contains("src/*.rs") && err.contains("deferred"),
            "{err}"
        );
        let spec = spec_in(td.path()).with_outputs(vec!["out/[ab].o".into()]);
        assert!(check_patterns(&spec).unwrap_err().contains("outputs"));
        assert!(check_patterns(&spec_in(td.path()).with_inputs(vec!["a.txt".into()])).is_ok());
    }

    #[test]
    fn env_values_key_by_digest_and_env_wins_over_env_pass() {
        let _lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        const VAR: &str = "BLUT_P143_CMD_ENV_DIGEST_TEST";
        let td = tempfile::tempdir().unwrap();
        let spec = spec_in(td.path()).with_env_pass(vec![VAR.into()]);
        // SAFETY: TEST_ENV_LOCK serializes env mutation in this crate.
        unsafe { std::env::remove_var(VAR) };
        let unset = cache_extras(&spec);
        assert_eq!(unset.env[VAR], UNSET);
        unsafe { std::env::set_var(VAR, "") };
        let empty = cache_extras(&spec);
        unsafe { std::env::set_var(VAR, "sentinel-value-143") };
        let set = cache_extras(&spec);
        unsafe { std::env::remove_var(VAR) };
        assert_ne!(unset.env[VAR], empty.env[VAR], "unset and empty differ");
        assert_ne!(empty.env[VAR], set.env[VAR]);
        assert_eq!(set.env[VAR].len(), 64);
        assert!(!format!("{set:?}").contains("sentinel-value-143"));

        let literal = spec
            .clone()
            .with_env([(VAR.to_string(), "literal".to_string())].into());
        assert_eq!(
            cache_extras(&literal).env[VAR],
            env_digest(VAR, "literal"),
            "the literal env value is the one the command sees"
        );
    }

    #[test]
    fn a_directory_input_digest_follows_paths_and_contents() {
        let td = tempfile::tempdir().unwrap();
        let dir = td.path().join("src");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.rs"), "a").unwrap();
        std::fs::write(dir.join("sub/b.rs"), "b").unwrap();
        let first = input_digest(&dir).unwrap();
        assert_eq!(input_digest(&dir).unwrap(), first, "stable");

        std::fs::write(dir.join("sub/b.rs"), "B").unwrap();
        let edited = input_digest(&dir).unwrap();
        assert_ne!(edited, first, "content");
        std::fs::write(dir.join("sub/b.rs"), "b").unwrap();
        assert_eq!(input_digest(&dir).unwrap(), first);

        std::fs::rename(dir.join("a.rs"), dir.join("c.rs")).unwrap();
        assert_ne!(input_digest(&dir).unwrap(), first, "path");
        std::fs::rename(dir.join("c.rs"), dir.join("a.rs")).unwrap();
        std::fs::create_dir(dir.join("empty")).unwrap();
        assert_ne!(input_digest(&dir).unwrap(), first, "an empty dir counts");

        let file = td.path().join("one.txt");
        std::fs::write(&file, "a").unwrap();
        assert_eq!(
            input_digest(&file).unwrap(),
            "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"
        );
        assert_eq!(
            input_digest(&td.path().join("absent")).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );
    }

    #[test]
    fn a_node_is_cacheable_only_with_outputs_and_existing_inputs() {
        let td = tempfile::tempdir().unwrap();
        std::fs::write(td.path().join("in.txt"), "x").unwrap();
        let base = spec_in(td.path()).with_inputs(vec!["in.txt".into()]);
        assert!(uncacheable_reason(&base).unwrap().contains("no outputs"));
        let with_out = base.clone().with_outputs(vec!["out.txt".into()]);
        assert_eq!(uncacheable_reason(&with_out), None);
        let missing = with_out
            .clone()
            .with_inputs(vec!["in.txt".into(), "gone.txt".into()]);
        assert!(uncacheable_reason(&missing).unwrap().contains("gone.txt"));
        let glob = with_out.with_inputs(vec!["*.txt".into()]);
        assert!(uncacheable_reason(&glob).unwrap().contains("glob"));
    }

    #[cfg(unix)]
    #[test]
    fn a_probe_keys_its_stdout_and_a_failed_probe_refuses_caching() {
        use std::os::unix::fs::PermissionsExt as _;
        let td = tempfile::tempdir().unwrap();
        let tool = td.path().join("tool");
        std::fs::write(&tool, "#!/bin/sh\necho tool 1.0\n").unwrap();
        std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        let spec = spec_in(td.path())
            .with_outputs(vec!["out".into()])
            .with_toolchain(vec!["./tool --version".into()]);
        let first = cache_extras(&spec).toolchain["./tool --version"].clone();
        let expected = ContentHash::of_bytes(b"tool 1.0\n").to_hex();
        assert_eq!(first, expected);
        assert!(cacheable(&spec));

        // A new program file (another size) is probed again.
        std::fs::write(&tool, "#!/bin/sh\necho tool 1.10\n").unwrap();
        let second = cache_extras(&spec).toolchain["./tool --version"].clone();
        assert_eq!(second, ContentHash::of_bytes(b"tool 1.10\n").to_hex());

        let broken = spec_in(td.path())
            .with_outputs(vec!["out".into()])
            .with_toolchain(vec!["./no-such-tool -V".into()]);
        assert_eq!(
            cache_extras(&broken).toolchain["./no-such-tool -V"],
            "failed"
        );
        let why = uncacheable_reason(&broken).unwrap();
        assert!(why.contains("./no-such-tool -V"), "{why}");

        let failing = spec_in(td.path())
            .with_outputs(vec!["out".into()])
            .with_toolchain(vec!["sh -c false".into()]);
        assert!(!cacheable(&failing));
    }

    /// Writes `files` (path, bytes, executable) under `root`.
    fn write_tree(root: &Path, files: &[(&str, &[u8], bool)]) {
        for (rel, bytes, exec) in files {
            let path = root.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, bytes).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mode = if *exec { 0o750 } else { 0o640 };
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).unwrap();
            }
            #[cfg(not(unix))]
            let _ = exec;
        }
    }

    /// The output the stage would record for `spec` right now.
    fn produced(spec: &CommandSpec, cap: u64) -> CommandOutput {
        let outputs = spec
            .outputs
            .iter()
            .map(|declared| {
                let (size, sha) = super::super::stage::digest_output(&spec.resolve(declared))
                    .expect("output exists");
                OutputFile::new(declared.clone(), size, sha)
            })
            .collect();
        let out = CommandOutput::new(0, "logs/0-command/attempt-1").with_outputs(outputs);
        match capture(spec, cap) {
            Ok(blobs) => out.with_blobs(blobs),
            Err(_) => out,
        }
    }

    #[test]
    fn captured_outputs_restore_byte_identical_with_their_modes() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path();
        write_tree(
            root,
            &[
                ("out.txt", b"alpha beta", false),
                ("dist/app", b"#!/bin/sh\n", true),
                ("dist/lib/x.js", b"x", false),
            ],
        );
        std::fs::create_dir_all(root.join("dist/empty")).unwrap();
        let spec = spec_in(root).with_outputs(vec!["out.txt".into(), "dist/".into()]);
        let cached = produced(&spec, MAX_CAPTURE_BYTES);
        assert!(cached.captured);
        let paths: Vec<&str> = cached.blobs.iter().map(|b| b.rel_path.as_str()).collect();
        assert_eq!(paths, ["dist/app", "dist/lib/x.js", "out.txt"]);

        std::fs::remove_file(root.join("out.txt")).unwrap();
        std::fs::remove_dir_all(root.join("dist")).unwrap();
        assert_eq!(restore(&spec, &cached), Ok(3));
        assert_eq!(std::fs::read(root.join("out.txt")).unwrap(), b"alpha beta");
        assert_eq!(std::fs::read(root.join("dist/lib/x.js")).unwrap(), b"x");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = |p: &str| {
                std::fs::metadata(root.join(p))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777
            };
            assert_eq!(mode("dist/app"), 0o755);
            assert_eq!(mode("out.txt"), 0o644);
        }
        let leftovers: Vec<_> = std::fs::read_dir(root)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains("blut-restore"))
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        // Restoring over identical outputs is a no-op that still succeeds.
        assert_eq!(restore(&spec, &cached), Ok(3));
    }

    #[test]
    fn a_mismatching_or_escaping_entry_writes_nothing() {
        let td = tempfile::tempdir().unwrap();
        let root = td.path();
        write_tree(root, &[("dist/a", b"a", false), ("out.txt", b"o", false)]);
        let spec = spec_in(root).with_outputs(vec!["out.txt".into(), "dist".into()]);
        let cached = produced(&spec, MAX_CAPTURE_BYTES);
        std::fs::remove_file(root.join("out.txt")).unwrap();

        let mut corrupt = cached.clone();
        let i = corrupt
            .blobs
            .iter()
            .position(|b| b.rel_path == "out.txt")
            .unwrap();
        corrupt.blobs[i].bytes = b"O".to_vec();
        let err = restore(&spec, &corrupt).unwrap_err();
        assert!(err.contains("out.txt") && err.contains("sha256"), "{err}");
        assert!(!root.join("out.txt").exists(), "nothing was written");

        let mut escaping = cached.clone();
        escaping
            .blobs
            .push(OutputBlob::new("dist/../evil", 0o644, b"e".to_vec()));
        assert!(restore(&spec, &escaping).unwrap_err().contains("leaves"));
        let mut stray = cached.clone();
        stray
            .blobs
            .push(OutputBlob::new("elsewhere", 0o644, b"e".to_vec()));
        assert!(
            restore(&spec, &stray)
                .unwrap_err()
                .contains("no declared output")
        );
        assert!(!root.join("evil").exists() && !root.join("elsewhere").exists());

        let other = spec_in(root).with_outputs(vec!["dist".into()]);
        assert!(restore(&other, &cached).unwrap_err().contains("declares"));

        // A stale extra file in an output directory fails the check after
        // the writes, so the node runs again.
        std::fs::write(root.join("dist/stale"), "s").unwrap();
        assert!(restore(&spec, &cached).unwrap_err().contains("dist"));
    }

    #[test]
    fn outputs_over_the_cap_are_not_captured_and_never_restore() {
        let td = tempfile::tempdir().unwrap();
        write_tree(td.path(), &[("big.bin", &[7u8; 4096], false)]);
        let spec = spec_in(td.path()).with_outputs(vec!["big.bin".into()]);
        let err = capture(&spec, 1024).unwrap_err();
        assert!(err.contains("over"), "{err}");
        let cached = produced(&spec, 1024);
        assert!(!cached.captured && cached.blobs.is_empty());
        assert!(
            restore(&spec, &cached)
                .unwrap_err()
                .contains("no output bytes")
        );
        assert!(capture(&spec, MAX_CAPTURE_BYTES).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_output_is_not_captured() {
        let td = tempfile::tempdir().unwrap();
        write_tree(td.path(), &[("dist/real", b"r", false)]);
        std::os::unix::fs::symlink("real", td.path().join("dist/link")).unwrap();
        let spec = spec_in(td.path()).with_outputs(vec!["dist".into()]);
        assert!(
            capture(&spec, MAX_CAPTURE_BYTES)
                .unwrap_err()
                .contains("symlink")
        );
    }

    #[test]
    fn the_hit_record_goes_to_the_node_log_directory() {
        let job = Path::new("/jobs/j1");
        assert_eq!(
            hit_log_dir(&job.join("stages/3-command")).unwrap(),
            job.join("logs/3-command")
        );
        let key = "ab".repeat(32);
        assert_eq!(
            hit_log_dir(&job.join(format!("stages/.tmp-0-command_gpu-{key}"))).unwrap(),
            job.join("logs/0-command_gpu")
        );

        let td = tempfile::tempdir().unwrap();
        let stage_dir = td.path().join("stages").join("2-command");
        record_hit(&stage_dir, Some("remote"), 4);
        let body: serde_json::Value = serde_json::from_slice(
            &std::fs::read(td.path().join("logs/2-command/cache_hit.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(body, serde_json::json!({"tier": "remote", "restored": 4}));
    }
}
