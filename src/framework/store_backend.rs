// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Pluggable cache store backends and the always-compiled conformance suite (#143, P143-cache).
//!
//! The node cache has local tiers (the job-local cache and, with
//! `--shared-cache`, the global one) and at most one remote tier, shared
//! between machines. A remote tier is a [`RemoteTier`]: a flat map from
//! content-addressed keys to bytes. A [`StoreBackend`] opens one from a
//! location such as `s3://bucket/runs` or `/srv/blut-cache`.
//!
//! Backends are registered in code (the charter forbids dynamic plugins):
//!
//! ```ignore
//! let mut reg = blut::framework::Catalog::new();
//! reg.register_store_backend(Box::new(MyBackend::default()));
//! ```
//!
//! `BLUT_REMOTE_CACHE` picks the backend by the location's scheme: a backend
//! registered for that scheme wins, then the built-in [`LocalDirBackend`] for
//! a plain path or a `file://` URL, then the engine's built-in `s3` support
//! (feature `s3`).
//!
//! The cache never trusts a tier: every read is checked against the address it
//! was read from, and a corrupt entry is deleted from the remote tier (or moved
//! to `quarantine/` in a local one) and treated as a miss. A tier therefore
//! needs no integrity checks of its own; [`conformance::run_conformance`] is
//! the contract a backend is tested against.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, anyhow, bail};

use crate::framework::cookbook::Catalog;
use crate::framework::object_store::BlockingObjectStore;

/// A remote cache tier: immutable bytes under content-addressed keys.
///
/// A key is what [`ObjectKey::relative_path`](crate::framework::object_store::ObjectKey::relative_path)
/// returns, `v1/<namespace>/<64 hex digits>`, for example
/// `v1/artifacts/9f86…`. A tier stores it as an opaque `/`-separated name
/// beneath the prefix it was opened with, and may refuse any other key with
/// [`std::io::ErrorKind::InvalidInput`].
///
/// The contract, which [`conformance::run_conformance`] checks:
/// - [`put_if_absent`](Self::put_if_absent) is atomic. Of several concurrent
///   writers of one key exactly one stores its bytes, and a reader sees
///   either nothing or the whole value, never part of it.
/// - A value never changes once stored. It can only be deleted.
/// - [`get`](Self::get) returns an error of kind
///   [`InvalidData`](std::io::ErrorKind::InvalidData) only when the stored
///   bytes failed the tier's own integrity check. The cache then deletes the
///   entry. Every other failure is a different kind, and the cache leaves the
///   entry alone.
pub trait RemoteTier: Send + Sync + std::fmt::Debug {
    /// The bytes stored under `key`, or `None` when there are none.
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>>;

    /// Store `bytes` under `key` unless something is stored there already.
    /// `Ok(true)` when this call stored them; `Ok(false)` when the key was
    /// present, in which case its bytes are left as they were.
    fn put_if_absent(&self, key: &str, bytes: &[u8]) -> std::io::Result<bool>;

    /// Whether anything is stored under `key`, without fetching it.
    fn exists(&self, key: &str) -> std::io::Result<bool>;

    /// Remove `key`. `Ok(true)` when it was there, `Ok(false)` when it was
    /// not. A tier that cannot delete returns
    /// [`Unsupported`](std::io::ErrorKind::Unsupported).
    fn delete(&self, key: &str) -> std::io::Result<bool>;

    /// Every stored key that starts with `prefix` (`""` lists them all), in
    /// any order.
    fn list_prefix(&self, prefix: &str) -> std::io::Result<Vec<String>>;
}

/// Opens [`RemoteTier`]s for one location scheme.
pub trait StoreBackend: Send + Sync {
    /// The scheme this backend serves, the part of a location before `://`,
    /// for example `s3`. Matched case-insensitively.
    fn scheme(&self) -> &str;

    /// Open the tier at `location` (the whole `BLUT_REMOTE_CACHE` value),
    /// with every key beneath `prefix` (for example `cache` or
    /// `cache/<tenant>`). Called once per launch, before any node runs.
    /// Credentials come from the environment, never from `location`, and the
    /// error must not repeat them.
    fn open(&self, location: &str, prefix: &str) -> anyhow::Result<Arc<dyn RemoteTier>>;
}

/// The built-in backend for a local or mounted directory: a plain path, or a
/// `file://` URL (`file:///srv/cache`, `file://localhost/srv/cache`).
///
/// The tier is a [`BlockingObjectStore`] over `<path>/<prefix>`, the same
/// layout `BLUT_REMOTE_CACHE=<dir>` has always used, so existing cache
/// directories keep working.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalDirBackend;

impl LocalDirBackend {
    /// The scheme of a `file://` URL. A location without a scheme is a path
    /// and goes to this backend too.
    pub const SCHEME: &'static str = "file";

    /// The backend.
    pub fn new() -> Self {
        Self
    }

    /// The directory `location` and `prefix` name, without creating it.
    pub fn root(location: &str, prefix: &str) -> anyhow::Result<PathBuf> {
        let base = match location.split_once("://") {
            None => PathBuf::from(location),
            Some((scheme, _)) if scheme.eq_ignore_ascii_case(Self::SCHEME) => {
                file_url_path(location)?
            }
            Some((scheme, _)) => {
                bail!("the local directory backend serves paths and file:// URLs, not {scheme}://")
            }
        };
        if base.as_os_str().is_empty() {
            bail!("the remote cache location is empty");
        }
        Ok(base.join(prefix))
    }

    /// The object store over [`root`](Self::root), creating the directory.
    pub(crate) fn open_store(location: &str, prefix: &str) -> anyhow::Result<BlockingObjectStore> {
        let root = Self::root(location, prefix)?;
        std::fs::create_dir_all(&root)
            .with_context(|| format!("create remote cache dir {}", root.display()))?;
        Ok(BlockingObjectStore::filesystem(root))
    }
}

impl StoreBackend for LocalDirBackend {
    fn scheme(&self) -> &str {
        Self::SCHEME
    }

    fn open(&self, location: &str, prefix: &str) -> anyhow::Result<Arc<dyn RemoteTier>> {
        Ok(Arc::new(Self::open_store(location, prefix)?))
    }
}

/// The path of a `file://` URL: an empty or `localhost` host, then an
/// absolute path, percent-decoded. A query or fragment is refused rather than
/// read as part of the path.
fn file_url_path(location: &str) -> anyhow::Result<PathBuf> {
    let rest = location
        .split_once("://")
        .map_or(location, |(_, rest)| rest);
    let (host, path) = match rest.find('/') {
        Some(slash) => rest.split_at(slash),
        None => (rest, ""),
    };
    if !(host.is_empty() || host.eq_ignore_ascii_case("localhost")) {
        bail!("a file:// URL must name a local path (an empty or localhost host), not host {host}");
    }
    if path.is_empty() {
        bail!("the file:// URL has no path");
    }
    if path.contains(['?', '#']) {
        bail!("a file:// URL takes no query or fragment; percent-encode `?` and `#` in the path");
    }
    let decoded = percent_decode(path)?;
    // `file:///C:/cache` names `C:/cache` on Windows.
    #[cfg(windows)]
    let decoded = match decoded.as_bytes() {
        [b'/', drive, b':', ..] if drive.is_ascii_alphabetic() => decoded[1..].to_string(),
        _ => decoded,
    };
    Ok(PathBuf::from(decoded))
}

fn percent_decode(text: &str) -> anyhow::Result<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let byte = bytes
                .get(i + 1..i + 3)
                .and_then(|pair| std::str::from_utf8(pair).ok())
                .and_then(|pair| u8::from_str_radix(pair, 16).ok())
                .ok_or_else(|| anyhow!("the file:// URL has a bad percent escape"))?;
            out.push(byte);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| anyhow!("the file:// URL does not decode to UTF-8"))
}

/// The scheme of a location: what precedes `://`, or `file` for a plain path.
pub(crate) fn scheme_of(location: &str) -> &str {
    location
        .split_once("://")
        .map_or(LocalDirBackend::SCHEME, |(scheme, _)| scheme)
}

/// Which backend serves a remote-cache location.
pub(crate) enum Dispatch<'a> {
    /// A backend registered for the location's scheme.
    Registered(&'a dyn StoreBackend),
    /// No registered backend, and the location is a path or a `file://` URL.
    LocalDir,
    /// Neither: the engine's built-in URL support decides (`s3` feature).
    Builtin,
}

/// Registered backends win, then the built-in local directory backend.
pub(crate) fn dispatch<'a>(reg: &'a Catalog, location: &str) -> Dispatch<'a> {
    let scheme = scheme_of(location);
    if let Some(backend) = reg.store_backend(scheme) {
        Dispatch::Registered(backend)
    } else if scheme.eq_ignore_ascii_case(LocalDirBackend::SCHEME) {
        Dispatch::LocalDir
    } else {
        Dispatch::Builtin
    }
}

/// The contract every [`StoreBackend`] is tested against. It is ordinary
/// library code, so a backend in another crate runs it from its own tests:
///
/// ```ignore
/// blut::framework::store_backend::conformance::run_conformance(&MyBackend::default(), "memory://")
///     .unwrap();
/// ```
pub mod conformance {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use async_trait::async_trait;
    use serde::{Deserialize, Serialize};

    use super::{RemoteTier, StoreBackend};
    use crate::framework::artifact::{Artifact, ArtifactContentId, ContentHash, InvocationKey};
    use crate::framework::cache::{CacheHandle, CacheTier};
    use crate::framework::error::StageError;
    use crate::framework::object_store::{BlockingObjectStore, ObjectKey};
    use crate::framework::resource::Resource;
    use crate::framework::stage::{ErasedArtifact, Stage, StageContext};

    /// Run every check against tiers `backend` opens at `location`. The suite
    /// writes beneath fresh prefixes `blut-conformance-<uuid>/<check>`, and
    /// deletes what it wrote when every check passes.
    ///
    /// It checks the scheme, a round trip, `put_if_absent` idempotence,
    /// concurrent writers of one key, `list_prefix`, `delete`, atomic
    /// visibility of a large value, prefix isolation, and that the cache layer
    /// rejects and deletes a corrupt payload read from the tier. The first
    /// failure is returned.
    pub fn run_conformance(backend: &dyn StoreBackend, location: &str) -> Result<(), String> {
        check_scheme(backend.scheme())?;
        let base = format!("blut-conformance-{}", uuid::Uuid::new_v4().simple());
        let mut opened: Vec<Arc<dyn RemoteTier>> = Vec::new();
        let mut open = |check: &str| -> Result<Arc<dyn RemoteTier>, String> {
            let prefix = format!("{base}/{check}");
            let tier = backend
                .open(location, &prefix)
                .map_err(|error| format!("open prefix {prefix}: {error:#}"))?;
            opened.push(tier.clone());
            Ok(tier)
        };
        round_trip(&*open("round-trip")?)?;
        put_if_absent_is_idempotent(&*open("put-if-absent")?)?;
        concurrent_writers_of_one_key(&*open("concurrent")?)?;
        list_prefix(&*open("list")?)?;
        delete(&*open("delete")?)?;
        atomic_visibility(&*open("visibility")?)?;
        let isolated_a = open("isolation-a")?;
        let isolated_b = open("isolation-b")?;
        prefixes_are_isolated(&*isolated_a, &*isolated_b)?;
        corrupt_payload_is_rejected(open("corrupt")?)?;
        for tier in opened {
            for key in tier.list_prefix("").unwrap_or_default() {
                let _ = tier.delete(&key);
            }
        }
        Ok(())
    }

    fn check_scheme(scheme: &str) -> Result<(), String> {
        let mut chars = scheme.chars();
        let valid = chars.next().is_some_and(|c| c.is_ascii_alphabetic())
            && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
        if valid {
            Ok(())
        } else {
            Err(format!("scheme {scheme:?} is not a URL scheme"))
        }
    }

    fn artifact_key(tag: &str) -> String {
        ObjectKey::Artifact(ArtifactContentId::from_digest(ContentHash::of_bytes(
            tag.as_bytes(),
        )))
        .relative_path()
    }

    fn record_key(tag: &str) -> String {
        ObjectKey::CacheInvocation(InvocationKey::from_digest(ContentHash::of_bytes(
            tag.as_bytes(),
        )))
        .relative_path()
    }

    /// `len` bytes that differ from one position to the next.
    fn pattern(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
            .collect()
    }

    fn expect<T: PartialEq + std::fmt::Debug>(
        what: &str,
        got: std::io::Result<T>,
        want: T,
    ) -> Result<(), String> {
        match got {
            Ok(got) if got == want => Ok(()),
            Ok(got) => Err(format!(
                "{what}: got {}, want {}",
                brief(&got),
                brief(&want)
            )),
            Err(error) => Err(format!("{what}: {error}")),
        }
    }

    /// Debug output cut short, so a mismatched payload does not flood the
    /// error.
    fn brief<T: std::fmt::Debug>(value: &T) -> String {
        let text = format!("{value:?}");
        let count = text.chars().count();
        if count > 120 {
            format!(
                "{}… ({count} chars)",
                text.chars().take(120).collect::<String>()
            )
        } else {
            text
        }
    }

    fn round_trip(tier: &dyn RemoteTier) -> Result<(), String> {
        let key = artifact_key("round-trip");
        let bytes = pattern(1031, 1);
        expect("get of an absent key", tier.get(&key), None)?;
        expect("exists of an absent key", tier.exists(&key), false)?;
        expect(
            "first put_if_absent",
            tier.put_if_absent(&key, &bytes),
            true,
        )?;
        expect("get after put", tier.get(&key), Some(bytes))?;
        expect("exists after put", tier.exists(&key), true)?;
        let empty = record_key("empty");
        expect(
            "put_if_absent of an empty value",
            tier.put_if_absent(&empty, &[]),
            true,
        )?;
        expect("get of an empty value", tier.get(&empty), Some(Vec::new()))
    }

    fn put_if_absent_is_idempotent(tier: &dyn RemoteTier) -> Result<(), String> {
        let key = record_key("idempotent");
        let first = pattern(257, 2);
        expect(
            "first put_if_absent",
            tier.put_if_absent(&key, &first),
            true,
        )?;
        expect(
            "put_if_absent of the same bytes again",
            tier.put_if_absent(&key, &first),
            false,
        )?;
        expect(
            "put_if_absent of different bytes",
            tier.put_if_absent(&key, &pattern(257, 3)),
            false,
        )?;
        expect(
            "get after the repeated puts (the first value stays)",
            tier.get(&key),
            Some(first),
        )
    }

    fn concurrent_writers_of_one_key(tier: &dyn RemoteTier) -> Result<(), String> {
        const WRITERS: usize = 8;
        let key = artifact_key("concurrent");
        let bytes = pattern(64 * 1024, 4);
        let barrier = std::sync::Barrier::new(WRITERS);
        let results: Vec<std::io::Result<bool>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..WRITERS)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        tier.put_if_absent(&key, &bytes)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err(std::io::Error::other("writer thread panicked")))
                })
                .collect()
        });
        let mut stored = 0;
        for result in results {
            match result {
                Ok(true) => stored += 1,
                Ok(false) => {}
                Err(error) => return Err(format!("a concurrent put_if_absent failed: {error}")),
            }
        }
        if stored != 1 {
            return Err(format!(
                "{stored} of {WRITERS} concurrent writers of one key reported storing it; \
                 exactly one must"
            ));
        }
        expect("get after concurrent writers", tier.get(&key), Some(bytes))
    }

    fn list_prefix(tier: &dyn RemoteTier) -> Result<(), String> {
        let artifacts: Vec<String> = ["a1", "a2", "a3"].map(artifact_key).to_vec();
        let records: Vec<String> = ["r1", "r2"].map(record_key).to_vec();
        for key in artifacts.iter().chain(&records) {
            expect(
                &format!("put_if_absent {key}"),
                tier.put_if_absent(key, key.as_bytes()),
                true,
            )?;
        }
        let sorted = |mut keys: Vec<String>| {
            keys.sort();
            keys
        };
        let all = sorted(artifacts.iter().chain(&records).cloned().collect());
        let listed = |prefix: &str| tier.list_prefix(prefix).map(sorted);
        expect("list_prefix(\"\")", listed(""), all.clone())?;
        expect("list_prefix(\"v1/\")", listed("v1/"), all)?;
        expect(
            "list_prefix(\"v1/artifacts/\")",
            listed("v1/artifacts/"),
            sorted(artifacts.clone()),
        )?;
        expect(
            "list_prefix(\"v1/art\")",
            listed("v1/art"),
            sorted(artifacts.clone()),
        )?;
        expect(
            "list_prefix(\"v1/cache-invocations/\")",
            listed("v1/cache-invocations/"),
            sorted(records),
        )?;
        expect(
            "list_prefix of one whole key",
            listed(&artifacts[0]),
            vec![artifacts[0].clone()],
        )?;
        expect(
            "list_prefix(\"v1/chunks/\")",
            listed("v1/chunks/"),
            Vec::new(),
        )?;
        expect("list_prefix(\"nothing/\")", listed("nothing/"), Vec::new())
    }

    fn delete(tier: &dyn RemoteTier) -> Result<(), String> {
        let key = artifact_key("delete");
        let bytes = pattern(99, 5);
        expect("put_if_absent", tier.put_if_absent(&key, &bytes), true)?;
        expect("delete of a stored key", tier.delete(&key), true)?;
        expect("get after delete", tier.get(&key), None)?;
        expect("exists after delete", tier.exists(&key), false)?;
        expect("delete of an absent key", tier.delete(&key), false)?;
        expect(
            "put_if_absent after delete",
            tier.put_if_absent(&key, &bytes),
            true,
        )?;
        expect("get after the second put", tier.get(&key), Some(bytes))
    }

    /// Readers polling while a large value is written see nothing, then all
    /// of it.
    fn atomic_visibility(tier: &dyn RemoteTier) -> Result<(), String> {
        let key = artifact_key("visibility");
        let bytes = pattern(4 * 1024 * 1024, 6);
        let written = AtomicBool::new(false);
        let poll = || -> Result<(), String> {
            loop {
                let done = written.load(Ordering::SeqCst);
                let present = tier
                    .exists(&key)
                    .map_err(|error| format!("exists while writing: {error}"))?;
                match tier.get(&key) {
                    Ok(Some(seen)) if seen == bytes => return Ok(()),
                    Ok(Some(seen)) => {
                        return Err(format!(
                            "a reader saw {} of {} bytes while the value was written",
                            seen.len(),
                            bytes.len()
                        ));
                    }
                    Ok(None) if present => {
                        return Err("exists reported the key before get could read it".into());
                    }
                    Ok(None) if done => {
                        return Err("the written value never became visible".into());
                    }
                    Ok(None) => std::thread::sleep(std::time::Duration::from_millis(1)),
                    Err(error) => return Err(format!("get while writing: {error}")),
                }
            }
        };
        let (write, reads) = std::thread::scope(|scope| {
            let readers: Vec<_> = (0..2).map(|_| scope.spawn(poll)).collect();
            let write = tier.put_if_absent(&key, &bytes);
            written.store(true, Ordering::SeqCst);
            let reads: Vec<Result<(), String>> = readers
                .into_iter()
                .map(|reader| {
                    reader
                        .join()
                        .unwrap_or_else(|_| Err("reader thread panicked".into()))
                })
                .collect();
            (write, reads)
        });
        expect("put_if_absent of a large value", write, true)?;
        reads.into_iter().collect()
    }

    fn prefixes_are_isolated(a: &dyn RemoteTier, b: &dyn RemoteTier) -> Result<(), String> {
        let key = artifact_key("isolation");
        expect(
            "put_if_absent under prefix a",
            a.put_if_absent(&key, b"a"),
            true,
        )?;
        expect("get under prefix b", b.get(&key), None)?;
        expect("exists under prefix b", b.exists(&key), false)?;
        expect("list_prefix under prefix b", b.list_prefix(""), Vec::new())
    }

    /// Write an entry through the cache, flip one byte of its stored payload,
    /// and require that a cold cache neither serves it nor leaves it in the
    /// tier or in its own local tier.
    fn corrupt_payload_is_rejected(tier: Arc<dyn RemoteTier>) -> Result<(), String> {
        let scratch = tempfile::tempdir().map_err(|error| format!("scratch dir: {error}"))?;
        let root = scratch.path();
        let producer = root.join("producer");
        let body = pattern(64 * 1024, 7);
        let path = producer.join("probe.bin");
        std::fs::create_dir_all(&producer)
            .and_then(|()| std::fs::write(&path, &body))
            .map_err(|error| format!("write the probe file: {error}"))?;
        let content_hash =
            ContentHash::hash_file(&path).map_err(|error| format!("hash the probe: {error}"))?;
        let artifact = ErasedArtifact::from_typed(&Probe { path, content_hash })
            .map_err(|error| format!("encode the probe: {error}"))?;
        let key = InvocationKey::from_digest(ContentHash::of_bytes(b"blut store conformance"));
        let custody = scratch_custody(&root.join("blut-conformance"))?;
        let handle = |dir: &str| {
            CacheHandle::job_local(root.join(dir))
                .with_remote_tier(tier.clone())
                .with_custody(custody.clone())
        };

        let content_id = handle("writer")
            .insert(key, &ProbeStage, &artifact, &producer)
            .map_err(|error| format!("cache insert through the tier: {error}"))?;
        let hit = handle("reader")
            .lookup(key, &ProbeStage, &root.join("consumer"))
            .ok_or("a cold cache missed an entry the tier holds")?;
        if hit.tier != CacheTier::Remote {
            return Err(format!("a hit from the tier reports tier {}", hit.tier));
        }
        let restored: Probe = hit
            .artifact
            .into_typed()
            .map_err(|error| format!("decode the hit: {error}"))?;
        if std::fs::read(&restored.path).ok() != Some(body) {
            return Err("a hit from the tier restored different bytes".into());
        }

        // The object's last byte is in its packed file body.
        let object = ObjectKey::Artifact(content_id).relative_path();
        let mut stored = tier
            .get(&object)
            .map_err(|error| format!("get the stored object: {error}"))?
            .ok_or("the cache insert did not write the object through to the tier")?;
        let last = stored.last_mut().ok_or("the stored object is empty")?;
        *last ^= 0xFF;
        expect(
            "delete the object to corrupt it",
            tier.delete(&object),
            true,
        )?;
        expect(
            "put_if_absent of the corrupted object",
            tier.put_if_absent(&object, &stored),
            true,
        )?;
        if handle("cold")
            .lookup(key, &ProbeStage, &root.join("cold-consumer"))
            .is_some()
        {
            return Err("the cache served a payload whose bytes were changed in the tier".into());
        }
        expect(
            "exists of the corrupt object after the cache rejected it",
            tier.exists(&object),
            false,
        )?;
        let local = BlockingObjectStore::filesystem(root.join("cold"));
        if local
            .contains(ObjectKey::Artifact(content_id))
            .unwrap_or(true)
        {
            return Err("the corrupt object was left in the cold local cache".into());
        }
        Ok(())
    }

    /// The kit's own launch, a job in `job_dir` with no inputs, recorded
    /// Open as a launch that uses a remote tier is: a cache with no
    /// recorded custody uses none (docs/EXPORT_BOUNDARY.md §10).
    fn scratch_custody(
        job_dir: &std::path::Path,
    ) -> Result<Arc<crate::custody::gate::RunCustody>, String> {
        let launch = crate::custody::gate::JudgedLaunch::judge_by(
            Arc::new(NoInputs),
            "blut-conformance",
            job_dir,
            &crate::tenant::Tenant::default(),
            crate::custody::LaunchInputs::default(),
            None,
            &[],
        );
        let index = crate::lineage_db::LineageDb::empty()
            .map_err(|error| format!("a lineage index in memory: {error}"))?;
        launch
            .record_in(&index)
            .map_err(|error| format!("record the kit's custody: {error}"))?;
        Ok(launch.run_custody())
    }

    /// Judges the kit's launch, which has no inputs: Open while it has
    /// none, as the boundary's judge finds it.
    #[derive(Debug)]
    struct NoInputs;

    impl crate::custody::gate::LaunchJudge for NoInputs {
        fn judge(
            &self,
            _: &crate::custody::judge::JudgeBase<'_>,
            inputs: &crate::custody::LaunchInputs,
            _: &crate::tenant::Tenant,
        ) -> crate::custody::Judgement {
            let verdict = if inputs.values.is_empty() {
                crate::custody::Verdict::Open
            } else {
                crate::custody::Verdict::Restricted(Vec::new())
            };
            crate::custody::Judgement {
                verdict,
                grants: Vec::new(),
                reads: Vec::new(),
                leaves: Default::default(),
            }
        }

        fn judged_env(&self) -> crate::error::Result<Vec<String>> {
            Ok(Vec::new())
        }

        fn restriction_epoch(&self) -> Option<crate::custody::gate::RestrictionEpoch> {
            Some(crate::custody::gate::RestrictionEpoch {
                registry: crate::custody::gate::StoreEpoch::Absent,
                models: crate::custody::gate::StoreEpoch::Absent,
            })
        }
    }

    /// A file-backed artifact, so the stored payload has a packed file body.
    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Probe {
        path: PathBuf,
        content_hash: ContentHash,
    }

    impl Artifact for Probe {
        const KIND: &'static str = "blut.store-conformance.probe";
        const SCHEMA: u32 = 1;

        fn content_hash(&self) -> ContentHash {
            self.content_hash
        }

        fn primary_path(&self) -> &Path {
            &self.path
        }
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
    struct ProbeArgs {}

    /// Only its identity is used: the suite inserts and looks up its output.
    struct ProbeStage;

    #[async_trait]
    impl Stage for ProbeStage {
        const NAME: &'static str = "blut_store_conformance_probe";
        const SCHEMA: u32 = 1;
        const RESOURCES: &'static [Resource] = &[];
        type Input = ();
        type Output = Probe;
        type Args = ProbeArgs;

        async fn run(
            &self,
            _ctx: &StageContext,
            _input: (),
            _args: &ProbeArgs,
        ) -> Result<Probe, StageError> {
            Err(StageError::BadInput(
                "the store conformance stage is never run".into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framework::artifact::{ArtifactContentId, ContentHash};
    use crate::framework::object_store::ObjectKey;

    /// Serves `scheme` by opening the local directory after `://`.
    struct Named(&'static str);

    impl StoreBackend for Named {
        fn scheme(&self) -> &str {
            self.0
        }
        fn open(&self, location: &str, prefix: &str) -> anyhow::Result<Arc<dyn RemoteTier>> {
            let path = location
                .split_once("://")
                .map_or(location, |(_, path)| path);
            LocalDirBackend.open(path, prefix)
        }
    }

    fn served_by(reg: &Catalog, location: &str) -> Option<String> {
        match dispatch(reg, location) {
            Dispatch::Registered(backend) => Some(backend.scheme().to_string()),
            Dispatch::LocalDir => Some("<local-dir>".into()),
            Dispatch::Builtin => None,
        }
    }

    #[test]
    fn store_backend_dispatch_prefers_registered_then_local_dir_then_builtin() {
        let mut reg = Catalog::new();
        let local = Some("<local-dir>");
        assert_eq!(served_by(&reg, "/srv/cache").as_deref(), local);
        assert_eq!(served_by(&reg, "file:///srv/cache").as_deref(), local);
        assert_eq!(served_by(&reg, "FILE:///srv/cache").as_deref(), local);
        assert_eq!(served_by(&reg, "s3://bucket/runs"), None);
        assert_eq!(served_by(&reg, "mem://x"), None);

        reg.register_store_backend(Box::new(Named("mem")));
        reg.register_store_backend(Box::new(Named("s3")));
        assert_eq!(served_by(&reg, "mem://x").as_deref(), Some("mem"));
        assert_eq!(served_by(&reg, "S3://bucket").as_deref(), Some("s3"));
        assert_eq!(served_by(&reg, "/srv/cache").as_deref(), local);

        reg.register_store_backend(Box::new(Named("file")));
        assert_eq!(served_by(&reg, "/srv/cache").as_deref(), Some("file"));
        assert_eq!(
            served_by(&reg, "file:///srv/cache").as_deref(),
            Some("file")
        );
    }

    #[test]
    fn store_backend_last_registration_of_a_scheme_wins() {
        struct Tagged(&'static str);
        impl StoreBackend for Tagged {
            fn scheme(&self) -> &str {
                "mem"
            }
            fn open(&self, _: &str, _: &str) -> anyhow::Result<Arc<dyn RemoteTier>> {
                bail!("{}", self.0)
            }
        }
        let mut reg = Catalog::new();
        reg.register_store_backend(Box::new(Tagged("first")));
        reg.register_store_backend(Box::new(Tagged("second")));
        let backend = reg.store_backend("MEM").expect("registered");
        let error = backend.open("mem://x", "cache").unwrap_err();
        assert_eq!(error.to_string(), "second");
    }

    #[test]
    fn store_backend_local_dir_reads_paths_and_file_urls() {
        let root = |location: &str| LocalDirBackend::root(location, "cache");
        assert_eq!(
            root("/srv/blut").unwrap(),
            PathBuf::from("/srv/blut").join("cache")
        );
        #[cfg(unix)]
        {
            assert_eq!(
                root("file:///srv/blut").unwrap(),
                PathBuf::from("/srv/blut/cache")
            );
            assert_eq!(
                root("file://localhost/srv/blut").unwrap(),
                PathBuf::from("/srv/blut/cache")
            );
            assert_eq!(
                root("file:///srv/with%20space").unwrap(),
                PathBuf::from("/srv/with space/cache")
            );
        }
        for bad in [
            "file://otherhost/srv",
            "file://",
            "file:///srv?x=1",
            "file:///srv/%zz",
            "s3://bucket",
            "",
        ] {
            assert!(root(bad).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn store_backend_local_dir_opens_under_the_prefix() {
        let td = tempfile::tempdir().unwrap();
        let tier = LocalDirBackend::new()
            .open(td.path().to_str().unwrap(), "cache/tenant")
            .unwrap();
        let key = ObjectKey::Artifact(ArtifactContentId::from_digest(ContentHash::of_bytes(b"k")))
            .relative_path();
        assert!(tier.put_if_absent(&key, b"payload").unwrap());
        assert!(td.path().join("cache/tenant").join(&key).is_file());
        assert_eq!(tier.list_prefix("").unwrap(), vec![key]);
    }

    #[test]
    fn store_backend_object_store_tier_maps_errors_by_kind() {
        let td = tempfile::tempdir().unwrap();
        let store = BlockingObjectStore::filesystem(td.path());
        let tier: &dyn RemoteTier = &store;
        let name = ObjectKey::Artifact(ArtifactContentId::from_digest(ContentHash::of_bytes(
            b"mapped",
        )))
        .relative_path();

        for bad in [
            "",
            "v1/artifacts",
            "v1/nope/00",
            "v2/artifacts/00",
            "v1/artifacts/zz",
        ] {
            let error = tier.get(bad).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{bad}");
        }

        assert!(tier.put_if_absent(&name, b"first").unwrap());
        assert!(
            !tier.put_if_absent(&name, b"second").unwrap(),
            "different bytes under a present key leave it as it was"
        );
        assert_eq!(tier.get(&name).unwrap().as_deref(), Some(&b"first"[..]));

        let path = td.path().join(&name);
        let mut raw = std::fs::read(&path).unwrap();
        *raw.last_mut().unwrap() ^= 0xFF;
        std::fs::write(&path, raw).unwrap();
        let error = tier.get(&name).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
    }

    #[test]
    fn store_backend_conformance_passes_for_the_local_dir_backend() {
        let td = tempfile::tempdir().unwrap();
        conformance::run_conformance(&LocalDirBackend::new(), td.path().to_str().unwrap()).unwrap();
    }
}
