// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Stage output cache.
//!
//! Skips re-execution of a stage when the inputs + args + stage
//! identity match a previous run's cached output. Per-job by
//! default; the
//! `--shared-cache` flag (commit 5) flips lookup to the global
//! cache at `~/.cache/blut/train-cache/` first, then job-local.
//!
//! Cache key formula:
//!
//! ```text
//! sha256(
//!   b"blut.cache.v2" ‖ 0x00 ‖
//!   stage_name (as bytes) ‖ 0x00 ‖
//!   stage_schema (LE u32) ‖
//!   input_content_hash (32 bytes) ‖
//!   code_sha_len (LE u64) ‖ code_sha ‖
//!   canonical(args_json)
//! )
//! ```
//!
//! `canonical(args_json)` = serde_json with object keys sorted
//! lexicographically. Field reorder doesn't invalidate; rename
//! does (semantic change). Test-covered.
//!
//! Cache roots contain two disjoint namespaces:
//!
//! - `v1/cache-invocations/<InvocationKey>` maps one invocation to a
//!   [`ArtifactContentId`] plus the expected artifact kind/schema.
//! - `v1/artifacts/<ArtifactContentId>` owns the canonical payload, portable
//!   handle, integrity metadata, and validation material.
//!
//! A lookup is not a metadata read. It restores and independently validates the
//! object beneath the consumer's stage directory before returning a handle.
//! Pre-A09 `<key>/output.bin` entries intentionally cold-miss: cache data is
//! non-authoritative and cannot be migrated safely because it owns no payload.
//!
//! Tiers (#143): lookups search the local tiers (global first with
//! `--shared-cache`, then job-local), then the remote tier, a
//! [`RemoteTier`] opened by a store backend
//! ([`crate::framework::store_backend`]). A hit records the tier that served
//! it ([`CacheTier`]).
//!
//! Corrupt entries: every read is checked against the address it was read
//! from. An invocation record must decode and name the key it is stored under;
//! a content object must decode, name its content id, and restore with its
//! recomputed hashes matching. An entry that fails is a miss, and it is taken
//! out of the way so the rerun can publish a fresh one: a local entry is moved
//! to `<cache_root>/quarantine/<id>-<unix_ms>` (kept for inspection; safe to
//! delete), a remote one is deleted when the tier allows it, and either way
//! `quarantined corrupt cache entry <id>` is logged, without the payload.
//! When the object is the corrupt part, the invocation record that pointed at
//! it is dropped as well.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bincode::Options;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::framework::artifact::{ArtifactContentId, ContentHash, InvocationKey};
use crate::framework::artifact_store::{ArtifactRole, StoredArtifact, capture, restore};
use crate::framework::object_store::{
    BlockingObjectStore, MAX_OBJECT_SIZE, ObjectKey, ObjectNamespace,
};
use crate::framework::stage::{ErasedArtifact, StageDyn};
use crate::framework::store_backend::RemoteTier;

mod proof;
mod prune;
mod record;
mod seal;

use proof::*;
use record::*;

pub use proof::CacheProof;
pub use prune::{PruneReport, lru_prune, lru_prune_protected};

/// The version of an invocation record that names no writer.
const CACHE_RECORD_VERSION: u16 = 1;
/// The version of an invocation record that names its writer
/// ([`CacheWriter`]) and carries its seal ([`seal`]): every entry of an
/// Open partition and of the remote tier. Version 2 named a writer with no
/// seal, and is never taken.
const CACHE_RECORD_VERSION_WRITER: u16 = 3;
/// Directory under a local cache root that corrupt entries are moved to.
const QUARANTINE_DIR: &str = "quarantine";
/// Bound on an artifact manifest. An inline artifact's payload is part of
/// its manifest, and a command node's output carries up to 256 MiB of
/// captured output bytes inline (#143), so the bound is 16 MiB above that.
pub(crate) const MAX_CACHE_MANIFEST_BYTES: u64 = 272 * 1024 * 1024;
const MAX_CACHE_RECORD_BYTES: u64 = 1024 * 1024;
const MAX_CACHE_PROOF_BYTES: u64 = 1024 * 1024;

/// An invocation record (`v1/cache-invocations/<key>`): the content object
/// an invocation's output is, its output contract, and in an Open partition
/// or the remote tier the job that wrote it. Version 1 names no writer;
/// version 2 does, as part of the record, so an entry's writer is never
/// replaced without its record (docs/EXPORT_BOUNDARY.md §10).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheRecord {
    pub version: u16,
    pub invocation_key: InvocationKey,
    pub content_id: ArtifactContentId,
    pub kind: String,
    pub schema: u32,
    pub writer: Option<CacheWriter>,
    /// The seal of a record that names its writer, by the key of the
    /// writer's host ([`seal`]).
    pub seal: Option<seal::Seal>,
}

impl CacheRecord {
    /// The record of `key` for the content `manifest` names, by `writer`.
    fn of(
        key: InvocationKey,
        manifest: &crate::framework::artifact_store::ArtifactManifest,
        writer: Option<CacheWriter>,
    ) -> Self {
        Self {
            version: if writer.is_some() {
                CACHE_RECORD_VERSION_WRITER
            } else {
                CACHE_RECORD_VERSION
            },
            invocation_key: key,
            content_id: manifest.content_id,
            kind: manifest.kind.clone(),
            schema: manifest.schema,
            writer,
            seal: None,
        }
    }

    /// This record, sealed by `key` when it names a writer.
    fn sealed(mut self, key: Option<&seal::SealKey>) -> Self {
        self.seal = key.and_then(|key| seal::seal(key, &self));
        self
    }
}

/// The job that wrote an entry of an Open partition or of the remote tier
/// (docs/EXPORT_BOUNDARY.md §10). A lookup takes the entry only on the
/// writer's own host, while that job is effectively Open and its custody
/// record is the one it wrote with.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheWriter {
    /// The host whose jobs directory holds the job.
    pub host: String,
    /// The job.
    pub job: String,
    /// The SHA-256 (hex) of the job's `custody.json`.
    pub record: String,
}

/// Canonical object and invocation bytes held until optional execution commits.
pub(crate) struct OptionalCacheWrite {
    key: InvocationKey,
    pub(crate) content_id: ArtifactContentId,
    object_bytes: Vec<u8>,
    /// The record the remote tier is given, naming its writer; `None` when
    /// the job was not Open as it wrote.
    remote_record_bytes: Option<Vec<u8>>,
}

#[cfg(test)]
type OptionalLocalInsertHook = std::sync::Arc<dyn Fn(&Path) + Send + Sync>;

#[cfg(test)]
fn optional_local_insert_hook() -> &'static std::sync::Mutex<Option<OptionalLocalInsertHook>> {
    static HOOK: std::sync::OnceLock<std::sync::Mutex<Option<OptionalLocalInsertHook>>> =
        std::sync::OnceLock::new();
    HOOK.get_or_init(|| std::sync::Mutex::new(None))
}

#[cfg(test)]
pub(crate) fn set_optional_local_insert_hook(hook: Option<OptionalLocalInsertHook>) {
    *optional_local_insert_hook()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = hook;
}

#[cfg(test)]
fn run_optional_local_insert_hook(path: &Path) {
    let hook = optional_local_insert_hook()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    if let Some(hook) = hook {
        hook(path);
    }
}

/// Per-job + (commit-5) global + (Tier-4) remote cache handle.
#[derive(Clone, Debug)]
pub struct CacheHandle {
    pub job_local: PathBuf,
    pub global: Option<PathBuf>,
    /// Optional content-addressed REMOTE tier (ADR 0067 T4.2): checked LAST on
    /// lookup (after the local dirs), and — on a remote hit — written through
    /// to the active local write target so the entry is a real local `CacheHit`.
    /// `insert` writes through to it too (best-effort). A shared cache across
    /// machines / pods. Ignored when [`remote_tier`](Self::remote_tier) is set.
    pub remote: Option<BlockingObjectStore>,
    /// The remote tier as a store backend opened it (#143). When set it is the
    /// remote tier, and [`remote`](Self::remote) is not consulted.
    pub remote_tier: Option<Arc<dyn RemoteTier>>,
    /// The launch's custody, which partitions the shared tiers
    /// (docs/EXPORT_BOUNDARY.md §10, [`with_custody`](Self::with_custody)).
    /// `None` (a library caller that recorded no launch) keeps the global
    /// cache's unpartitioned layout, which no Open launch reads, and uses no
    /// remote tier.
    pub(crate) custody: Option<Arc<crate::custody::gate::RunCustody>>,
}

/// The folder under a global cache root that holds its custody partitions.
const CUSTODY_PARTITIONS: &str = "custody-v2";
/// The prefix, under a remote tier's own, of the Open partition a launch
/// opens its tier at (`cli::recipe::remote_cache`): only an Open launch
/// attaches the tier, and an entry written before the partition existed is
/// never read.
pub(crate) const OPEN_REMOTE_PARTITION: &str = "custody-v2/open";

impl CacheHandle {
    /// Construct a per-job cache handle.
    pub fn job_local(path: PathBuf) -> Self {
        Self {
            job_local: path,
            global: None,
            remote: None,
            remote_tier: None,
            custody: None,
        }
    }

    /// Promote this handle to the `--shared-cache` shape: global
    /// cache is checked FIRST on lookup; writes go to the global
    /// cache so future jobs benefit too.
    pub fn with_global(self, global: PathBuf) -> Self {
        Self {
            global: Some(global),
            ..self
        }
    }

    /// Namespace the GLOBAL cache tier by tenant (ADR 0096). The tenant is a path
    /// PREFIX on the store — the ADR-0078 key algorithm is unchanged, so two
    /// tenants get DISJOINT global roots (neither reads the other's entries) while
    /// a graph's fingerprint stays byte-identical across tenants. The `default`
    /// tenant is the flat store, so this is a NO-OP then (single-tenant and every
    /// existing cache path are byte-identical). `job_local` is per-job and already
    /// isolated, so it is left untouched.
    pub fn with_tenant(mut self, tenant: &crate::tenant::Tenant) -> Self {
        if !tenant.is_default() {
            self.global = self.global.map(|g| g.join(tenant.as_path()));
        }
        self
    }

    /// Attach a content-addressed remote tier (a shared object store / RWX
    /// PVC). Checked after the local dirs on lookup; written through on
    /// insert; used only while the launch's custody is Open
    /// ([`with_custody`](Self::with_custody)).
    pub fn with_remote(self, remote: BlockingObjectStore) -> Self {
        Self {
            remote: Some(remote),
            ..self
        }
    }

    /// Attach a remote tier a store backend opened (#143). It takes the place
    /// of any [`with_remote`](Self::with_remote) store: checked after the
    /// local dirs on lookup, written through on insert, and used only while
    /// the launch's custody is Open ([`with_custody`](Self::with_custody)).
    pub fn with_remote_tier(self, tier: Arc<dyn RemoteTier>) -> Self {
        Self {
            remote_tier: Some(tier),
            ..self
        }
    }

    /// Partition the shared tiers by the launch's custody `run`
    /// (docs/EXPORT_BOUNDARY.md §10), as it is at each lookup and insert:
    ///
    /// - the global cache is `<global>/custody-v2/open` while the job is
    ///   Open and `<global>/custody-v2/restricted` once it is not (a
    ///   tightened job writes to `restricted` from then on). `global` is
    ///   already the tenant's ([`with_tenant`](Self::with_tenant)). Each
    ///   `open` entry's invocation record names the job that wrote it
    ///   ([`CacheWriter`]), and a lookup takes it only while that job is
    ///   effectively Open, on its own host;
    /// - the remote tier is used only while the job is Open (the launch
    ///   opens it at the Open partition, `custody-v2/open`), and its
    ///   entries name their writer the same way.
    pub fn with_custody(self, run: Arc<crate::custody::gate::RunCustody>) -> Self {
        Self {
            custody: Some(run),
            ..self
        }
    }

    /// The custody partition the shared tiers use now: `None` without one,
    /// else whether the job is Open.
    fn partition(&self) -> Option<(bool, &crate::custody::gate::RunCustody)> {
        self.custody.as_deref().map(|run| (run.is_open(), run))
    }

    /// The global cache root lookups and inserts use now, and whether it is
    /// an Open partition (whose entries record their writer).
    fn global_root(&self) -> Option<(PathBuf, bool)> {
        let global = self.global.as_ref()?;
        Some(match self.partition() {
            None => (global.clone(), false),
            Some((open, _)) => {
                let side = if open { "open" } else { "restricted" };
                (global.join(CUSTODY_PARTITIONS).join(side), open)
            }
        })
    }

    /// The remote tier lookups and inserts use: `remote_tier`, else
    /// `remote`, and only while the launch's recorded custody is Open
    /// (docs/EXPORT_BOUNDARY.md §10). A handle with no custody (a library
    /// caller that recorded no launch) is Restricted (O8): the shared
    /// remote tier is off this machine, so it neither reads nor writes it.
    fn remote_view(&self) -> Option<&dyn RemoteTier> {
        let tier: &dyn RemoteTier = match (&self.remote_tier, &self.remote) {
            (Some(tier), _) => tier.as_ref(),
            (None, Some(store)) => store,
            (None, None) => return None,
        };
        match self.partition() {
            Some((true, _)) => Some(tier),
            None | Some((false, _)) => None,
        }
    }

    /// The remote tier a write sends to: [`remote_view`](Self::remote_view),
    /// after the job's custody is asked again right before anything leaves
    /// ([`check_before_leaving`](crate::custody::gate::RunCustody::check_before_leaving)):
    /// the restriction epoch is read and the job judged again when it moved,
    /// so a registry change since the node started withholds the write
    /// (docs/EXPORT_BOUNDARY.md §4.2, §10).
    fn remote_write_view(&self) -> Option<&dyn RemoteTier> {
        self.remote_view()?;
        if !self.custody.as_deref()?.check_before_leaving() {
            return None;
        }
        self.remote_view()
    }

    /// The writer this job names in what it writes now: `None` unless it is
    /// effectively Open with a custody record.
    fn own_writer(&self) -> Option<CacheWriter> {
        let run = self.custody.as_deref()?;
        if !run.is_open() {
            return None;
        }
        // A job that cannot seal what it writes names no writer.
        self.seal_key(true)?;
        Some(CacheWriter {
            host: crate::host_identity::hostname(),
            job: run.job_id().to_string(),
            record: run.record_digest()?,
        })
    }

    /// The seal key of the jobs directory this job's is in, made on first
    /// use when `create` ([`seal::key`]).
    fn seal_key(&self, create: bool) -> Option<seal::SealKey> {
        seal::key(self.custody.as_deref()?.job_dir().parent()?, create)
    }

    /// Whether the entry `record` names may be taken now: it names a writer
    /// of its own host (whose jobs directory is beside this job's), sealed
    /// by that host's key, and that job is effectively Open with the
    /// custody record it wrote with. A handle with no custody takes none.
    fn writer_accepted(&self, record: &CacheRecord) -> bool {
        let (Some(run), Some(writer)) = (self.custody.as_deref(), record.writer.as_ref()) else {
            return false;
        };
        writer.host == crate::host_identity::hostname()
            && self
                .seal_key(false)
                .is_some_and(|key| seal::verify(&key, record))
            && run.writer_open(&writer.job, &writer.record)
    }

    /// Whether a lookup of a tier (an Open partition when `open`) takes the
    /// entry `record`: one that names a writer only while
    /// [`writer_accepted`](Self::writer_accepted); in an Open partition one
    /// that names none never.
    fn takes(&self, open: bool, record: &CacheRecord) -> bool {
        match record.writer {
            Some(_) => self.writer_accepted(record),
            None => !open,
        }
    }

    /// Publish the invocation record `bytes` of `key`, naming `content_id`,
    /// in `store`, an Open partition when `open`. There an entry already
    /// published whose writer is not taken ([`takes`](Self::takes)), or
    /// that does not decode, is removed first: its writer is never replaced
    /// without its record. One whose writer is taken stays: the same content
    /// is published already, other content is a conflict.
    fn publish_record(
        &self,
        store: &BlockingObjectStore,
        open: bool,
        key: InvocationKey,
        content_id: ArtifactContentId,
        bytes: &[u8],
    ) -> std::io::Result<()> {
        let record_key = ObjectKey::CacheInvocation(key);
        if !open {
            return put_local_repairing_corrupt(store, record_key, bytes);
        }
        let error = match store.put(record_key, bytes) {
            Ok(_) => return Ok(()),
            Err(
                error @ (crate::framework::object_store::StoreError::Conflict { .. }
                | crate::framework::object_store::StoreError::Corrupt { .. }),
            ) => error,
            Err(error) => return Err(store_io(error)),
        };
        let kept = store
            .get(record_key)
            .ok()
            .flatten()
            .and_then(|existing| decode_record(&existing).ok())
            .filter(|existing| existing.invocation_key == key && self.takes(true, existing));
        match kept {
            Some(existing) if existing.content_id == content_id => Ok(()),
            Some(_) => Err(store_io(error)),
            None => {
                store.remove(record_key).map_err(store_io)?;
                store.put(record_key, bytes).map(|_| ()).map_err(store_io)
            }
        }
    }

    /// Publish the invocation record `bytes` of `key` in the remote tier,
    /// after its object. A record already there stays, unless it does not
    /// decode, names no writer, or names a writer of this host that is not
    /// taken ([`writer_accepted`](Self::writer_accepted)): that one is
    /// deleted first, so its writer is never replaced without its record.
    /// A tier that cannot delete keeps it, and the entry stays a miss.
    fn publish_remote_record(
        &self,
        remote: &dyn RemoteTier,
        key: InvocationKey,
        bytes: &[u8],
    ) -> std::io::Result<()> {
        let path = ObjectKey::CacheInvocation(key).relative_path();
        if remote.put_if_absent(&path, bytes)? {
            return Ok(());
        }
        let stale = match remote.get(&path) {
            Ok(Some(existing)) => match decode_record(&existing) {
                Ok(existing) => {
                    existing.invocation_key != key
                        || existing.writer.as_ref().is_none_or(|writer| {
                            writer.host == crate::host_identity::hostname()
                                && !self.writer_accepted(&existing)
                        })
                }
                Err(_) => true,
            },
            Ok(None) => true,
            Err(error) if error.kind() == std::io::ErrorKind::InvalidData => true,
            Err(error) => return Err(error),
        };
        if stale {
            remote.delete(&path)?;
            remote.put_if_absent(&path, bytes)?;
        }
        Ok(())
    }

    /// Default global cache location: `$XDG_CACHE_HOME/blut/train-cache/`
    /// (or the pre-0.4 `$XDG_DATA_HOME/lamu/train-cache/` while only that
    /// exists).
    /// Override with `$BLUT_TRAIN_CACHE_DIR` (or `$LAMU_TRAIN_CACHE_DIR`).
    pub fn default_global_path() -> Option<PathBuf> {
        if let Some(p) = crate::paths::env_var_os("BLUT_TRAIN_CACHE_DIR") {
            return Some(PathBuf::from(p));
        }
        if let Some(p) = crate::paths::under_state_root("train-cache") {
            return Some(p);
        }
        crate::paths::store_default(crate::paths::Store::StageCache)
    }

    /// Compute the cache key for a stage invocation.
    ///
    /// Uses SHA-256. BLAKE3 was tried but lost to SHA-256 on the
    /// typical cache-key input size (~300-600 bytes): BLAKE3's SIMD
    /// parallelism only wins at multi-KiB inputs, and SHA-256 has
    /// hardware acceleration on every recent x86 + ARM via SHA-NI /
    /// crypto-extension. Benchmark showed +17% regression for
    /// BLAKE3 here, so we stayed with SHA-256.
    pub fn key_for(
        stage_name: &str,
        stage_schema: u32,
        input_hash: ContentHash,
        args: &serde_json::Value,
        code_sha: &[u8],
    ) -> InvocationKey {
        Self::key_for_partitioned(stage_name, stage_schema, input_hash, args, code_sha, None)
    }

    /// Partition-aware cache identity (ADR 0101). `None` is byte-identical to
    /// [`Self::key_for`]; a concrete key is appended as the final, domain-
    /// separated input so cells cannot collide.
    pub fn key_for_partitioned(
        stage_name: &str,
        stage_schema: u32,
        input_hash: ContentHash,
        args: &serde_json::Value,
        code_sha: &[u8],
        partition: Option<&blut_types::partition::PartitionKey>,
    ) -> InvocationKey {
        let canon = canonical_json(args);
        Self::key_for_canon_bytes_partitioned(
            stage_name,
            stage_schema,
            input_hash,
            canon.as_bytes(),
            code_sha,
            partition,
            None,
        )
    }

    /// Variant that accepts precomputed canonical-JSON bytes. The
    /// executor uses this on every stage invocation by caching the
    /// canonical bytes in the `PlanNode` at compile time — avoids
    /// re-walking the args `Value` tree on every cache lookup.
    pub fn key_for_canon_bytes(
        stage_name: &str,
        stage_schema: u32,
        input_hash: ContentHash,
        canon_args: &[u8],
        code_sha: &[u8],
    ) -> InvocationKey {
        Self::key_for_canon_bytes_partitioned(
            stage_name,
            stage_schema,
            input_hash,
            canon_args,
            code_sha,
            None,
            None,
        )
    }

    /// The executor's node key: [`Self::key_for_canon_bytes`], then the
    /// partition (ADR 0101), then a seeded node's bound seed
    /// (`CompiledPlan::with_seed`). Each suffix is domain-separated and only
    /// written when present, so `None, None` is the legacy key byte for byte.
    pub(crate) fn key_for_canon_bytes_partitioned(
        stage_name: &str,
        stage_schema: u32,
        input_hash: ContentHash,
        canon_args: &[u8],
        code_sha: &[u8],
        partition: Option<&blut_types::partition::PartitionKey>,
        seed: Option<u64>,
    ) -> InvocationKey {
        // v1→v2 (S4): `code_sha` (build git hash + the stage's script content
        // hash) now keys the cache, so editing a kernel with identical args
        // re-runs instead of reusing the stale checkpoint (closes G9). This is a
        // ONE-TIME global cache-bust — every pre-v2 entry re-keys; BLUT is
        // pre-1.0 so we carry no migration (the .json→.bin bust set the
        // precedent). Length-prefix code_sha so it can't ambiguate with the
        // trailing canon_args.
        const VERSION_TAG: &[u8] = b"blut.cache.v2";
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        hasher.update(VERSION_TAG);
        hasher.update([0u8]);
        hasher.update(stage_name.as_bytes());
        hasher.update([0u8]);
        hasher.update(stage_schema.to_le_bytes());
        hasher.update(input_hash.0);
        hasher.update((code_sha.len() as u64).to_le_bytes());
        hasher.update(code_sha);
        hasher.update(canon_args);
        if let Some(partition) = partition {
            let value = serde_json::to_value(partition).expect("PartitionKey serializes");
            let canonical = canonical_json(&value);
            hasher.update([0u8]);
            hasher.update(b"partition");
            hasher.update((canonical.len() as u64).to_le_bytes());
            hasher.update(canonical.as_bytes());
        }
        if let Some(seed) = seed {
            hasher.update([0u8]);
            hasher.update(b"seed");
            hasher.update(seed.to_le_bytes());
        }
        let arr: [u8; 32] = hasher.finalize().into();
        InvocationKey::from_digest(ContentHash(arr))
    }

    /// Expose `canonical_json` for the executor / plan compiler so
    /// the canonical bytes can be precomputed once per stage at
    /// plan-compile time.
    pub fn canonical_json_bytes(args: &serde_json::Value) -> Vec<u8> {
        canonical_json(args).into_bytes()
    }

    /// Resolve an invocation to a content object, restore that object beneath
    /// `into_stage_dir`, and validate it as this stage's output. Any missing,
    /// corrupt, mismatched, or unrehydratable value is a cache miss, and a
    /// corrupt one is quarantined (see the module docs). Restore removes its
    /// private `.artifact-import/<ArtifactContentId>` subtree on failure; the
    /// executor's cold path removes the enclosing final stage directory before
    /// atomic promotion, so a failed lookup cannot poison a rerun.
    pub fn lookup(
        &self,
        key: InvocationKey,
        stage: &dyn StageDyn,
        into_stage_dir: &Path,
    ) -> Option<CacheHit> {
        let hit = self.lookup_tiers(key, stage, into_stage_dir);
        if stage.resolves_cache_extras() {
            note_hit_tier(into_stage_dir, hit.as_ref().map(|hit| hit.tier));
        }
        hit
    }

    fn lookup_tiers(
        &self,
        key: InvocationKey,
        stage: &dyn StageDyn,
        into_stage_dir: &Path,
    ) -> Option<CacheHit> {
        for (base, open) in self.search_order() {
            let takes = |record: &CacheRecord| self.takes(open, record);
            if let Some(hit) = lookup_local(&base, key, stage, into_stage_dir, &takes) {
                return Some(hit);
            }
        }
        self.lookup_remote(key, stage, into_stage_dir)
    }

    fn lookup_remote(
        &self,
        key: InvocationKey,
        stage: &dyn StageDyn,
        into_stage_dir: &Path,
    ) -> Option<CacheHit> {
        let remote = self.remote_view()?;
        let record_key = ObjectKey::CacheInvocation(key);
        let record_bytes = match remote.get(&record_key.relative_path()) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return None,
            Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                discard_remote(remote, &[record_key], &error.to_string());
                return None;
            }
            Err(error) => {
                tracing::warn!(
                    "cache: remote invocation lookup for {}: {error}; treating as miss",
                    key.to_hex()
                );
                return None;
            }
        };
        let diagnostic_path = PathBuf::from(format!("remote:invocations/{}", key.to_hex()));
        let record = match check_record(&record_bytes, key, stage, &diagnostic_path) {
            Verdict::Valid(record) => record,
            Verdict::Miss => return None,
            Verdict::Corrupt(reason) => {
                discard_remote(remote, &[record_key], &reason);
                return None;
            }
        };
        // A remote entry is taken only while the job it names wrote it here
        // and is effectively Open: one that names no writer, another host's,
        // or one no longer Open is a miss (and stays: it is not corrupt).
        if !self.writer_accepted(&record) {
            return None;
        }
        let object_key = ObjectKey::Artifact(record.content_id);
        let object_bytes = match remote.get(&object_key.relative_path()) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return None,
            Err(error) if error.kind() == std::io::ErrorKind::InvalidData => {
                discard_remote(remote, &[object_key, record_key], &error.to_string());
                return None;
            }
            Err(error) => {
                tracing::warn!(
                    "cache: remote object lookup for {}: {error}; treating as miss",
                    record.content_id
                );
                return None;
            }
        };
        // Publish an object orphan before consuming its allocation. Invocation
        // record remains the visibility marker and lands only after typed restore
        // validates the remote object.
        let (local_root, local_open) = self.write_target();
        let local = BlockingObjectStore::filesystem(local_root);
        let local_object_ready =
            match put_local_repairing_corrupt(&local, object_key, &object_bytes) {
                Ok(()) => true,
                Err(error) => {
                    tracing::warn!(
                        "cache: remote object read but local write-through failed: {error}"
                    );
                    false
                }
            };
        let (artifact, files) = match materialize(
            &record,
            object_bytes,
            stage,
            into_stage_dir,
            &PathBuf::from(format!("remote:objects/{}", record.content_id)),
        ) {
            Verdict::Valid(artifact) => artifact,
            Verdict::Miss => return None,
            Verdict::Corrupt(reason) => {
                // The write-through above copied the same corrupt bytes.
                if local_object_ready && let Err(error) = local.remove(object_key) {
                    tracing::warn!(
                        "cache: could not remove the local copy of corrupt object {}: {error}",
                        record.content_id
                    );
                }
                discard_remote(remote, &[object_key, record_key], &reason);
                return None;
            }
        };

        // The copy keeps the record as the remote tier holds it, naming its
        // writer: never this job.
        if local_object_ready
            && let Err(error) =
                self.publish_record(&local, local_open, key, record.content_id, &record_bytes)
        {
            tracing::warn!(
                "cache: remote hit verified but invocation write-through failed: {error}"
            );
        }
        Some(CacheHit {
            artifact,
            content_id: record.content_id,
            tier: CacheTier::Remote,
            files,
        })
    }

    /// Capture `output` into the canonical object representation, write the
    /// content object first, then publish the invocation record atomically.
    pub fn insert(
        &self,
        key: InvocationKey,
        stage: &dyn StageDyn,
        output: &ErasedArtifact,
        src_root: &Path,
    ) -> std::io::Result<ArtifactContentId> {
        let stored = capture(stage, output.clone(), src_root, ArtifactRole::Output, None)
            .map_err(artifact_store_io)?;
        self.insert_stored(key, stored)
    }

    /// Persist an artifact already captured by the canonical store. The executor
    /// uses this path so lineage identity and cache identity come from the exact
    /// same captured bytes without reading large artifacts twice.
    pub fn insert_stored(
        &self,
        key: InvocationKey,
        stored: StoredArtifact,
    ) -> std::io::Result<ArtifactContentId> {
        let content_id = stored.manifest.content_id;
        // Settled first, so a job withheld by a registry change since it
        // started writes to the restricted partition, naming no writer.
        let _ = self.remote_write_view();
        let prepared = self.prepare(key, stored)?;
        if let Some(record_bytes) = &prepared.remote_record_bytes
            && let Some(remote) = self.remote_write_view()
        {
            let object_bytes = &prepared.object_bytes;
            match remote.put_if_absent(
                &ObjectKey::Artifact(content_id).relative_path(),
                object_bytes,
            ) {
                Ok(_) => {
                    if let Err(error) = self.publish_remote_record(remote, key, record_bytes) {
                        tracing::warn!(
                            "cache: remote invocation write-through for {}: {error}",
                            key.to_hex()
                        );
                    }
                }
                Err(error) => tracing::warn!(
                    "cache: remote object write-through for {}: {error}",
                    content_id
                ),
            }
        }
        Ok(content_id)
    }

    /// Side-effect-free presence probe used by optional scheduler work.
    ///
    /// This deliberately does not deserialize, fetch, hydrate, or contact a
    /// shared provider. A false positive (for example, a corrupt local file or
    /// merely having a global/remote tier configured) only suppresses optional
    /// speculation; the ordinary path still performs the authoritative
    /// [`lookup`](Self::lookup). Shared tiers are treated as "possibly present"
    /// because even a metadata/HEAD request may block the single coordinator.
    pub(crate) fn probe_presence(&self, key: InvocationKey) -> std::io::Result<bool> {
        match BlockingObjectStore::filesystem(&self.job_local)
            .contains(ObjectKey::CacheInvocation(key))
        {
            Ok(true) => return Ok(true),
            Ok(false) => {}
            Err(error) => return Err(store_io(error)),
        }
        Ok(self.global.is_some() || self.remote_view().is_some())
    }

    /// Commit only the local/global filesystem tier for selected optional work.
    /// The executor keeps this write behind its publication rollback guard and
    /// calls [`replicate_optional`](Self::replicate_optional) only after the
    /// canonical stage/lifecycle commit.
    pub(crate) fn insert_optional_local(
        &self,
        key: InvocationKey,
        stored: StoredArtifact,
    ) -> std::io::Result<OptionalCacheWrite> {
        let prepared = self.prepare(key, stored)?;
        #[cfg(test)]
        run_optional_local_insert_hook(&self.entry_path_for_write(key));
        Ok(prepared)
    }

    /// Encode `stored` as the entry of `key` and publish it in the local
    /// write target: the content object first, then the invocation record,
    /// which in an Open partition names this job as its writer. Returns the
    /// bytes, with the record the remote tier is given (naming this job)
    /// while it is Open.
    fn prepare(
        &self,
        key: InvocationKey,
        stored: StoredArtifact,
    ) -> std::io::Result<OptionalCacheWrite> {
        let content_id = stored.manifest.content_id;
        // Read once: the target and the writer it names agree.
        let writer = self.own_writer();
        let seal_key = writer.as_ref().and_then(|_| self.seal_key(false));
        let (root, open) = self.target_for(writer.is_some());
        let record = CacheRecord::of(
            key,
            &stored.manifest,
            open.then(|| writer.clone()).flatten(),
        )
        .sealed(seal_key.as_ref());
        let remote_record = writer.map(|writer| {
            CacheRecord::of(key, &stored.manifest, Some(writer)).sealed(seal_key.as_ref())
        });
        let object_bytes = encode_stored(stored)?;
        let record_bytes = encode_record(&record)?;
        let remote_record_bytes = remote_record.as_ref().map(encode_record).transpose()?;
        ensure_cache_bytes_bound(&object_bytes, MAX_OBJECT_SIZE, "content object")?;
        for bytes in std::iter::once(&record_bytes).chain(&remote_record_bytes) {
            ensure_cache_bytes_bound(bytes, MAX_CACHE_RECORD_BYTES, "invocation record")?;
        }
        let target = BlockingObjectStore::filesystem(root);
        put_local_repairing_corrupt(&target, ObjectKey::Artifact(content_id), &object_bytes)?;
        self.publish_record(&target, open, key, content_id, &record_bytes)?;
        Ok(OptionalCacheWrite {
            key,
            content_id,
            object_bytes,
            remote_record_bytes,
        })
    }

    /// Best-effort remote replication after an optional result is canonical.
    /// Plugin panics and remote errors remain contained; the committed local
    /// entry is already sufficient for correctness.
    pub(crate) fn replicate_optional(&self, write: &OptionalCacheWrite) {
        if let Some(record_bytes) = &write.remote_record_bytes
            && let Some(remote) = self.remote_write_view()
        {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                remote.put_if_absent(
                    &ObjectKey::Artifact(write.content_id).relative_path(),
                    &write.object_bytes,
                )?;
                self.publish_remote_record(remote, write.key, record_bytes)
            })) {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    tracing::warn!(
                        "cache: optional remote write-through for {}: {error}",
                        write.key.to_hex()
                    );
                }
                Err(_) => {
                    tracing::warn!(
                        "cache: optional remote write-through for {} panicked; local entry retained",
                        write.key.to_hex()
                    );
                }
            }
        }
    }

    /// Exact local entry path an insert writes for this handle/key.
    pub(crate) fn entry_path_for_write(&self, key: InvocationKey) -> PathBuf {
        self.write_store()
            .filesystem_path(ObjectKey::CacheInvocation(key))
            .expect("local/global cache targets are filesystem stores")
    }

    pub(crate) fn remove_invocation(&self, key: InvocationKey) -> std::io::Result<bool> {
        self.write_store()
            .remove(ObjectKey::CacheInvocation(key))
            .map_err(store_io)
    }

    /// Search order for lookups: the global root first when
    /// `--shared-cache` promoted it, then job-local; each with whether it
    /// is an Open partition. Writes always go to `write_target` (job-local
    /// unless `--shared-cache`).
    fn search_order(&self) -> Vec<(PathBuf, bool)> {
        let mut v = Vec::with_capacity(2);
        v.extend(self.global_root());
        v.push((self.job_local.clone(), false));
        v
    }

    /// Where writes go now, and whether it is an Open partition.
    fn write_target(&self) -> (PathBuf, bool) {
        self.target_for(self.own_writer().is_some())
    }

    /// Where writes go for a job that names a writer (it is Open) when
    /// `open`, and whether it is an Open partition. With --shared-cache
    /// writes go to the global cache so future jobs share; without, they
    /// are job-local only. The job-local path is always also a search
    /// target on lookup, so a global hit is preferred when both are
    /// populated.
    fn target_for(&self, open: bool) -> (PathBuf, bool) {
        match (&self.global, &self.custody) {
            (None, _) => (self.job_local.clone(), false),
            (Some(global), None) => (global.clone(), false),
            (Some(global), Some(_)) => {
                let side = if open { "open" } else { "restricted" };
                (global.join(CUSTODY_PARTITIONS).join(side), open)
            }
        }
    }

    fn write_store(&self) -> BlockingObjectStore {
        BlockingObjectStore::filesystem(self.write_target().0)
    }
}

/// `key` salted with the digest of a node's resolved reads (§10 of
/// docs/EXPORT_BOUNDARY.md): an Open node's entry is keyed on what its
/// arguments resolved to (canonical paths with their stat identity, record
/// ids), not only on their text, so one argument text resolved in two
/// folders never shares an entry.
pub(crate) fn salted_with_reads(key: InvocationKey, reads: &[u8; 32]) -> InvocationKey {
    use sha2::{Digest as _, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(b"blut.cache.custody-reads.v1\0");
    hasher.update(key.digest().0);
    hasher.update(reads);
    InvocationKey::from_digest(ContentHash(hasher.finalize().into()))
}

#[derive(Clone, Debug)]
pub struct CacheHit {
    pub artifact: ErasedArtifact,
    pub content_id: ArtifactContentId,
    /// The tier that served the hit (#143), reported on `stage_skipped`.
    pub tier: CacheTier,
    /// The SHA-256 of each file of the artifact, from its content object's
    /// manifest: the cache-hit sidecar records them, so the export
    /// boundary's hash bridge knows an artifact this host only restored.
    pub files: Vec<crate::framework::FileDigest>,
}

/// The tier of the last hit [`CacheHandle::lookup`] restored beneath each
/// stage directory, for stages that resolve cache extras.
fn hit_tiers() -> &'static std::sync::Mutex<std::collections::HashMap<PathBuf, CacheTier>> {
    static TIERS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<PathBuf, CacheTier>>,
    > = std::sync::OnceLock::new();
    TIERS.get_or_init(Default::default)
}

/// Record (or, on a miss, forget) the tier of a lookup beneath `stage_dir`.
fn note_hit_tier(stage_dir: &Path, tier: Option<CacheTier>) {
    let mut tiers = hit_tiers()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    match tier {
        Some(tier) => {
            tiers.insert(stage_dir.to_path_buf(), tier);
        }
        None => {
            tiers.remove(stage_dir);
        }
    }
}

/// The tier that served the last [`CacheHandle::lookup`] hit restored beneath
/// `stage_dir`, removed as it is read (#143). Recorded only for stages that
/// resolve cache extras: the executor calls their `restore_on_hit` right
/// after the lookup, with the same directory, and that hook has no other way
/// to learn the tier (a command node writes it to `cache_hit.json`).
pub(crate) fn take_hit_tier(stage_dir: &Path) -> Option<CacheTier> {
    hit_tiers()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .remove(stage_dir)
}

/// Which cache tier served a hit.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CacheTier {
    /// This machine: the job-local cache, or the global one with
    /// `--shared-cache`.
    Local,
    /// The remote tier (`BLUT_REMOTE_CACHE`).
    Remote,
}

impl CacheTier {
    /// `local` or `remote`, as `stage_skipped` reports it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Remote => "remote",
        }
    }
}

impl std::fmt::Display for CacheTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

pub(crate) fn write_atomic(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let stem = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "tmp".into());
    let tmp = dest.with_file_name(format!(".{stem}.tmp.{}", uuid::Uuid::new_v4()));
    // Write+sync+rename in one fallible step; clean up the tmp on ANY
    // failure (mirrors `broker/footprint.rs::save`) — a sync error must
    // not leave an orphaned tmp file behind, same as a rename error. A
    // dropped `sync_all` error would let `insert()` report `Ok(())` even
    // though the bytes may not be durable: a crash before background
    // writeback flushes the page leaves a truncated/garbage file at
    // `dest` after the rename, which `lookup()` would only catch later
    // via the corrupt-entry downgrade-to-miss path.
    let result = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, dest)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests;
