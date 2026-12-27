// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

use super::prune::dir_size;
use super::*;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::framework::artifact::Artifact;
use crate::framework::error::StageError;
use crate::framework::resource::Resource;
use crate::framework::stage::{Stage, StageContext};

/// A recorded Open custody of a job of its own under `root`: a cache uses
/// its remote tier only under one (docs/EXPORT_BOUNDARY.md §10).
fn open_custody(root: &Path) -> Arc<crate::custody::gate::RunCustody> {
    crate::custody::gate::testing::open_run(
        crate::custody::gate::testing::RuleJudge::new(),
        root,
        &format!("open-{}", uuid::Uuid::new_v4().simple()),
    )
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct FileArtifact {
    path: PathBuf,
    content_hash: ContentHash,
}

impl Artifact for FileArtifact {
    const KIND: &'static str = "test.cache-file";
    const SCHEMA: u32 = 1;

    fn content_hash(&self) -> ContentHash {
        self.content_hash
    }

    fn primary_path(&self) -> &Path {
        &self.path
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct NoArgs;

struct FileStage;

#[async_trait]
impl Stage for FileStage {
    const NAME: &'static str = "cache_file_stage";
    const SCHEMA: u32 = 7;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = FileArtifact;
    type Output = FileArtifact;
    type Args = NoArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: Self::Input,
        _args: &Self::Args,
    ) -> Result<Self::Output, StageError> {
        Ok(input)
    }
}

fn file_artifact(root: &Path, body: &[u8]) -> (ErasedArtifact, ContentHash) {
    std::fs::create_dir_all(root).unwrap();
    let path = root.join("payload.bin");
    std::fs::write(&path, body).unwrap();
    let hash = ContentHash::hash_file(&path).unwrap();
    let erased = ErasedArtifact::from_typed(&FileArtifact {
        path,
        content_hash: hash,
    })
    .unwrap();
    (erased, hash)
}

fn restored_file(hit: &CacheHit) -> FileArtifact {
    hit.artifact.clone().into_typed().unwrap()
}

const CS: &[u8] = b"code-sha-fixture";

fn invocation(bytes: &[u8]) -> InvocationKey {
    InvocationKey::from_digest(ContentHash::of_bytes(bytes))
}

#[test]
fn key_changes_on_stage_name_change() {
    let h = ContentHash::of_bytes(b"x");
    let a = serde_json::json!({});
    let k1 = CacheHandle::key_for("alpha", 1, h, &a, CS);
    let k2 = CacheHandle::key_for("beta", 1, h, &a, CS);
    assert_ne!(k1, k2);
}

#[test]
fn key_changes_on_schema_bump() {
    let h = ContentHash::of_bytes(b"x");
    let a = serde_json::json!({});
    let k1 = CacheHandle::key_for("s", 1, h, &a, CS);
    let k2 = CacheHandle::key_for("s", 2, h, &a, CS);
    assert_ne!(k1, k2);
}

#[test]
fn key_changes_on_input_hash_change() {
    let a = serde_json::json!({});
    let k1 = CacheHandle::key_for("s", 1, ContentHash::of_bytes(b"a"), &a, CS);
    let k2 = CacheHandle::key_for("s", 1, ContentHash::of_bytes(b"b"), &a, CS);
    assert_ne!(k1, k2);
}

#[test]
fn key_changes_on_code_sha_change() {
    // S4: same name/schema/input/args, DIFFERENT code → different key. This
    // is the data-loss gap (G9): editing a kernel must re-run, not reuse the
    // stale checkpoint.
    let h = ContentHash::of_bytes(b"x");
    let a = serde_json::json!({"lr": 0.1});
    let k1 = CacheHandle::key_for("train", 1, h, &a, b"code-v1");
    let k2 = CacheHandle::key_for("train", 1, h, &a, b"code-v2");
    assert_ne!(k1, k2, "a code edit must change the cache key");
}

#[test]
fn key_invariant_under_args_field_order() {
    // Same fields, different order → same cache key. Critical
    // property: users shouldn't have to keep arg structs in
    // a specific order to hit the cache.
    let h = ContentHash::of_bytes(b"x");
    let a1 = serde_json::json!({"alpha": 1, "beta": 2});
    let a2 = serde_json::json!({"beta": 2, "alpha": 1});
    let k1 = CacheHandle::key_for("s", 1, h, &a1, CS);
    let k2 = CacheHandle::key_for("s", 1, h, &a2, CS);
    assert_eq!(k1, k2);
}

#[test]
fn key_changes_on_args_value_change() {
    let h = ContentHash::of_bytes(b"x");
    let a1 = serde_json::json!({"alpha": 1});
    let a2 = serde_json::json!({"alpha": 2});
    let k1 = CacheHandle::key_for("s", 1, h, &a1, CS);
    let k2 = CacheHandle::key_for("s", 1, h, &a2, CS);
    assert_ne!(k1, k2);
}

#[test]
fn key_handles_nested_object_canonical_order() {
    let h = ContentHash::of_bytes(b"x");
    let a1 = serde_json::json!({"outer": {"a": 1, "b": 2}});
    let a2 = serde_json::json!({"outer": {"b": 2, "a": 1}});
    let k1 = CacheHandle::key_for("s", 1, h, &a1, CS);
    let k2 = CacheHandle::key_for("s", 1, h, &a2, CS);
    assert_eq!(k1, k2);
}

#[test]
fn lookup_returns_none_when_empty() {
    let td = tempfile::tempdir().unwrap();
    let h = CacheHandle::job_local(td.path().to_path_buf());
    let key = invocation(b"missing");
    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none()
    );
}

#[test]
fn insert_then_lookup_round_trip() {
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    let producer = td.path().join("producer");
    let consumer = td.path().join("consumer");
    let h = CacheHandle::job_local(cache);
    let key = invocation(b"k");
    let (artifact, logical_hash) = file_artifact(&producer, b"portable bytes");
    let content_id = h.insert(key, &FileStage, &artifact, &producer).unwrap();
    assert_ne!(content_id.digest(), logical_hash);
    std::fs::remove_dir_all(&producer).unwrap();

    let hit = h
        .lookup(key, &FileStage, &consumer)
        .expect("should rehydrate after producer deletion");
    let restored = restored_file(&hit);
    assert_eq!(hit.content_id, content_id);
    assert!(restored.path.starts_with(&consumer));
    assert_eq!(std::fs::read(restored.path).unwrap(), b"portable bytes");
}

#[test]
fn lookup_returns_none_on_corrupt_entry() {
    let td = tempfile::tempdir().unwrap();
    let h = CacheHandle::job_local(td.path().to_path_buf());
    let key = invocation(b"k");
    let path = record_path(td.path(), key);
    write_atomic(&path, &[0xFFu8; 3]).unwrap();
    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none()
    );
}

#[test]
fn lookup_rejects_oversized_local_record_before_reading_it() {
    let td = tempfile::tempdir().unwrap();
    let h = CacheHandle::job_local(td.path().to_path_buf());
    let key = invocation(b"oversized-record");
    let path = record_path(td.path(), key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::File::create(&path)
        .unwrap()
        .set_len(MAX_CACHE_RECORD_BYTES + 1)
        .unwrap();

    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none(),
        "oversized sparse record must be rejected from metadata"
    );
}

#[test]
fn lookup_rejects_oversized_local_object_before_reading_it() {
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    let producer = td.path().join("producer");
    let h = CacheHandle::job_local(cache.clone());
    let key = invocation(b"oversized-object");
    let (artifact, _) = file_artifact(&producer, b"small valid payload");
    let content_id = h.insert(key, &FileStage, &artifact, &producer).unwrap();
    // MAX_STORED_SIZE + 1, not MAX_OBJECT_SIZE + 1. The metadata guard in
    // `BlockingObjectStore::get` compares the FILE length against
    // MAX_STORED_SIZE (payload + header), so a file of MAX_OBJECT_SIZE + 1
    // is BELOW it: the cheap check passes and execution falls through to
    // `read_to_end`, which pulls all 16 GiB into memory before the payload
    // check rejects it. The assertion still held — the object was rejected
    // — so the test looked fine on a machine with the RAM to absorb it, and
    // hung the CI runner, taking the whole suite's summary with it. The
    // name says "before reading it"; this is the size that makes that true.
    std::fs::OpenOptions::new()
        .write(true)
        .open(object_path(&cache, content_id))
        .unwrap()
        .set_len(crate::framework::object_store::MAX_STORED_SIZE + 1)
        .unwrap();

    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none(),
        "oversized sparse object must be rejected from metadata"
    );
}

#[test]
fn cache_decode_reuses_object_allocation_for_pack() {
    let td = tempfile::tempdir().unwrap();
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"allocation identity fixture");
    let stored = capture(&FileStage, artifact, &producer, ArtifactRole::Output, None).unwrap();
    let object = encode_stored(stored).unwrap();
    let allocation = object.as_ptr();

    let decoded = decode_stored(object).unwrap();

    assert_eq!(decoded.pack.as_ptr(), allocation);
}

/// A truncated once-valid invocation record must downgrade to a
/// miss (return `None`, triggering a re-run) — never panic and never
/// hand back a garbage / partially-decoded artifact.
#[test]
fn lookup_downgrades_truncated_valid_entry_to_miss() {
    let td = tempfile::tempdir().unwrap();
    let h = CacheHandle::job_local(td.path().to_path_buf());
    let key = invocation(b"truncated");
    let record = CacheRecord {
        version: CACHE_RECORD_VERSION,
        invocation_key: key,
        content_id: ArtifactContentId::from_digest(ContentHash::of_bytes(b"content")),
        kind: FileArtifact::KIND.into(),
        schema: FileArtifact::SCHEMA,
        writer: None,
        seal: None,
    };
    let good = encode_record(&record).unwrap();
    assert!(good.len() > 4, "fixture must be long enough to truncate");
    write_atomic(&record_path(td.path(), key), &good[..good.len() / 2]).unwrap();

    // No panic, and the lookup reports a clean miss.
    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none(),
        "truncated bincode must downgrade to a cache miss"
    );
}

/// §5.1 "Cache CORRUPT `.bin`": pure garbage (not even a valid
/// bincode prefix) must also downgrade to a miss without panicking.
#[test]
fn lookup_downgrades_garbage_entry_to_miss() {
    let td = tempfile::tempdir().unwrap();
    let h = CacheHandle::job_local(td.path().to_path_buf());
    let key = invocation(b"garbage");
    let path = record_path(td.path(), key);
    // A bincode length prefix claiming a huge string, followed by no
    // data — the classic "allocator bomb" corrupt-frame shape. The
    // deserializer must error (not OOM / panic), and lookup returns
    // None.
    let mut garbage = Vec::new();
    garbage.extend_from_slice(&u64::MAX.to_le_bytes()); // bogus length
    garbage.extend_from_slice(b"\x00not-a-valid-record\xff\xfe");
    write_atomic(&path, &garbage).unwrap();
    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none(),
        "garbage bytes must downgrade to a cache miss, not panic"
    );

    // Empty file is also corrupt-shaped (truncated to zero) → miss.
    write_atomic(&path, b"").unwrap();
    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none(),
        "empty output.bin must downgrade to a cache miss"
    );
}

/// A *valid* entry written right after a corrupt one was evicted /
/// overwritten still hits — i.e. the downgrade-to-miss path doesn't
/// poison the key. Guards against a regression where a corrupt read
/// might cache a negative result.
#[test]
fn corrupt_then_valid_entry_hits() {
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    let producer = td.path().join("producer");
    let h = CacheHandle::job_local(cache.clone());
    let key = invocation(b"recover");
    write_atomic(&record_path(&cache, key), &[0x01u8, 0x02, 0x03]).unwrap();
    assert!(
        h.lookup(key, &FileStage, &td.path().join("miss")).is_none(),
        "corrupt first read -> miss"
    );
    // Overwrite with a valid record (insert uses atomic rename).
    let (artifact, _) = file_artifact(&producer, b"recovered");
    h.insert(key, &FileStage, &artifact, &producer).unwrap();
    let hit = h
        .lookup(key, &FileStage, &td.path().join("consumer"))
        .expect("valid entry must now hit");
    assert_eq!(
        std::fs::read(restored_file(&hit).path).unwrap(),
        b"recovered"
    );
}

#[test]
fn shared_cache_writes_go_to_global() {
    let td = tempfile::tempdir().unwrap();
    let job = td.path().join("job");
    let global = td.path().join("global");
    let producer = td.path().join("producer");
    std::fs::create_dir_all(&job).unwrap();
    std::fs::create_dir_all(&global).unwrap();
    let h = CacheHandle::job_local(job).with_global(global.clone());
    let key = invocation(b"k");
    let (artifact, _) = file_artifact(&producer, b"global");
    let content_id = h.insert(key, &FileStage, &artifact, &producer).unwrap();
    assert!(record_path(&global, key).exists());
    assert!(object_path(&global, content_id).exists());
}

/// Launch-review leak: a cache with no custody record (a library caller of
/// `execute_plan`, which is Restricted for every dispatch) read and wrote
/// the shared remote tier, which is off this machine. It uses no remote
/// tier now: an insert writes nothing to it, and a lookup does not read an
/// entry it holds.
#[test]
fn a_cache_with_no_custody_uses_no_remote_tier() {
    use crate::framework::object_store::{BlockingObjectStore, ObjectKey};
    let td = tempfile::tempdir().unwrap();
    let remote = BlockingObjectStore::filesystem(td.path().join("remote"));
    let key = invocation(b"no-custody");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"unrecorded payload");
    CacheHandle::job_local(td.path().join("unrecorded"))
        .with_remote(remote.clone())
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    assert!(
        !remote.contains(ObjectKey::CacheInvocation(key)).unwrap(),
        "nothing was written through"
    );
    // An entry an Open job put there is not read without a custody.
    CacheHandle::job_local(td.path().join("open"))
        .with_remote(remote.clone())
        .with_custody(open_custody(td.path()))
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    assert!(remote.contains(ObjectKey::CacheInvocation(key)).unwrap());
    let cold = CacheHandle::job_local(td.path().join("cold")).with_remote(remote.clone());
    assert!(
        cold.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none()
    );
    assert!(!cold.probe_presence(key).unwrap_or(true));
}

#[test]
fn remote_tier_write_through_and_hit() {
    use crate::framework::object_store::{BlockingObjectStore, ObjectKey};
    let td = tempfile::tempdir().unwrap();
    let remote = BlockingObjectStore::filesystem(td.path().join("remote"));
    let key = invocation(b"k");

    // Machine A: insert → writes local AND through to the remote store.
    let a_job = td.path().join("a");
    let a_producer = td.path().join("a-producer");
    let h_a = CacheHandle::job_local(a_job)
        .with_remote(remote.clone())
        .with_custody(open_custody(td.path()));
    let (artifact, _) = file_artifact(&a_producer, b"remote payload");
    let content_id = h_a.insert(key, &FileStage, &artifact, &a_producer).unwrap();
    assert!(
        remote.contains(ObjectKey::CacheInvocation(key)).unwrap(),
        "invocation record wrote through to remote"
    );
    assert!(
        remote.contains(ObjectKey::Artifact(content_id)).unwrap(),
        "content object wrote through to remote"
    );
    std::fs::remove_dir_all(&a_producer).unwrap();

    // Machine B: cold local, same remote -> verified B-local materialization.
    let b_job = td.path().join("b");
    let b_consumer = td.path().join("b-consumer");
    let h_b = CacheHandle::job_local(b_job.clone())
        .with_remote(remote.clone())
        .with_custody(open_custody(td.path()));
    let hit = h_b
        .lookup(key, &FileStage, &b_consumer)
        .expect("remote tier serves the entry");
    let restored = restored_file(&hit);
    assert!(restored.path.starts_with(&b_consumer));
    assert_eq!(std::fs::read(restored.path).unwrap(), b"remote payload");
    assert!(record_path(&b_job, key).exists());
    assert!(object_path(&b_job, content_id).exists());
}

#[test]
fn remote_hit_writes_through_to_global_when_shared_cache_is_enabled() {
    use crate::framework::object_store::BlockingObjectStore;
    let td = tempfile::tempdir().unwrap();
    let remote = BlockingObjectStore::filesystem(td.path().join("remote"));
    let key = invocation(b"remote-global");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"shared remote payload");
    let content_id = CacheHandle::job_local(td.path().join("seed"))
        .with_remote(remote.clone())
        .with_custody(open_custody(td.path()))
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();

    let job = td.path().join("job");
    let global = td.path().join("global");
    let handle = CacheHandle::job_local(job.clone())
        .with_global(global.clone())
        .with_remote(remote)
        .with_custody(open_custody(td.path()));
    handle
        .lookup(key, &FileStage, &td.path().join("consumer"))
        .expect("remote hit must materialize");

    // The handle's custody is Open: its global entries are in the Open
    // partition.
    let global = global.join(CUSTODY_PARTITIONS).join("open");
    assert!(record_path(&global, key).exists());
    assert!(object_path(&global, content_id).exists());
    assert!(!record_path(&job, key).exists());
    assert!(!object_path(&job, content_id).exists());
}

#[test]
fn presence_probe_sees_remote_without_hydrating_job_cache() {
    use crate::framework::object_store::BlockingObjectStore;
    let td = tempfile::tempdir().unwrap();
    let remote = BlockingObjectStore::filesystem(td.path().join("remote"));
    let key = invocation(b"probe-remote");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"presence probe payload");
    let content_id = CacheHandle::job_local(td.path().join("seed"))
        .with_remote(remote.clone())
        .with_custody(open_custody(td.path()))
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();

    let consumer = td.path().join("consumer");
    let job_cache = td.path().join("consumer-cache");
    let handle = CacheHandle::job_local(job_cache.clone())
        .with_remote(remote)
        .with_custody(open_custody(td.path()));
    assert!(handle.probe_presence(key).unwrap());
    assert!(
        !record_path(&job_cache, key).exists() && !object_path(&job_cache, content_id).exists(),
        "an optional presence check must not hydrate canonical job state"
    );
    assert!(handle.lookup(key, &FileStage, &consumer).is_some());
    assert!(record_path(&job_cache, key).is_file());
    assert!(object_path(&job_cache, content_id).is_file());
}

#[test]
fn presence_probe_treats_shared_tier_as_unknown_without_provider_io() {
    let td = tempfile::tempdir().unwrap();
    let key = invocation(b"probe-remote-provider");
    let remote_root = td.path().join("remote-is-a-file");
    std::fs::write(&remote_root, b"not a store root").unwrap();
    let handle = CacheHandle::job_local(td.path().join("consumer"))
        .with_remote(BlockingObjectStore::filesystem(remote_root.clone()))
        .with_custody(open_custody(td.path()));

    assert!(
        handle.probe_presence(key).unwrap(),
        "unknown shared state must conservatively suppress optional work"
    );
    assert_eq!(std::fs::read(&remote_root).unwrap(), b"not a store root");
    assert!(
        handle
            .lookup(key, &FileStage, &td.path().join("restore"))
            .is_none()
    );
}

#[test]
fn presence_probe_suppresses_optional_work_without_parsing_corrupt_bytes() {
    let td = tempfile::tempdir().unwrap();
    let key = invocation(b"probe-corrupt");
    let path = record_path(td.path(), key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let bytes = [0xFF, 0x01, 0x02];
    std::fs::write(&path, bytes).unwrap();
    let handle = CacheHandle::job_local(td.path().to_path_buf());

    assert!(handle.probe_presence(key).unwrap());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert!(
        handle
            .lookup(key, &FileStage, &td.path().join("restore"))
            .is_none(),
        "ordinary lookup remains the authoritative validity check"
    );
}

#[test]
fn remote_error_degrades_to_a_miss() {
    // A remote whose root can't be read → lookup is a miss, not a panic.
    use crate::framework::object_store::BlockingObjectStore;
    let td = tempfile::tempdir().unwrap();
    // A filesystem store over a missing dir returns None, never errors on
    // get; the handle must simply report no hit.
    let remote = BlockingObjectStore::filesystem(PathBuf::from("/no-such-remote-xyz"));
    let h = CacheHandle::job_local(td.path().join("job"))
        .with_remote(remote)
        .with_custody(open_custody(td.path()));
    assert!(
        h.lookup(
            invocation(b"absent"),
            &FileStage,
            &td.path().join("consumer")
        )
        .is_none()
    );
}

#[test]
fn shared_cache_lookup_prefers_global() {
    let td = tempfile::tempdir().unwrap();
    let job = td.path().join("job");
    let global = td.path().join("global");
    let key = invocation(b"k");
    let job_producer = td.path().join("job-producer");
    let global_producer = td.path().join("global-producer");
    let (job_artifact, _) = file_artifact(&job_producer, b"job");
    CacheHandle::job_local(job.clone())
        .insert(key, &FileStage, &job_artifact, &job_producer)
        .unwrap();
    let (global_artifact, _) = file_artifact(&global_producer, b"global");
    CacheHandle::job_local(global.clone())
        .insert(key, &FileStage, &global_artifact, &global_producer)
        .unwrap();
    let h = CacheHandle::job_local(job).with_global(global);
    let hit = h
        .lookup(key, &FileStage, &td.path().join("consumer"))
        .expect("must hit");
    assert_eq!(std::fs::read(restored_file(&hit).path).unwrap(), b"global");
}

#[test]
fn lru_prune_removes_oldest_until_under_cap() {
    let td = tempfile::tempdir().unwrap();
    let cache = CacheHandle::job_local(td.path().join("cache"));
    for (index, byte) in [1u8, 2, 3].into_iter().enumerate() {
        let producer = td.path().join(format!("producer-{index}"));
        let (artifact, _) = file_artifact(&producer, &vec![byte; 1024]);
        cache
            .insert(
                invocation(format!("entry-{index}").as_bytes()),
                &FileStage,
                &artifact,
                &producer,
            )
            .unwrap();
    }
    let root = td.path().join("cache");
    let before = dir_size(&root).unwrap();
    let freed = lru_prune(&root, before - 1).unwrap();
    assert!(freed > 0);
    assert!(dir_size(&root).unwrap() < before);
}

/// Three entries, oldest first; the content ids of their artifacts.
fn three_entries(root: &Path) -> Vec<ArtifactContentId> {
    let cache = CacheHandle::job_local(root.join("cache"));
    (0..3u8)
        .map(|index| {
            let producer = root.join(format!("producer-{index}"));
            let (artifact, _) = file_artifact(&producer, &vec![index; 4096]);
            let key = invocation(format!("entry-{index}").as_bytes());
            cache.insert(key, &FileStage, &artifact, &producer).unwrap();
            let hit = cache
                .lookup(key, &FileStage, &root.join(format!("consumer-{index}")))
                .expect("just inserted");
            // `accessed` orders the prune; give each entry its own.
            std::thread::sleep(std::time::Duration::from_millis(20));
            hit.content_id
        })
        .collect()
}

/// Which of the three entries still hit.
fn surviving(root: &Path) -> Vec<bool> {
    let cache = CacheHandle::job_local(root.join("cache"));
    (0..3u8)
        .map(|index| {
            let key = invocation(format!("entry-{index}").as_bytes());
            let into = root.join(format!("check-{index}"));
            cache.lookup(key, &FileStage, &into).is_some()
        })
        .collect()
}

#[test]
fn a_protected_artifact_stays_even_over_the_limit() {
    let td = tempfile::tempdir().unwrap();
    let ids = three_entries(td.path());
    let root = td.path().join("cache");
    let before = dir_size(&root).unwrap();

    let protected = HashSet::from([ids[0]]);
    let report = lru_prune_protected(&root, 0, &protected).unwrap();
    assert!(!report.cap_met);
    assert_eq!(report.kept_protected, 1);
    assert!(report.kept_protected_bytes >= 4096, "{report:?}");
    assert_eq!(report.freed_bytes, before - dir_size(&root).unwrap());
    assert_eq!(surviving(td.path()), [true, false, false]);

    let report = lru_prune_protected(&root, 0, &HashSet::new()).unwrap();
    assert!(report.cap_met && report.freed_bytes > 0);
    assert_eq!((report.kept_protected, report.kept_protected_bytes), (0, 0));
    assert_eq!(surviving(td.path()), [false, false, false]);
}

/// The oldest entry is protected, so the limit is met by the next one.
#[test]
fn the_limit_is_met_around_a_protected_artifact() {
    let td = tempfile::tempdir().unwrap();
    let ids = three_entries(td.path());
    let root = td.path().join("cache");
    let limit = dir_size(&root).unwrap() - 1;
    let report = lru_prune_protected(&root, limit, &HashSet::from([ids[0]])).unwrap();
    assert!(report.cap_met);
    assert_eq!(report.kept_protected, 1);
    assert_eq!(surviving(td.path()), [true, false, true]);
}

#[test]
fn under_the_limit_nothing_is_kept_back() {
    let td = tempfile::tempdir().unwrap();
    let ids = three_entries(td.path());
    let root = td.path().join("cache");
    let limit = dir_size(&root).unwrap();
    let report = lru_prune_protected(&root, limit, &HashSet::from([ids[0]])).unwrap();
    let untouched = PruneReport {
        cap_met: true,
        ..PruneReport::default()
    };
    assert_eq!(report, untouched);
}

#[test]
fn lru_prune_noop_when_under_cap() {
    let td = tempfile::tempdir().unwrap();
    let cache_root = td.path().join("cache");
    let producer = td.path().join("producer");
    let cache = CacheHandle::job_local(cache_root.clone());
    let (artifact, _) = file_artifact(&producer, b"small");
    cache
        .insert(invocation(b"entry"), &FileStage, &artifact, &producer)
        .unwrap();
    let freed = lru_prune(&cache_root, dir_size(&cache_root).unwrap() + 1).unwrap();
    assert_eq!(freed, 0);
}

#[test]
fn lru_prune_handles_missing_root() {
    // Nonexistent directory → 0 freed, no error.
    let freed = lru_prune(Path::new("/tmp/lamu-nonexistent-xyz-9999"), 1024).unwrap();
    assert_eq!(freed, 0);
}

/// Happy path for `write_atomic` itself (not just via `insert`):
/// bytes land at `dest`, and no sibling `.tmp.<pid>.<nanos>` file
/// survives. Direct regression test for the write→sync→rename
/// refactor that now propagates `sync_all()` errors (previously
/// `let _ = f.sync_all();` silently dropped a failed fsync, so
/// `insert()` could report `Ok(())` for bytes that were never made
/// durable — see `broker/footprint.rs::save()` for the identical
/// fix applied earlier to the footprint store).
#[test]
fn write_atomic_success_writes_bytes_and_leaves_no_tmp() {
    let td = tempfile::tempdir().unwrap();
    let dest = td.path().join("out.bin");
    write_atomic(&dest, b"hello").unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), b"hello");
    let tmp_remnants: Vec<_> = std::fs::read_dir(td.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(
        tmp_remnants.is_empty(),
        "no tmp file should remain after a successful write_atomic"
    );
}

/// A genuine fsync-failure injection (ENOSPC/EIO at fsync time) isn't
/// portably reachable from a `#[test]` without OS-level tricks or new
/// dependencies, and `broker/footprint.rs`'s own tests for the
/// identical fix don't attempt it either — so this instead forces a
/// *different* failure (`rename(tmp, dest)` onto an existing
/// directory) that routes through the SAME cleanup branch
/// (`if result.is_err() { remove_file(&tmp) }`) that a propagated
/// `sync_all()` error now also takes. Confirms the refactor didn't
/// regress tmp cleanup on error.
#[test]
fn write_atomic_cleans_up_tmp_on_failure() {
    let td = tempfile::tempdir().unwrap();
    let dest = td.path().join("out.bin");
    std::fs::create_dir_all(&dest).unwrap(); // dest occupied by a dir → rename fails
    let err = write_atomic(&dest, b"hello");
    assert!(err.is_err(), "rename onto an existing dir must fail");
    let tmp_remnants: Vec<_> = std::fs::read_dir(td.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(
        tmp_remnants.is_empty(),
        "tmp file must be cleaned up when write_atomic fails, not orphaned"
    );
}

#[test]
fn insert_creates_dir_atomically_no_tmp_remnants() {
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    let producer = td.path().join("producer");
    let h = CacheHandle::job_local(cache.clone());
    let key = invocation(b"k");
    let (artifact, _) = file_artifact(&producer, b"atomic");
    let content_id = h.insert(key, &FileStage, &artifact, &producer).unwrap();
    let entries: Vec<_> = [record_path(&cache, key), object_path(&cache, content_id)]
        .into_iter()
        .flat_map(|path| {
            std::fs::read_dir(path.parent().unwrap())
                .unwrap()
                .filter_map(|entry| entry.ok())
                .collect::<Vec<_>>()
        })
        .filter(|entry| entry.file_name().to_string_lossy().contains(".tmp."))
        .collect();
    assert!(
        entries.is_empty(),
        "no tmp files should survive successful insert"
    );
}

// ── #143: tiers and quarantine ──────────────────────────────────────

/// Names under `<base>/quarantine`.
fn quarantined(base: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(base.join(QUARANTINE_DIR))
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names
}

/// `<hex>-<unix_ms>`.
fn is_quarantine_name(name: &str, hex: &str) -> bool {
    name.strip_prefix(hex)
        .and_then(|rest| rest.strip_prefix('-'))
        .is_some_and(|stamp| !stamp.is_empty() && stamp.bytes().all(|b| b.is_ascii_digit()))
}

fn flip_last_byte(path: &Path) {
    let mut raw = std::fs::read(path).unwrap();
    *raw.last_mut().unwrap() ^= 0xFF;
    std::fs::write(path, raw).unwrap();
}

#[test]
fn cache_lookup_quarantines_a_corrupt_local_object_and_drops_its_record() {
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    let producer = td.path().join("producer");
    let h = CacheHandle::job_local(cache.clone());
    let key = invocation(b"quarantine-object");
    let (artifact, _) = file_artifact(&producer, b"quarantined payload");
    let content_id = h.insert(key, &FileStage, &artifact, &producer).unwrap();
    let object = object_path(&cache, content_id);
    flip_last_byte(&object);
    let corrupt = std::fs::read(&object).unwrap();

    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none()
    );
    let names = quarantined(&cache);
    assert_eq!(names.len(), 1, "{names:?}");
    assert!(
        is_quarantine_name(&names[0], &content_id.to_hex()),
        "{names:?}"
    );
    assert_eq!(
        std::fs::read(cache.join(QUARANTINE_DIR).join(&names[0])).unwrap(),
        corrupt,
        "the quarantined file is the corrupt object, as it was"
    );
    assert!(!object.exists(), "the corrupt object left its address");
    assert!(
        !record_path(&cache, key).exists(),
        "the record that pointed at it is dropped"
    );

    // The rerun's insert publishes a fresh pair that hits.
    h.insert(key, &FileStage, &artifact, &producer).unwrap();
    let hit = h
        .lookup(key, &FileStage, &td.path().join("consumer-2"))
        .expect("the republished entry hits");
    assert_eq!(hit.tier, CacheTier::Local);
    assert_eq!(
        std::fs::read(restored_file(&hit).path).unwrap(),
        b"quarantined payload"
    );
}

#[test]
fn cache_lookup_quarantines_a_corrupt_local_record() {
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    let producer = td.path().join("producer");
    let h = CacheHandle::job_local(cache.clone());
    let key = invocation(b"quarantine-record");
    let (artifact, _) = file_artifact(&producer, b"record payload");
    let content_id = h.insert(key, &FileStage, &artifact, &producer).unwrap();
    flip_last_byte(&record_path(&cache, key));

    assert!(
        h.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none()
    );
    let names = quarantined(&cache);
    assert_eq!(names.len(), 1, "{names:?}");
    assert!(is_quarantine_name(&names[0], &key.to_hex()), "{names:?}");
    assert!(!record_path(&cache, key).exists());
    assert!(
        object_path(&cache, content_id).exists(),
        "a sound object stays where it is"
    );
}

#[test]
fn cache_a_record_stored_under_another_key_is_corrupt() {
    let td = tempfile::tempdir().unwrap();
    let cache = td.path().join("cache");
    let producer = td.path().join("producer");
    let h = CacheHandle::job_local(cache.clone());
    let (artifact, _) = file_artifact(&producer, b"misfiled");
    let right = invocation(b"right");
    h.insert(right, &FileStage, &artifact, &producer).unwrap();
    let wrong = invocation(b"wrong");
    let store = BlockingObjectStore::filesystem(&cache);
    let record = store
        .get(ObjectKey::CacheInvocation(right))
        .unwrap()
        .unwrap();
    store
        .put(ObjectKey::CacheInvocation(wrong), &record)
        .unwrap();

    assert!(
        h.lookup(wrong, &FileStage, &td.path().join("consumer"))
            .is_none(),
        "a record must name the key it is stored under"
    );
    let names = quarantined(&cache);
    assert!(
        names.len() == 1 && is_quarantine_name(&names[0], &wrong.to_hex()),
        "{names:?}"
    );
    assert!(
        h.lookup(right, &FileStage, &td.path().join("consumer-right"))
            .is_some()
    );
}

#[test]
fn cache_quarantine_keeps_two_entries_from_one_millisecond_apart() {
    let td = tempfile::tempdir().unwrap();
    let key = ObjectKey::CacheInvocation(invocation(b"twice"));
    for round in 0..2u8 {
        let path = td.path().join(key.relative_path());
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, [round]).unwrap();
        quarantine_local(td.path(), key, "test");
    }
    let names = quarantined(td.path());
    assert_eq!(names.len(), 2, "{names:?}");
}

#[test]
fn cache_hits_report_their_tier() {
    let td = tempfile::tempdir().unwrap();
    let remote = BlockingObjectStore::filesystem(td.path().join("remote"));
    let key = invocation(b"tiers");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"tiered");
    let writer = CacheHandle::job_local(td.path().join("writer"))
        .with_remote(remote.clone())
        .with_custody(open_custody(td.path()));
    writer
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();

    let local = writer
        .lookup(key, &FileStage, &td.path().join("local-consumer"))
        .unwrap();
    assert_eq!(local.tier, CacheTier::Local);
    assert_eq!(local.tier.to_string(), "local");

    let cold = CacheHandle::job_local(td.path().join("cold"))
        .with_remote(remote)
        .with_custody(open_custody(td.path()));
    let first = cold
        .lookup(key, &FileStage, &td.path().join("cold-consumer"))
        .unwrap();
    assert_eq!(first.tier, CacheTier::Remote);
    assert_eq!(first.tier.to_string(), "remote");
    let second = cold
        .lookup(key, &FileStage, &td.path().join("cold-consumer-2"))
        .unwrap();
    assert_eq!(
        second.tier,
        CacheTier::Local,
        "the remote hit was written through"
    );
}

#[test]
fn cache_remote_tier_wins_over_the_remote_store() {
    let td = tempfile::tempdir().unwrap();
    let store_root = td.path().join("store");
    let tier_root = td.path().join("tier");
    let key = invocation(b"which-remote");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"tiered");
    let h = CacheHandle::job_local(td.path().join("job"))
        .with_remote(BlockingObjectStore::filesystem(&store_root))
        .with_remote_tier(Arc::new(BlockingObjectStore::filesystem(&tier_root)))
        .with_custody(open_custody(td.path()));
    let content_id = h.insert(key, &FileStage, &artifact, &producer).unwrap();
    assert!(record_path(&tier_root, key).is_file());
    assert!(object_path(&tier_root, content_id).is_file());
    assert!(
        !store_root.exists(),
        "the store is not written once a tier is set"
    );
    assert!(h.probe_presence(key).unwrap());
}

/// A tier that refuses every delete, around a filesystem store.
#[derive(Debug)]
struct NoDelete(BlockingObjectStore);

impl RemoteTier for NoDelete {
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>> {
        RemoteTier::get(&self.0, key)
    }
    fn put_if_absent(&self, key: &str, bytes: &[u8]) -> std::io::Result<bool> {
        RemoteTier::put_if_absent(&self.0, key, bytes)
    }
    fn exists(&self, key: &str) -> std::io::Result<bool> {
        RemoteTier::exists(&self.0, key)
    }
    fn delete(&self, _key: &str) -> std::io::Result<bool> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "this tier is append-only",
        ))
    }
    fn list_prefix(&self, prefix: &str) -> std::io::Result<Vec<String>> {
        RemoteTier::list_prefix(&self.0, prefix)
    }
}

#[test]
fn cache_a_corrupt_remote_envelope_is_deleted_from_the_tier() {
    let td = tempfile::tempdir().unwrap();
    let remote_root = td.path().join("remote");
    let tier: Arc<dyn RemoteTier> = Arc::new(BlockingObjectStore::filesystem(&remote_root));
    let key = invocation(b"remote-envelope");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"remote envelope payload");
    let content_id = CacheHandle::job_local(td.path().join("writer"))
        .with_remote_tier(tier.clone())
        .with_custody(open_custody(td.path()))
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    flip_last_byte(&object_path(&remote_root, content_id));

    let cold_root = td.path().join("cold");
    let cold = CacheHandle::job_local(cold_root.clone())
        .with_remote_tier(tier)
        .with_custody(open_custody(td.path()));
    assert!(
        cold.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none()
    );
    assert!(!object_path(&remote_root, content_id).exists());
    assert!(!record_path(&remote_root, key).exists());
    assert!(!object_path(&cold_root, content_id).exists());
    assert!(!record_path(&cold_root, key).exists());
}

#[test]
fn cache_a_corrupt_remote_payload_is_deleted_and_not_written_through() {
    let td = tempfile::tempdir().unwrap();
    let remote_root = td.path().join("remote");
    let remote = BlockingObjectStore::filesystem(&remote_root);
    let key = invocation(b"remote-payload");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"remote payload bytes");
    let content_id = CacheHandle::job_local(td.path().join("writer"))
        .with_remote(remote.clone())
        .with_custody(open_custody(td.path()))
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    // A sound envelope around a changed payload: only the cache's own
    // checks can tell.
    let object = ObjectKey::Artifact(content_id);
    let mut payload = remote.get(object).unwrap().unwrap();
    *payload.last_mut().unwrap() ^= 0xFF;
    remote.remove(object).unwrap();
    remote.put(object, &payload).unwrap();

    let cold_root = td.path().join("cold");
    let cold = CacheHandle::job_local(cold_root.clone())
        .with_remote(remote.clone())
        .with_custody(open_custody(td.path()));
    assert!(
        cold.lookup(key, &FileStage, &td.path().join("consumer"))
            .is_none()
    );
    assert!(!remote.contains(object).unwrap());
    assert!(!remote.contains(ObjectKey::CacheInvocation(key)).unwrap());
    assert!(
        !object_path(&cold_root, content_id).exists(),
        "the write-through copy of the corrupt object is taken back out"
    );
}

#[test]
fn cache_a_tier_that_cannot_delete_still_misses_on_corruption() {
    let td = tempfile::tempdir().unwrap();
    let remote_root = td.path().join("remote");
    let tier: Arc<dyn RemoteTier> =
        Arc::new(NoDelete(BlockingObjectStore::filesystem(&remote_root)));
    let key = invocation(b"append-only");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"append-only payload");
    let content_id = CacheHandle::job_local(td.path().join("writer"))
        .with_remote_tier(tier.clone())
        .with_custody(open_custody(td.path()))
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    flip_last_byte(&object_path(&remote_root, content_id));

    let cold = CacheHandle::job_local(td.path().join("cold"))
        .with_remote_tier(tier)
        .with_custody(open_custody(td.path()));
    for round in 0..2 {
        assert!(
            cold.lookup(
                key,
                &FileStage,
                &td.path().join(format!("consumer-{round}"))
            )
            .is_none(),
            "round {round}"
        );
    }
    assert!(
        object_path(&remote_root, content_id).exists(),
        "the tier kept it"
    );
}

// ── custody partitions (docs/EXPORT_BOUNDARY.md §10) ───────────────────

/// A recorded job `id` under `jobs`, Open (judged by a rule with nothing
/// restricted), with its runtime custody.
fn open_job(jobs: &Path, id: &str) -> Arc<crate::custody::gate::RunCustody> {
    let judged = crate::custody::gate::JudgedLaunch::judge_by(
        crate::custody::gate::testing::RuleJudge::new(),
        id,
        &jobs.join(id),
        &crate::tenant::Tenant::default(),
        crate::custody::LaunchInputs::default(),
        None,
        &[],
    );
    judged
        .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
        .unwrap();
    judged.run_custody()
}

/// A handle of job `run` over the shared cache `global`.
fn shared(td: &Path, global: &Path, run: &Arc<crate::custody::gate::RunCustody>) -> CacheHandle {
    CacheHandle::job_local(td.join("local").join(run.job_id()))
        .with_global(global.to_path_buf())
        .with_custody(run.clone())
}

/// An Open launch wrote the same global cache as a Restricted one, so an
/// Open job could restore what a Restricted one produced. The global cache
/// is split into `custody-v2/open` and `custody-v2/restricted`; each job
/// reads and writes its own side, and an Open entry records its writer.
#[test]
fn the_global_cache_is_partitioned_by_custody() {
    let td = tempfile::tempdir().unwrap();
    let jobs = td.path().join("jobs");
    let global = td.path().join("global");
    let writer = open_job(&jobs, "writer");
    let reader = open_job(&jobs, "reader");
    let tightened = open_job(&jobs, "tightened");
    tightened
        .tighten(crate::custody::Cause::Node { node: "0".into() }, Vec::new())
        .unwrap();
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"open bytes");
    let key = invocation(b"partitioned");
    let content = shared(td.path(), &global, &writer)
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    let open_root = global.join("custody-v2").join("open");
    assert!(record_path(&open_root, key).is_file());
    assert!(object_path(&open_root, content).is_file());
    assert!(!record_path(&global, key).exists(), "nothing at the root");
    let stored = BlockingObjectStore::filesystem(&open_root)
        .get(ObjectKey::CacheInvocation(key))
        .unwrap()
        .unwrap();
    let named = decode_record(&stored)
        .unwrap()
        .writer
        .expect("an Open entry names its writer");
    assert_eq!(
        (named.host, named.job, Some(named.record)),
        (
            crate::host_identity::hostname(),
            "writer".to_string(),
            writer.record_digest()
        )
    );
    let consumer = td.path().join("consumer");
    assert!(
        shared(td.path(), &global, &reader)
            .lookup(key, &FileStage, &consumer)
            .is_some(),
        "an Open job reads the Open side"
    );
    assert!(
        shared(td.path(), &global, &tightened)
            .lookup(key, &FileStage, &consumer)
            .is_none(),
        "a Restricted job does not"
    );
    // A Restricted job writes the restricted side, which no Open job reads.
    let (restricted, _) = file_artifact(&td.path().join("r-producer"), b"restricted bytes");
    let other = invocation(b"restricted");
    shared(td.path(), &global, &tightened)
        .insert(
            other,
            &FileStage,
            &restricted,
            &td.path().join("r-producer"),
        )
        .unwrap();
    assert!(record_path(&global.join("custody-v2").join("restricted"), other).is_file());
    assert!(
        shared(td.path(), &global, &reader)
            .lookup(other, &FileStage, &consumer)
            .is_none()
    );
}

/// CACHE-3: a writer is a host name, a job id and the SHA-256 of the
/// job's custody record, and every entry the job writes to a shared tier
/// carries all three, so anyone who could write the tier could name an
/// Open job of this host in a record of their own, for content of their
/// own, and an Open launch here took it. A record that names a writer
/// carries the seal its host's key gives it: one whose seal is not this
/// host's, or that has none (version 2), is a miss, and an insert replaces
/// it.
#[test]
fn an_entry_naming_a_writer_is_taken_only_under_its_hosts_seal() {
    let td = tempfile::tempdir().unwrap();
    let jobs = td.path().join("jobs");
    let global = td.path().join("global");
    let writer = open_job(&jobs, "writer");
    let reader = open_job(&jobs, "reader");
    let insert = |key, body: &[u8]| {
        let producer = td
            .path()
            .join(format!("p-{}", uuid::Uuid::new_v4().simple()));
        let (artifact, _) = file_artifact(&producer, body);
        shared(td.path(), &global, &writer)
            .insert(key, &FileStage, &artifact, &producer)
            .unwrap()
    };
    let read = |key| {
        let into = td
            .path()
            .join(format!("c-{}", uuid::Uuid::new_v4().simple()));
        shared(td.path(), &global, &reader)
            .lookup(key, &FileStage, &into)
            .map(|hit| hit.content_id)
    };
    let key = invocation(b"sealed");
    let genuine_content = insert(key, b"what the writer produced");
    let other_content = insert(invocation(b"other"), b"what a tier writer wants run");
    let store = BlockingObjectStore::filesystem(global.join("custody-v2").join("open"));
    let record_key = ObjectKey::CacheInvocation(key);
    let genuine = decode_record(&store.get(record_key).unwrap().unwrap()).unwrap();
    assert_eq!(genuine.version, CACHE_RECORD_VERSION_WRITER);
    assert!(genuine.seal.is_some(), "an Open entry is sealed");
    assert!(
        seal::key_path(&jobs).unwrap().is_file(),
        "the key lives beside the jobs directory"
    );
    assert_eq!(read(key), Some(genuine_content), "a sealed entry is taken");

    let plant = |record: &CacheRecord| {
        store.remove(record_key).unwrap();
        store
            .put(record_key, &encode_record(record).unwrap())
            .unwrap();
    };
    // The genuine writer and seal, other content.
    let mut forged = genuine.clone();
    forged.content_id = other_content;
    plant(&forged);
    assert_eq!(read(key), None, "a seal of other fields is a miss");
    // Sealed by a key not this host's.
    forged.seal = seal::seal(&[7; 32], &forged);
    plant(&forged);
    assert_eq!(read(key), None, "another key's seal is a miss");
    // Version 2: a writer and no seal.
    forged.version = 2;
    forged.seal = None;
    plant(&forged);
    assert_eq!(read(key), None, "an unsealed writer is a miss");
    // The writer's next insert replaces the forged entry.
    assert_eq!(insert(key, b"what the writer produced"), genuine_content);
    assert_eq!(read(key), Some(genuine_content));
}

/// An Open entry is taken only while the job that wrote it is still
/// effectively Open: once the sweep revokes the writer, an Open launch
/// never hits its entry again.
#[test]
fn an_open_launch_never_hits_an_entry_of_a_revoked_writer() {
    let td = tempfile::tempdir().unwrap();
    let jobs = td.path().join("jobs");
    let global = td.path().join("global");
    let writer = open_job(&jobs, "writer");
    let reader = open_job(&jobs, "reader");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"bytes the writer read");
    let key = invocation(b"revoked");
    shared(td.path(), &global, &writer)
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    let consumer = td.path().join("consumer");
    assert!(
        shared(td.path(), &global, &reader)
            .lookup(key, &FileStage, &consumer)
            .is_some()
    );
    crate::custody::record::append_log(
        &jobs.join("writer"),
        &crate::custody::LogEntry::Revoked {
            at_unix: 1,
            epoch: 2,
            reasons: vec![crate::custody::Reason {
                code: crate::custody::ReasonCode::RestrictedRecord,
                origin: None,
                pointer: String::new(),
            }],
        },
    )
    .unwrap();
    assert!(
        shared(td.path(), &global, &reader)
            .lookup(key, &FileStage, &consumer)
            .is_none(),
        "the revoked writer's entry is not taken"
    );
    // An entry that names no writer is not taken either.
    let open_store = BlockingObjectStore::filesystem(global.join("custody-v2").join("open"));
    let record_key = ObjectKey::CacheInvocation(key);
    let mut record = decode_record(&open_store.get(record_key).unwrap().unwrap()).unwrap();
    record.version = CACHE_RECORD_VERSION;
    record.writer = None;
    open_store.remove(record_key).unwrap();
    open_store
        .put(record_key, &encode_record(&record).unwrap())
        .unwrap();
    assert!(
        shared(td.path(), &global, &reader)
            .lookup(key, &FileStage, &consumer)
            .is_none()
    );
}

/// One argument text (`data/rec.edf`) names other bytes in another folder:
/// an Open node's key is salted with the digest of what its arguments
/// resolved to, so the two never share an entry, while the same folder
/// keeps one.
#[test]
fn one_argument_text_in_two_folders_never_shares_an_entry() {
    let td = tempfile::tempdir().unwrap();
    let args = serde_json::json!({ "data": "data/rec.edf" });
    let salt = |folder: &str, body: &[u8]| {
        let dir = td.path().join(folder);
        std::fs::create_dir_all(dir.join("data")).unwrap();
        std::fs::write(dir.join("data").join("rec.edf"), body).unwrap();
        let plan = crate::framework::plan::CompiledPlan::args_only_for_test(
            serde_json::json!({}),
            vec![serde_json::json!({ "cwd": dir }), args.clone()],
            Vec::new(),
        );
        let judged = crate::custody::gate::JudgedLaunch::judge_by(
            crate::custody::gate::testing::RuleJudge::new(),
            folder,
            &td.path().join("jobs").join(folder),
            &crate::tenant::Tenant::default(),
            crate::custody::LaunchInputs::of_plan(&plan),
            Some(&plan),
            &[],
        );
        judged
            .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
            .unwrap();
        judged
            .run_custody()
            .gate_node("1", &args)
            .unwrap()
            .expect("Open")
    };
    let key = invocation(b"same text");
    let (a, b) = (salt("a", b"one"), salt("b", b"two"));
    assert_ne!(salted_with_reads(key, &a), salted_with_reads(key, &b));
    assert_eq!(salted_with_reads(key, &a), salted_with_reads(key, &a));
    assert_ne!(
        salted_with_reads(key, &a),
        key,
        "an Open node's key is salted"
    );
}

/// The remote tier is shared by every host. A custody-partitioned handle
/// uses it only while the job is Open: a job that tightens stops reading
/// and writing it. (The launch opens it at the Open partition:
/// `cli::recipe::remote_cache`'s `the_remote_tier_uses_the_custody_v2_prefix`.)
#[test]
fn a_tightened_job_stops_using_the_remote_tier() {
    let td = tempfile::tempdir().unwrap();
    let jobs = td.path().join("jobs");
    let remote_root = td.path().join("remote");
    let tier: Arc<dyn RemoteTier> = Arc::new(BlockingObjectStore::filesystem(&remote_root));
    let run = open_job(&jobs, "remote-writer");
    let handle = |run: &Arc<crate::custody::gate::RunCustody>, name: &str| {
        CacheHandle::job_local(td.path().join(name))
            .with_remote_tier(tier.clone())
            .with_custody(run.clone())
    };
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"remote bytes");
    let key = invocation(b"remote open");
    let content = handle(&run, "w")
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    assert!(record_path(&remote_root, key).is_file());
    assert!(object_path(&remote_root, content).is_file());
    let reader = open_job(&jobs, "remote-reader");
    let hit = handle(&reader, "r")
        .lookup(key, &FileStage, &td.path().join("consumer"))
        .expect("an Open job reads the tier");
    assert_eq!(hit.tier, CacheTier::Remote);
    // Tightened: neither read nor written.
    reader
        .tighten(crate::custody::Cause::Node { node: "0".into() }, Vec::new())
        .unwrap();
    assert!(
        handle(&reader, "r2")
            .lookup(key, &FileStage, &td.path().join("consumer2"))
            .is_none()
    );
    let other = invocation(b"after tightening");
    let (artifact, _) = file_artifact(&td.path().join("p2"), b"later bytes");
    handle(&reader, "r3")
        .insert(other, &FileStage, &artifact, &td.path().join("p2"))
        .unwrap();
    assert!(!record_path(&remote_root, other).exists());
}

/// Append a revocation to the log of job `id` under `jobs`, as the sweep
/// does when a registry change restricts what it read.
fn revoke(jobs: &Path, id: &str) {
    crate::custody::record::append_log(
        &jobs.join(id),
        &crate::custody::LogEntry::Revoked {
            at_unix: 1,
            epoch: 2,
            reasons: vec![crate::custody::Reason {
                code: crate::custody::ReasonCode::RestrictedRecord,
                origin: None,
                pointer: String::new(),
            }],
        },
    )
    .unwrap();
}

/// AL-L1: the writer of an Open entry was a file beside its record,
/// written before the record and replaced by every insert. An Open job that
/// re-ran a stage whose entry a revoked job had written recorded itself as
/// the writer, and its record lost to the one already there, so a third
/// job restored the revoked job's bytes as Open; a second writer of the
/// same bytes took the entry over the same way. The writer is part of the
/// entry's invocation record: an insert replaces an entry whose writer is
/// no longer Open, and never takes over one whose writer is.
#[test]
fn a_cache_writer_is_bound_to_its_entry() {
    let td = tempfile::tempdir().unwrap();
    let jobs = td.path().join("jobs");
    let global = td.path().join("global");
    let insert = |run: &Arc<crate::custody::gate::RunCustody>, key, body: &[u8]| {
        let producer = td
            .path()
            .join(format!("p-{}", uuid::Uuid::new_v4().simple()));
        let (artifact, _) = file_artifact(&producer, body);
        shared(td.path(), &global, run).insert(key, &FileStage, &artifact, &producer)
    };
    let bytes_of = |run: &Arc<crate::custody::gate::RunCustody>, key| {
        let into = td
            .path()
            .join(format!("c-{}", uuid::Uuid::new_v4().simple()));
        shared(td.path(), &global, run)
            .lookup(key, &FileStage, &into)
            .map(|hit| std::fs::read(restored_file(&hit).path).unwrap())
    };

    // Other bytes, after the writer was revoked.
    let key = invocation(b"bound");
    let revoked = open_job(&jobs, "revoked");
    insert(&revoked, key, b"what the revoked job read").unwrap();
    revoke(&jobs, "revoked");
    let rerun = open_job(&jobs, "rerun");
    assert_eq!(bytes_of(&rerun, key), None, "the revoked writer's entry");
    let inserted = insert(&rerun, key, b"what an open job read");
    let third = open_job(&jobs, "third");
    let got = bytes_of(&third, key);
    assert_ne!(
        got.as_deref(),
        Some(&b"what the revoked job read"[..]),
        "a third job never gets the revoked bytes"
    );
    inserted.unwrap();
    assert_eq!(
        got.as_deref(),
        Some(&b"what an open job read"[..]),
        "the open job's entry took the revoked one's place"
    );

    // The same bytes from a second writer, then the first is revoked.
    let key = invocation(b"taken over");
    let first = open_job(&jobs, "first");
    insert(&first, key, b"the same bytes").unwrap();
    let second = open_job(&jobs, "second");
    insert(&second, key, b"the same bytes").unwrap();
    revoke(&jobs, "first");
    assert_eq!(
        bytes_of(&third, key),
        None,
        "the entry is still its first writer's"
    );
}

/// AL-L4: a remote entry named no writer, so a launch restored the bytes
/// of a job revoked since it wrote them, and a remote hit copied into the
/// shared cache recorded the reader as its writer. A remote entry names
/// its writer, a launch takes it only while that writer is Open, and the
/// copy keeps the original writer.
#[test]
fn a_remote_entry_of_a_revoked_writer_is_never_taken() {
    let td = tempfile::tempdir().unwrap();
    let jobs = td.path().join("jobs");
    let global = td.path().join("global");
    let tier: Arc<dyn RemoteTier> =
        Arc::new(BlockingObjectStore::filesystem(td.path().join("remote")));
    let remote = |run: &Arc<crate::custody::gate::RunCustody>| {
        CacheHandle::job_local(
            td.path()
                .join(format!("l-{}", uuid::Uuid::new_v4().simple())),
        )
        .with_remote_tier(tier.clone())
        .with_custody(run.clone())
    };
    let insert = |run: &Arc<crate::custody::gate::RunCustody>, key, body: &[u8]| {
        let producer = td
            .path()
            .join(format!("p-{}", uuid::Uuid::new_v4().simple()));
        let (artifact, _) = file_artifact(&producer, body);
        remote(run)
            .insert(key, &FileStage, &artifact, &producer)
            .unwrap();
    };
    let into = || {
        td.path()
            .join(format!("c-{}", uuid::Uuid::new_v4().simple()))
    };

    let key = invocation(b"remote revoked");
    let writer = open_job(&jobs, "remote-writer");
    insert(&writer, key, b"what the writer read");
    let reader = open_job(&jobs, "remote-reader");
    let hit = remote(&reader)
        .lookup(key, &FileStage, &into())
        .expect("an Open writer's entry");
    assert_eq!(hit.tier, CacheTier::Remote);
    revoke(&jobs, "remote-writer");
    assert!(
        remote(&reader).lookup(key, &FileStage, &into()).is_none(),
        "the revoked writer's remote entry is not taken"
    );

    // Copied into the shared cache, the entry keeps its writer.
    let key = invocation(b"remote copied");
    let writer = open_job(&jobs, "copied-writer");
    insert(&writer, key, b"copied bytes");
    let copier = open_job(&jobs, "copier");
    let hit = remote(&copier)
        .with_global(global.clone())
        .lookup(key, &FileStage, &into())
        .expect("an Open writer's entry");
    assert_eq!(hit.tier, CacheTier::Remote);
    assert!(
        shared(td.path(), &global, &copier)
            .lookup(key, &FileStage, &into())
            .is_some(),
        "written through to the shared cache"
    );
    revoke(&jobs, "copied-writer");
    assert!(
        shared(td.path(), &global, &copier)
            .lookup(key, &FileStage, &into())
            .is_none(),
        "the copy is still the revoked writer's, not the reader's"
    );
}

/// CACHE-1: the remote write-through asked `is_open` alone, which reads the
/// job's log and never the registry: a restriction that committed while the
/// node ran (a registry write no sweep had reached) left the job Open
/// there, and its output went to the shared remote tier. The job's custody
/// is settled at the restriction epoch right before the write: a job no
/// longer Open writes nothing through, and its entry goes to the restricted
/// partition, naming no writer.
#[test]
fn a_restriction_the_log_never_saw_keeps_an_output_off_the_remote_tier() {
    use crate::framework::object_store::{BlockingObjectStore, ObjectKey};
    let td = tempfile::tempdir().unwrap();
    let remote = BlockingObjectStore::filesystem(td.path().join("remote"));
    let judge = crate::custody::gate::testing::RuleJudge::new();
    let mut inputs = crate::custody::LaunchInputs::default();
    inputs.push(
        crate::custody::Origin::LaunchOptions,
        serde_json::json!({ "data": "/srv/site/rec.edf" }),
    );
    let judged = crate::custody::gate::JudgedLaunch::judge_by(
        judge.clone(),
        "late",
        &td.path().join("late"),
        &crate::tenant::Tenant::default(),
        inputs,
        None,
        &[],
    );
    judged
        .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
        .unwrap();
    let run = judged.run_custody();
    let handle = CacheHandle::job_local(td.path().join("late-cache"))
        .with_remote(remote.clone())
        .with_custody(run.clone());
    // The registry restricts what the job read while its node ran.
    judge.restrict("/srv/site");
    judge.bump_epoch();
    assert!(run.is_open(), "the job's log has no word of it");
    let key = invocation(b"late");
    let producer = td.path().join("producer");
    let (artifact, _) = file_artifact(&producer, b"restricted after launch");
    let content_id = handle
        .insert(key, &FileStage, &artifact, &producer)
        .unwrap();
    assert!(
        !remote.contains(ObjectKey::CacheInvocation(key)).unwrap(),
        "no invocation record went through"
    );
    assert!(
        !remote.contains(ObjectKey::Artifact(content_id)).unwrap(),
        "no content object went through"
    );
    assert!(!run.is_open(), "the job was revoked");
}
