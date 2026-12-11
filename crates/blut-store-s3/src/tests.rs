// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the S3 tier without a network: the engine's conformance suite over
//! `object_store`'s in-memory and local filesystem stores behind the same
//! adapter, plus location parsing, redaction and provider failure handling.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use async_trait::async_trait;
use blut::framework::object_store::ObjectKey;
use blut::framework::store_backend::conformance::run_conformance;
use blut::framework::store_backend::{LocalDirBackend, RemoteTier, StoreBackend};
use blut::framework::{ArtifactContentId, ContentHash, InvocationKey};
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    ObjectStoreExt, PutMode, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};

use crate::env::AwsEnv;
use crate::location::S3Location;
use crate::{S3Backend, open_with};

/// A credential value that must never appear in any output.
const SENTINEL: &str = "sentinel-credential-value";

fn env_with_sentinel() -> AwsEnv {
    AwsEnv::from_pairs([
        ("AWS_ACCESS_KEY_ID", "sentinel-key-id-value"),
        ("AWS_SECRET_ACCESS_KEY", SENTINEL),
        ("AWS_REGION", "us-east-1"),
        ("HOME", "/not-an-aws-variable"),
    ])
}

/// Serves `s3://` over one shared local store, through the same location
/// parsing, prefix joining, envelope and adapter as [`S3Backend`].
struct LocalBackend {
    client: Arc<dyn ObjectStore>,
    env: AwsEnv,
}

impl LocalBackend {
    fn new(client: impl ObjectStore) -> Self {
        Self {
            client: Arc::new(client),
            env: env_with_sentinel(),
        }
    }
}

impl StoreBackend for LocalBackend {
    fn scheme(&self) -> &str {
        S3Backend::SCHEME
    }

    fn open(&self, location: &str, prefix: &str) -> anyhow::Result<Arc<dyn RemoteTier>> {
        let client = self.client.clone();
        let tier = open_with(location, prefix, self.env.clone(), |_, _| Ok(client))?;
        Ok(Arc::new(tier))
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

#[test]
fn conformance_passes_over_the_in_memory_store() {
    let backend = LocalBackend::new(InMemory::new());
    run_conformance(&backend, "s3://bucket/runs").unwrap();
    run_conformance(&backend, "s3://bucket").unwrap();
}

#[test]
fn conformance_passes_over_the_local_file_system_store() {
    let dir = tempfile::tempdir().unwrap();
    let backend = LocalBackend::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap());
    run_conformance(&backend, "s3://bucket/runs/nested").unwrap();
}

/// The objects are the engine's: what the tier writes is byte-identical to
/// what the engine's own directory store writes for the same key and bytes,
/// at the same path beneath the prefix, and each reads the other's.
#[test]
fn objects_are_byte_identical_to_the_engines_own_store() {
    let ours = tempfile::tempdir().unwrap();
    let engine = tempfile::tempdir().unwrap();
    let tier = LocalBackend::new(LocalFileSystem::new_with_prefix(ours.path()).unwrap())
        .open("s3://bucket/runs", "cache")
        .unwrap();
    let engine_tier = LocalDirBackend::new()
        .open(engine.path().to_str().unwrap(), "cache")
        .unwrap();

    let payloads = [
        (artifact_key("identical"), b"artifact payload".to_vec()),
        (record_key("identical"), Vec::new()),
    ];
    for (key, bytes) in &payloads {
        assert!(tier.put_if_absent(key, bytes).unwrap());
        assert!(engine_tier.put_if_absent(key, bytes).unwrap());
        let ours = std::fs::read(ours.path().join("runs/cache").join(key)).unwrap();
        let theirs = std::fs::read(engine.path().join("cache").join(key)).unwrap();
        assert_eq!(ours, theirs, "{key}");
        assert!(ours.len() > bytes.len(), "the object is enveloped");
    }

    // Each reads what the other wrote.
    let ours_over_engine_dir =
        LocalBackend::new(LocalFileSystem::new_with_prefix(engine.path()).unwrap())
            .open("s3://bucket", "cache")
            .unwrap();
    for (key, bytes) in &payloads {
        assert_eq!(
            ours_over_engine_dir.get(key).unwrap().as_ref(),
            Some(bytes),
            "{key}"
        );
    }
    let mut listed = ours_over_engine_dir.list_prefix("").unwrap();
    listed.sort();
    let mut keys: Vec<String> = payloads.iter().map(|(key, _)| key.clone()).collect();
    keys.sort();
    assert_eq!(listed, keys);
}

#[test]
fn a_changed_object_reads_as_invalid_data() {
    let dir = tempfile::tempdir().unwrap();
    let tier = LocalBackend::new(LocalFileSystem::new_with_prefix(dir.path()).unwrap())
        .open("s3://bucket", "cache")
        .unwrap();
    let key = artifact_key("changed");
    assert!(tier.put_if_absent(&key, b"original bytes").unwrap());
    let path = dir.path().join("cache").join(&key);
    let mut stored = std::fs::read(&path).unwrap();
    *stored.last_mut().unwrap() ^= 0xFF;
    std::fs::write(&path, stored).unwrap();
    let error = tier.get(&key).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "{error}");
}

#[test]
fn keys_outside_the_layout_are_invalid_input_and_foreign_objects_are_not_listed() {
    let client = Arc::new(InMemory::new());
    let tier = open_with("s3://bucket", "cache", AwsEnv::default(), {
        let client = client.clone();
        move |_, _| Ok(client)
    })
    .unwrap();
    let hex = "ab".repeat(32);
    for bad in [
        String::new(),
        "v1/artifacts".to_string(),
        format!("v1/nope/{hex}"),
        format!("v2/artifacts/{hex}"),
        format!("v1/artifacts/{}", hex.to_uppercase()),
        format!("../v1/artifacts/{hex}"),
        format!("x/v1/artifacts/{hex}"),
    ] {
        let error = tier.get(&bad).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{bad:?}");
        let error = tier.put_if_absent(&bad, b"x").unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{bad:?}");
    }

    let key = artifact_key("listed");
    assert!(tier.put_if_absent(&key, b"x").unwrap());
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for foreign in [
            "cache/readme.txt".to_string(),
            "cache/v1/artifacts/not-hex".to_string(),
            format!("cache/v1/artifacts/{hex}/nested"),
            format!("elsewhere/v1/artifacts/{hex}"),
        ] {
            client
                .put(
                    &Path::parse(foreign).unwrap(),
                    PutPayload::from_static(b"x"),
                )
                .await
                .unwrap();
        }
    });
    assert_eq!(tier.list_prefix("").unwrap(), vec![key.clone()]);
    assert_eq!(tier.list_prefix("v1/art").unwrap(), vec![key.clone()]);
    assert_eq!(tier.list_prefix(&key).unwrap(), vec![key]);
    assert!(tier.list_prefix("v1//").unwrap().is_empty());
    assert!(tier.list_prefix("v1/../").unwrap().is_empty());
}

#[test]
fn locations_with_credentials_port_or_query_are_refused_without_echo() {
    for bad in [
        format!("s3://user:{SENTINEL}@bucket/runs"),
        format!("s3://{SENTINEL}@bucket/runs"),
        "s3://bucket:9000/runs".to_string(),
        format!("s3://bucket/runs?token={SENTINEL}"),
        format!("s3://bucket/runs#{SENTINEL}"),
        "s3:///runs".to_string(),
        "s3://".to_string(),
        format!("s3://bad%20{SENTINEL}/runs"),
        format!("gs://{SENTINEL}/runs"),
        format!("not a url {SENTINEL}"),
    ] {
        let error = S3Location::parse(&bad).unwrap_err().to_string();
        assert!(!error.contains(SENTINEL), "{bad:?} echoed: {error}");
        let error = S3Backend::new()
            .open(&bad, "cache")
            .unwrap_err()
            .to_string();
        assert!(!error.contains(SENTINEL), "{bad:?} echoed: {error}");
    }
    let error = S3Location::parse(&format!("s3://user:{SENTINEL}@bucket"))
        .unwrap_err()
        .to_string();
    assert!(error.contains("AWS_*"), "{error}");
}

#[test]
fn locations_parse_to_bucket_and_path() {
    let parsed = |location: &str| S3Location::parse(location).unwrap();
    assert_eq!(
        parsed("s3://bucket"),
        S3Location {
            bucket: "bucket".into(),
            path: String::new()
        }
    );
    assert_eq!(parsed("s3://bucket/").path, "");
    assert_eq!(parsed("S3://my-bucket.v2/runs/a/").bucket, "my-bucket.v2");
    assert_eq!(parsed("s3://bucket/runs/a/").path, "runs/a");
    assert_eq!(parsed(" s3://bucket/runs ").path, "runs");
    assert_eq!(parsed("s3://bucket/runs").redacted(), "s3://bucket/…");
    assert_eq!(
        crate::location::join_prefix("runs/a", "cache"),
        "runs/a/cache"
    );
    assert_eq!(crate::location::join_prefix("", "/cache/t/"), "cache/t");
    assert_eq!(crate::location::join_prefix("/runs/", ""), "runs");
}

#[test]
fn a_plain_http_endpoint_is_refused_unless_allowed() {
    let open = |pairs: &[(&str, &str)]| {
        let mut env: Vec<(&str, &str)> = vec![
            ("AWS_ACCESS_KEY_ID", "sentinel-key-id-value"),
            ("AWS_SECRET_ACCESS_KEY", SENTINEL),
        ];
        env.extend_from_slice(pairs);
        crate::open_with(
            "s3://bucket/runs",
            "cache",
            AwsEnv::from_pairs(env),
            crate::build_s3_client,
        )
    };
    for name in ["AWS_ENDPOINT", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"] {
        let error = open(&[(name, "http://127.0.0.1:9/")])
            .unwrap_err()
            .to_string();
        assert!(error.contains("AWS_ALLOW_HTTP"), "{error}");
        assert!(error.contains("127.0.0.1:9"), "{error}");
        assert!(!error.contains(SENTINEL), "{error}");
        open(&[(name, "http://127.0.0.1:9/"), ("AWS_ALLOW_HTTP", "true")]).unwrap();
        open(&[(name, "https://127.0.0.1:9/")]).unwrap();
    }
    open(&[]).unwrap();
}

/// A real S3 tier: opening it does no network I/O, and neither it nor the
/// backend shows a credential.
#[test]
fn an_s3_tier_shows_scheme_and_bucket_only() {
    let tier = crate::open_with(
        "s3://bucket/private-prefix",
        "cache",
        env_with_sentinel(),
        crate::build_s3_client,
    )
    .unwrap();
    let shown = format!("{tier:?}");
    assert!(shown.contains("s3://bucket/…"), "{shown}");
    for hidden in [SENTINEL, "sentinel-key-id-value", "private-prefix"] {
        assert!(!shown.contains(hidden), "{shown}");
    }
    let shown = format!("{:?}", env_with_sentinel());
    assert!(!shown.contains(SENTINEL) && shown.contains("AWS_SECRET_ACCESS_KEY"));
    let shown = format!("{:?}", env_with_sentinel().redactor());
    assert!(!shown.contains(SENTINEL), "{shown}");
}

#[test]
fn credentials_in_a_provider_error_are_redacted() {
    let backend = LocalBackend::new(Faulty::new(Fault::LeaksCredentials));
    let tier = backend.open("s3://bucket", "cache").unwrap();
    for error in [
        tier.get(&artifact_key("leak")).unwrap_err(),
        tier.list_prefix("").unwrap_err(),
    ] {
        let text = error.to_string();
        assert!(text.contains("<redacted>"), "{text}");
        assert!(!text.contains(SENTINEL), "{text}");
        assert!(!text.contains("sentinel-key-id-value"), "{text}");
        assert_ne!(error.kind(), std::io::ErrorKind::InvalidData);
    }
}

#[test]
fn an_endpoint_without_conditional_writes_is_named() {
    for fault in [Fault::NotImplemented, Fault::B2Response] {
        let tier = LocalBackend::new(Faulty::new(fault))
            .open("s3://bucket", "cache")
            .unwrap();
        let error = tier.put_if_absent(&artifact_key("b2"), b"x").unwrap_err();
        let text = error.to_string();
        assert!(text.contains("If-None-Match"), "{text}");
        assert!(text.contains("Backblaze B2 does not"), "{text}");
        assert_ne!(error.kind(), std::io::ErrorKind::InvalidData);
    }
    // Transient and permission failures keep their own error.
    let generic = |message: &str| object_store::Error::Generic {
        store: "S3",
        source: message.to_string().into(),
    };
    assert!(crate::tier::rejects_conditional_put(&generic(B2_RESPONSE)));
    assert!(!crate::tier::rejects_conditional_put(&generic(
        "Server returned non-2xx status code: 503 Service Unavailable: SlowDown"
    )));
    assert!(!crate::tier::rejects_conditional_put(&generic(
        "Server returned non-2xx status code: 403 Forbidden: AccessDenied"
    )));
}

/// AWS answers a conditional write of a key another conditional write is
/// still creating with `409 Conflict`, which `object_store` reports as
/// "already exists" although nothing is visible yet. The write is tried
/// again until the other settles. Here the other write never happens, so
/// the fourth attempt stores.
#[test]
fn a_conflict_with_an_invisible_object_is_retried() {
    let faulty = Faulty::new(Fault::InFlightConflicts(3));
    let creates = faulty.creates.clone();
    let tier = LocalBackend::new(faulty)
        .open("s3://bucket", "cache")
        .unwrap();
    let key = artifact_key("in-flight");
    assert!(tier.put_if_absent(&key, b"payload").unwrap());
    assert_eq!(creates.load(Ordering::SeqCst), 4);
    assert_eq!(tier.get(&key).unwrap().as_deref(), Some(&b"payload"[..]));
    // A visible object ends it at once.
    assert!(!tier.put_if_absent(&key, b"payload").unwrap());
    assert_eq!(creates.load(Ordering::SeqCst), 5);
}

/// A conflict that never becomes visible is a failed write, not an object
/// that is present and not a corrupt one.
#[test]
fn a_conflict_that_never_settles_is_a_failed_write() {
    let faulty = Faulty::new(Fault::InFlightConflicts(u32::MAX));
    let creates = faulty.creates.clone();
    let tier = LocalBackend::new(faulty)
        .open("s3://bucket", "cache")
        .unwrap();
    let key = artifact_key("never-settles");
    let error = tier.put_if_absent(&key, b"payload").unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::Other, "{error}");
    assert!(error.to_string().contains("conflicting write"), "{error}");
    assert_eq!(creates.load(Ordering::SeqCst), 8);
    assert!(!tier.exists(&key).unwrap());
}

/// The engine opens, calls and drops a tier on its own runtime's threads.
#[tokio::test(flavor = "current_thread")]
async fn a_tier_works_and_drops_inside_a_current_thread_runtime() {
    exercise_inside_a_runtime();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_tier_works_and_drops_inside_a_multi_thread_runtime() {
    exercise_inside_a_runtime();
}

fn exercise_inside_a_runtime() {
    let tier = LocalBackend::new(InMemory::new())
        .open("s3://bucket", "cache")
        .unwrap();
    let key = artifact_key("inside");
    assert!(tier.put_if_absent(&key, b"bytes").unwrap());
    assert!(tier.exists(&key).unwrap());
    assert_eq!(tier.get(&key).unwrap().as_deref(), Some(&b"bytes"[..]));
    assert_eq!(tier.list_prefix("").unwrap(), vec![key.clone()]);
    assert!(tier.delete(&key).unwrap());
    drop(tier);
}

#[test]
fn the_backend_registers_for_the_s3_scheme() {
    let mut reg = blut::framework::Registry::new();
    reg.register_store_backend(Box::new(S3Backend::default()));
    assert_eq!(S3Backend::new().scheme(), "s3");
}

const B2_RESPONSE: &str = "Error performing PUT https://s3.example.invalid/b/k in 1.2s, \
    after 10 retries: Server returned non-2xx status code: 501 Not Implemented: \
    <?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<Error>\n    \
    <Code>NotImplemented</Code>\n    <Message>A header you provided implies \
    functionality that is not implemented</Message>\n</Error>";

#[derive(Clone, Copy, Debug)]
enum Fault {
    /// `put` with `PutMode::Create` is not implemented by the client.
    NotImplemented,
    /// The endpoint answers a create-only `PUT` the way Backblaze B2 does.
    B2Response,
    /// Reads and lists fail with an error that repeats the credentials.
    LeaksCredentials,
    /// The first `n` create-only writes report "already exists" without
    /// anything being stored, like AWS's `409` for a write still in flight.
    InFlightConflicts(u32),
}

/// An in-memory store with one injected fault.
#[derive(Debug)]
struct Faulty {
    inner: InMemory,
    fault: Fault,
    creates: Arc<AtomicU32>,
}

impl Faulty {
    fn new(fault: Fault) -> Self {
        Self {
            inner: InMemory::new(),
            fault,
            creates: Arc::new(AtomicU32::new(0)),
        }
    }

    fn leak() -> object_store::Error {
        object_store::Error::Generic {
            store: "S3",
            source: format!(
                "403 Forbidden: <AWSAccessKeyId>sentinel-key-id-value</AWSAccessKeyId> \
                 signed with {SENTINEL}"
            )
            .into(),
        }
    }
}

impl std::fmt::Display for Faulty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Faulty({:?})", self.fault)
    }
}

#[async_trait]
impl ObjectStore for Faulty {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        opts: PutOptions,
    ) -> object_store::Result<PutResult> {
        if matches!(opts.mode, PutMode::Create) {
            let attempt = self.creates.fetch_add(1, Ordering::SeqCst);
            match self.fault {
                Fault::NotImplemented => {
                    return Err(object_store::Error::NotImplemented {
                        operation: "`put_opts` with mode `PutMode::Create`".into(),
                        implementer: self.to_string(),
                    });
                }
                Fault::B2Response => {
                    return Err(object_store::Error::Generic {
                        store: "S3",
                        source: B2_RESPONSE.into(),
                    });
                }
                Fault::InFlightConflicts(n) if attempt < n => {
                    return Err(object_store::Error::AlreadyExists {
                        path: location.to_string(),
                        source: "409 Conflict: ConditionalRequestConflict".into(),
                    });
                }
                _ => {}
            }
        }
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        opts: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        if matches!(self.fault, Fault::LeaksCredentials) {
            return Err(Self::leak());
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        if matches!(self.fault, Fault::LeaksCredentials) {
            return Box::pin(futures::stream::once(async { Err(Self::leak()) }));
        }
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}
