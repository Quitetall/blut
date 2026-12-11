// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The remote tier over an `object_store` client: the engine's object envelope
//! on top, create-only writes underneath, and one long-lived runtime that
//! every call runs on.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use anyhow::anyhow;
use async_trait::async_trait;
use blut::framework::object_store::{
    MAX_OBJECT_SIZE, ObjectKey, ObjectStore as EnvelopeStore, ObjectStoreAdapter, PutOutcome,
    StoreError,
};
use blut::framework::store_backend::RemoteTier;
use blut::framework::{ArtifactContentId, ContentHash, InvocationKey};
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{GetOptions, ObjectStore, ObjectStoreExt, PutMode, PutOptions, PutPayload};

use crate::env::Redactor;

/// The most bytes read for one object before it is refused as too large.
/// The engine's envelope adds a short header to a payload of at most
/// [`MAX_OBJECT_SIZE`]; the envelope itself enforces the exact bound, so this
/// only has to stop a far larger object before it is read into memory.
const READ_CAP: u64 = MAX_OBJECT_SIZE + 4096;

/// How often a create-only write that reported a conflict is tried again
/// while the conflicting object is not yet visible. AWS answers concurrent
/// conditional writes of one key with `409 Conflict` until the first of them
/// completes.
const CREATE_ATTEMPTS: u32 = 8;

/// A [`RemoteTier`] over an `object_store` client.
///
/// `get`, `put_if_absent`, `exists` and `delete` go through the engine's
/// envelope ([`EnvelopeStore`]), so the objects are the ones the engine's
/// built-in stores write and every read is checked against its envelope.
/// `list_prefix` lists the client directly.
pub(crate) struct ProviderTier {
    envelope: EnvelopeStore,
    client: Arc<dyn ObjectStore>,
    /// The key prefix every key is stored beneath; `""` is the bucket root.
    base: String,
    /// What the tier shows of its location: scheme and bucket.
    label: String,
    redactor: Arc<Redactor>,
    runtime: TierRuntime,
}

impl std::fmt::Debug for ProviderTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderTier")
            .field("location", &self.label)
            .finish_non_exhaustive()
    }
}

impl ProviderTier {
    /// Wrap `client`, with every key beneath `base`.
    pub(crate) fn new(
        client: Arc<dyn ObjectStore>,
        base: &str,
        label: String,
        redactor: Redactor,
    ) -> anyhow::Result<Self> {
        let base = Path::parse(base)
            .map_err(|_| {
                anyhow!(
                    "{label}: the location's path and the cache prefix do not form an object \
                     path (an empty, `.` or `..` segment, or a control character)"
                )
            })?
            .to_string();
        let redactor = Arc::new(redactor);
        let adapter = ProviderAdapter {
            client: client.clone(),
            base: base.clone(),
            label: label.clone(),
            redactor: redactor.clone(),
        };
        Ok(Self {
            envelope: EnvelopeStore::adapter(Arc::new(adapter)),
            client,
            base,
            runtime: TierRuntime::new().map_err(|error| anyhow!("{label}: {error}"))?,
            label,
            redactor,
        })
    }

    /// Run one envelope call on the tier's runtime.
    fn call<T: Send + 'static, F>(
        &self,
        op: impl FnOnce(EnvelopeStore) -> F,
    ) -> std::io::Result<Result<T, StoreError>>
    where
        F: Future<Output = Result<T, StoreError>> + Send + 'static,
    {
        self.runtime.run(op(self.envelope.clone()))
    }

    /// The key relative to the tier, when `location` lies beneath its base.
    fn relative<'a>(&self, location: &'a str) -> Option<&'a str> {
        if self.base.is_empty() {
            Some(location)
        } else {
            location.strip_prefix(self.base.as_str())?.strip_prefix('/')
        }
    }
}

impl RemoteTier for ProviderTier {
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>> {
        let key = object_key(key)?;
        self.call(move |store| async move { store.get(key).await })?
            .map_err(io_error)
    }

    fn put_if_absent(&self, key: &str, bytes: &[u8]) -> std::io::Result<bool> {
        let key = object_key(key)?;
        let bytes = bytes.to_vec();
        match self.call(move |store| async move { store.put(key, bytes).await })? {
            Ok(PutOutcome::Stored) => Ok(true),
            Ok(PutOutcome::AlreadyPresent) | Err(StoreError::Conflict { .. }) => Ok(false),
            Err(error) => Err(io_error(error)),
        }
    }

    fn exists(&self, key: &str) -> std::io::Result<bool> {
        let key = object_key(key)?;
        self.call(move |store| async move { store.contains(key).await })?
            .map_err(io_error)
    }

    fn delete(&self, key: &str) -> std::io::Result<bool> {
        let key = object_key(key)?;
        self.call(move |store| async move { store.remove(key).await })?
            .map_err(io_error)
    }

    fn list_prefix(&self, prefix: &str) -> std::io::Result<Vec<String>> {
        // A provider lists whole path segments, so list the directory part of
        // the prefix and compare the rest as text.
        let directory = prefix.rfind('/').map_or("", |slash| &prefix[..slash]);
        let root = crate::location::join_prefix(&self.base, directory);
        let Ok(root) = Path::parse(&root) else {
            // No stored key lies beneath a directory that is not a path.
            return Ok(Vec::new());
        };
        let client = self.client.clone();
        let listed = self.runtime.run(async move {
            let root = (!root.as_ref().is_empty()).then_some(root);
            client
                .list(root.as_ref())
                .map_ok(|meta| meta.location.to_string())
                .try_collect::<Vec<String>>()
                .await
        })?;
        let locations = listed.map_err(|error| {
            std::io::Error::other(format!(
                "{}: list failed: {}",
                self.label,
                self.redactor.redact(&error.to_string())
            ))
        })?;
        Ok(locations
            .iter()
            .filter_map(|location| self.relative(location))
            .filter(|key| key.starts_with(prefix) && object_key(key).is_ok())
            .map(str::to_string)
            .collect())
    }
}

/// Parse a tier key, `v1/<namespace>/<hex>`, into the typed key whose
/// canonical path it is. Anything else is `InvalidInput`.
fn object_key(key: &str) -> std::io::Result<ObjectKey> {
    let invalid = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{key:?} is not a cache store key (v1/<namespace>/<hex>)"),
        )
    };
    let hex = key.rsplit('/').next().unwrap_or_default();
    let digest = ContentHash::from_hex(hex).map_err(|_| invalid())?;
    [
        ObjectKey::CacheInvocation(InvocationKey::from_digest(digest)),
        ObjectKey::Artifact(ArtifactContentId::from_digest(digest)),
        ObjectKey::DispatchBundle(digest),
        ObjectKey::Chunk(digest),
    ]
    .into_iter()
    .find(|candidate| candidate.relative_path() == key)
    .ok_or_else(invalid)
}

/// An integrity failure is `InvalidData`, which the cache reads as a corrupt
/// entry and deletes; every other failure keeps a kind the cache leaves alone.
fn io_error(error: StoreError) -> std::io::Error {
    let kind = match &error {
        StoreError::Corrupt { .. }
        | StoreError::HashMismatch { .. }
        | StoreError::TooLarge { .. } => std::io::ErrorKind::InvalidData,
        StoreError::Unsupported { .. } => std::io::ErrorKind::Unsupported,
        StoreError::InvalidAddress(_) => std::io::ErrorKind::InvalidInput,
        _ => std::io::ErrorKind::Other,
    };
    std::io::Error::new(kind, error)
}

/// The runtime every call of one tier runs on.
///
/// The client's connection pool belongs to the runtime it first ran on, so
/// one runtime that lives as long as the tier serves every call. A caller
/// waits on a channel rather than blocking on the runtime, which works from
/// inside another runtime as well as outside one, and dropping the tier
/// inside an async context shuts the runtime down without blocking.
struct TierRuntime(Option<tokio::runtime::Runtime>);

impl TierRuntime {
    fn new() -> std::io::Result<Self> {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("blut-store-s3")
            .enable_all()
            .build()
            .map(|runtime| Self(Some(runtime)))
    }

    fn run<T: Send + 'static>(
        &self,
        future: impl Future<Output = T> + Send + 'static,
    ) -> std::io::Result<T> {
        let Some(runtime) = &self.0 else {
            return Err(std::io::Error::other("the store's runtime has shut down"));
        };
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        runtime.spawn(async move {
            let _ = tx.send(future.await);
        });
        rx.recv()
            .map_err(|_| std::io::Error::other("the store's I/O task stopped before it answered"))
    }
}

impl Drop for TierRuntime {
    fn drop(&mut self) {
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

/// The physical half beneath the engine's envelope: moves enveloped bytes to
/// and from `<base>/<key>`.
struct ProviderAdapter {
    client: Arc<dyn ObjectStore>,
    base: String,
    label: String,
    redactor: Arc<Redactor>,
}

impl std::fmt::Debug for ProviderAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderAdapter")
            .field("location", &self.label)
            .finish_non_exhaustive()
    }
}

impl ProviderAdapter {
    fn path(&self, key: ObjectKey) -> Result<Path, StoreError> {
        let path = crate::location::join_prefix(&self.base, &key.relative_path());
        Path::parse(path).map_err(|error| StoreError::InvalidAddress(error.to_string()))
    }

    fn failed(&self, operation: &'static str, key: ObjectKey, message: String) -> StoreError {
        StoreError::Backend {
            operation,
            key,
            source: Box::new(ProviderError(self.redactor.redact(&message))),
        }
    }

    fn backend(
        &self,
        operation: &'static str,
        key: ObjectKey,
        error: object_store::Error,
    ) -> StoreError {
        self.failed(operation, key, error.to_string())
    }
}

#[async_trait]
impl ObjectStoreAdapter for ProviderAdapter {
    async fn read_raw(&self, key: ObjectKey) -> Result<Option<Vec<u8>>, StoreError> {
        let path = self.path(key)?;
        let result = match self.client.get_opts(&path, GetOptions::default()).await {
            Ok(result) => result,
            Err(object_store::Error::NotFound { .. }) => return Ok(None),
            Err(error) => return Err(self.backend("get", key, error)),
        };
        let too_large = |size: u64| StoreError::TooLarge {
            key,
            size,
            max: MAX_OBJECT_SIZE,
        };
        if result.meta.size > READ_CAP {
            return Err(too_large(result.meta.size));
        }
        let capacity = result.meta.size.min(8 * 1024 * 1024) as usize;
        let mut stored = Vec::with_capacity(capacity);
        let mut stream = result.into_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|error| self.backend("read", key, error))?;
            let len = stored.len() as u64 + chunk.len() as u64;
            if len > READ_CAP {
                return Err(too_large(len));
            }
            stored.extend_from_slice(&chunk);
        }
        Ok(Some(stored))
    }

    async fn create_raw(&self, key: ObjectKey, stored: Vec<u8>) -> Result<bool, StoreError> {
        let path = self.path(key)?;
        let payload = PutPayload::from(stored);
        let mut delay = Duration::from_millis(25);
        for attempt in 1..=CREATE_ATTEMPTS {
            let options = PutOptions::from(PutMode::Create);
            match self.client.put_opts(&path, payload.clone(), options).await {
                Ok(_) => return Ok(true),
                Err(object_store::Error::AlreadyExists { .. }) => {}
                Err(error) if rejects_conditional_put(&error) => {
                    return Err(self.failed("put", key, conditional_put_unsupported(&error)));
                }
                Err(error) => return Err(self.backend("put", key, error)),
            }
            // A conflict with an object that is visible is the answer. One
            // that is not yet visible is a concurrent write still in flight
            // (or one that failed), so try again until it settles.
            if self.contains_raw(key).await? {
                return Ok(false);
            }
            if attempt < CREATE_ATTEMPTS {
                tokio::time::sleep(delay).await;
                delay = (delay * 2).min(Duration::from_secs(1));
            }
        }
        // Answering "already present" here would make the envelope read back
        // an object that is not there and call the miss corruption.
        Err(self.failed(
            "put",
            key,
            format!(
                "the endpoint reported a conflicting write {CREATE_ATTEMPTS} times, but no \
                 object became visible"
            ),
        ))
    }

    async fn contains_raw(&self, key: ObjectKey) -> Result<bool, StoreError> {
        let path = self.path(key)?;
        match self.client.head(&path).await {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(error) => Err(self.backend("head", key, error)),
        }
    }

    async fn delete_raw(&self, key: ObjectKey) -> Result<bool, StoreError> {
        // S3 answers a delete of a missing key with success, so ask first.
        if !self.contains_raw(key).await? {
            return Ok(false);
        }
        let path = self.path(key)?;
        match self.client.delete(&path).await {
            Ok(()) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(error) => Err(self.backend("delete", key, error)),
        }
    }
}

/// A provider failure, as redacted text.
#[derive(Debug)]
struct ProviderError(String);

impl std::fmt::Display for ProviderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ProviderError {}

/// Whether a failed create-only write means the endpoint does not implement
/// conditional writes, as opposed to a transient or permission failure.
/// Backblaze B2 answers `If-None-Match: *` with HTTP 501 and the S3 error
/// code `NotImplemented`.
pub(crate) fn rejects_conditional_put(error: &object_store::Error) -> bool {
    if matches!(error, object_store::Error::NotImplemented { .. }) {
        return true;
    }
    let text = error.to_string();
    text.contains("501 Not Implemented") || text.contains("<Code>NotImplemented</Code>")
}

fn conditional_put_unsupported(error: &object_store::Error) -> String {
    format!(
        "this S3 endpoint does not support conditional writes (`If-None-Match: *`), which \
         BLUT needs to publish immutable cache objects safely. AWS S3, Cloudflare R2 and \
         MinIO support them; Backblaze B2 does not. Provider response: {error}"
    )
}
