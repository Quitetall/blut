// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! An S3 remote tier for the BLUT node cache (#143): [`S3Backend`] serves
//! `BLUT_REMOTE_CACHE=s3://bucket[/prefix]` for any S3-compatible endpoint
//! (AWS S3, Cloudflare R2, MinIO).
//!
//! The engine carries no network client for its pluggable cache stores, and
//! the charter forbids loading plugins at run time, so a binary that wants
//! this tier registers it in code:
//!
//! ```
//! let mut reg = blut::framework::Catalog::new();
//! reg.register_store_backend(Box::new(blut_store_s3::S3Backend::default()));
//! ```
//!
//! A backend registered for `s3` wins over the engine's own `s3` feature.
//!
//! # Configuration
//!
//! Only from the `AWS_*` environment, the variables the AWS CLI reads:
//! `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`,
//! `AWS_REGION`, `AWS_ENDPOINT` (or `AWS_ENDPOINT_URL`) and the rest that
//! `object_store`'s `AmazonS3ConfigKey` names. The URL carries the bucket and
//! an optional key prefix and nothing else: credentials, a port, a query or a
//! fragment in it are refused, and the refusal does not repeat the URL. A
//! plain-`http://` endpoint is refused unless `AWS_ALLOW_HTTP=true`.
//!
//! Credentials are never printed. The tier shows itself as `s3://<bucket>/…`,
//! and every error it returns has the values of the credential variables
//! (any `AWS_*` name with `KEY`, `SECRET`, `TOKEN`, `PASSWORD` or `CREDENTIAL`
//! in it) replaced by `<redacted>`.
//!
//! # Layout
//!
//! A key `v1/<namespace>/<hex>` beneath the cache prefix the engine passes
//! (`cache` or `cache/<tenant>`) is stored at
//! `<URL path>/<cache prefix>/v1/<namespace>/<hex>`, and each object is the
//! engine's own envelope (`blut::framework::object_store::ObjectStore`). That
//! is the layout the engine's built-in `s3` feature writes, so binaries built
//! either way can share one bucket.
//!
//! # Requirements on the endpoint
//!
//! Objects are published with a create-only `PUT` (`If-None-Match: *`), so a
//! concurrent writer can never replace one. AWS S3, Cloudflare R2 and MinIO
//! support that; Backblaze B2 does not, and its refusal is reported as such.
//! An object is written in a single `PUT`, which S3 caps at 5 GiB.

mod env;
mod location;
mod tier;

#[cfg(test)]
mod live_tests;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::anyhow;
use blut::framework::store_backend::{RemoteTier, StoreBackend};
use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};

use crate::env::AwsEnv;
use crate::location::S3Location;
use crate::tier::ProviderTier;

/// The [`StoreBackend`] for `s3://bucket[/prefix]` locations.
///
/// Opening a tier does no network I/O: the engine probes the tier once at
/// launch, before any node runs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default)]
pub struct S3Backend;

impl S3Backend {
    /// The URL scheme this backend serves.
    pub const SCHEME: &'static str = "s3";

    /// The backend. It holds no state: each tier reads `AWS_*` when it is
    /// opened.
    pub fn new() -> Self {
        Self
    }
}

impl StoreBackend for S3Backend {
    fn scheme(&self) -> &str {
        Self::SCHEME
    }

    fn open(&self, location: &str, prefix: &str) -> anyhow::Result<Arc<dyn RemoteTier>> {
        let tier = open_with(location, prefix, AwsEnv::from_process(), build_s3_client)?;
        Ok(Arc::new(tier))
    }
}

/// Open a tier at `location` and `prefix` over the client `client` builds.
/// [`S3Backend`] builds an S3 client; the tests build local stores here, so
/// everything but the client is the code a real tier runs.
pub(crate) fn open_with(
    location: &str,
    prefix: &str,
    env: AwsEnv,
    client: impl FnOnce(&S3Location, &AwsEnv) -> anyhow::Result<Arc<dyn object_store::ObjectStore>>,
) -> anyhow::Result<ProviderTier> {
    let parsed = S3Location::parse(location)?;
    let label = parsed.redacted();
    let redactor = env.redactor();
    env.check_plain_http_endpoint()
        .map_err(|error| anyhow!("{label}: {error}"))?;
    let store = client(&parsed, &env)
        .map_err(|error| anyhow!("{label}: {}", redactor.redact(&format!("{error:#}"))))?;
    let base = location::join_prefix(&parsed.path, prefix);
    ProviderTier::new(store, &base, label, redactor)
}

/// The S3 client for `location`'s bucket, configured from `env` the way
/// `AmazonS3Builder::from_env` would be: every `AWS_*` name it knows, and no
/// other.
fn build_s3_client(
    location: &S3Location,
    env: &AwsEnv,
) -> anyhow::Result<Arc<dyn object_store::ObjectStore>> {
    #[expect(
        clippy::disallowed_methods,
        reason = "the S3 store backend, an EGRESS entry (blut::export::surfaces)"
    )]
    let mut builder = AmazonS3Builder::new();
    for (name, value) in env.iter() {
        if let Ok(key) = name.to_ascii_lowercase().parse::<AmazonS3ConfigKey>() {
            builder = builder.with_config(key, value);
        }
    }
    let client = builder
        .with_bucket_name(&location.bucket)
        .build()
        .map_err(|error| anyhow!("the S3 client could not be configured from AWS_*: {error}"))?;
    Ok(Arc::new(client))
}
