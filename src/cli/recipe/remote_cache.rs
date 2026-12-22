// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The remote stage-cache tier named by `$BLUT_REMOTE_CACHE`.

use super::*;

/// Environment variable naming the content-addressed remote cache tier for a
/// recipe launch: a directory or `file://` URL, a URL of a registered store
/// backend's scheme, or (with the `s3` feature) an `s3://bucket/prefix` URL.
/// Stage outputs are written through to it and a cold machine or pod reads
/// earlier results back from it.
pub(in crate::cli) const REMOTE_CACHE_ENV: &str = "BLUT_REMOTE_CACHE";

/// Open the remote cache tier named by [`REMOTE_CACHE_ENV`], if set.
///
/// Credentials for an `s3://` URL come from the `AWS_*` environment only, never
/// from the value itself. The store is probed once here so a wrong endpoint or
/// rejected credentials fail the launch before any stage runs: writes to the
/// remote tier are best-effort later on, and a run that silently kept its
/// outputs local would look like a success to whoever reads the store.
pub(super) fn remote_cache_from_env(
    reg: &crate::framework::Catalog,
    tenant: &crate::tenant::Tenant,
) -> Result<Option<std::sync::Arc<dyn crate::framework::store_backend::RemoteTier>>> {
    let Some(raw) = std::env::var_os(REMOTE_CACHE_ENV) else {
        return Ok(None);
    };
    let raw = raw
        .into_string()
        .map_err(|_| anyhow!("{REMOTE_CACHE_ENV} is not valid UTF-8"))?;
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    let prefix = if tenant.is_default() {
        "cache".to_string()
    } else {
        format!("cache/{}", tenant.as_path().display())
    };
    let tier = open_remote_tier(reg, raw, &prefix)?;
    let probe =
        crate::framework::object_store::ObjectKey::Chunk(crate::framework::ContentHash([0; 32]))
            .relative_path();
    tier.exists(&probe)
        .map_err(|error| anyhow!("{REMOTE_CACHE_ENV}: remote cache is not reachable: {error}"))?;
    eprintln!("remote cache {}", redact_store_location(raw));
    Ok(Some(tier))
}

/// Dispatch by scheme (#143): a store backend registered for the location's
/// scheme wins, then the built-in local directory backend (a path or a
/// `file://` URL), then the built-in `s3` support.
pub(super) fn open_remote_tier(
    reg: &crate::framework::Catalog,
    raw: &str,
    prefix: &str,
) -> Result<std::sync::Arc<dyn crate::framework::store_backend::RemoteTier>> {
    use crate::framework::store_backend::{Dispatch, LocalDirBackend, dispatch};
    match dispatch(reg, raw) {
        Dispatch::Registered(backend) => backend
            .open(raw, prefix)
            .map_err(|error| anyhow!("{REMOTE_CACHE_ENV}: {error:#}")),
        Dispatch::LocalDir => Ok(std::sync::Arc::new(LocalDirBackend::open_store(
            raw, prefix,
        )?)),
        Dispatch::Builtin => Ok(std::sync::Arc::new(open_remote_cache(raw, prefix)?)),
    }
}

pub(super) fn open_remote_cache(
    raw: &str,
    prefix: &str,
) -> Result<crate::framework::object_store::BlockingObjectStore> {
    if raw.contains("://") {
        #[cfg(feature = "s3")]
        {
            let store = crate::framework::object_store::ObjectStore::from_url(raw, prefix)
                .map_err(|error| anyhow!("{REMOTE_CACHE_ENV}: {error}"))?;
            return Ok(store.blocking());
        }
        #[cfg(not(feature = "s3"))]
        {
            let _ = prefix;
            return Err(anyhow!(
                "{REMOTE_CACHE_ENV} is a URL, but this binary was built without the \
                 `s3` feature; rebuild with it, or name a local directory"
            ));
        }
    }
    crate::framework::store_backend::LocalDirBackend::open_store(raw, prefix)
}

/// Scheme and bucket only: a remote-cache location is printed in job logs, so
/// anything after the bucket (and any userinfo, which `from_url` refuses
/// anyway) stays out of them.
pub(super) fn redact_store_location(raw: &str) -> String {
    match raw.split_once("://") {
        Some((scheme, rest)) => {
            let host = rest.split('/').next().unwrap_or("");
            let host = host.rsplit('@').next().unwrap_or(host);
            format!("{scheme}://{host}/…")
        }
        None => raw.to_string(),
    }
}
