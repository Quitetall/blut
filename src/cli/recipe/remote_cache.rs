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

/// The remote tier a launch of `custody` attaches, from the value of
/// [`REMOTE_CACHE_ENV`]: none for a Restricted launch, whose stage outputs
/// stay on this host (the tier would write them through off the box;
/// docs/EXPORT_BOUNDARY.md, launch custody), and nothing is probed.
pub(super) fn remote_cache_for_launch(
    reg: &crate::framework::Catalog,
    tenant: &crate::tenant::Tenant,
    custody: blut_types::trust::DataClass,
    raw: Option<std::ffi::OsString>,
) -> Result<Option<std::sync::Arc<dyn crate::framework::store_backend::RemoteTier>>> {
    if custody == blut_types::trust::DataClass::Restricted {
        if raw.as_ref().is_some_and(|value| !value.is_empty()) {
            eprintln!(
                "remote cache not attached: this launch's custody is restricted, so its stage \
                 outputs stay on this host"
            );
        }
        return Ok(None);
    }
    remote_cache_from(reg, tenant, raw)
}

/// Open the remote cache tier named by `raw`, the value of [`REMOTE_CACHE_ENV`], if set.
///
/// Credentials for an `s3://` URL come from the `AWS_*` environment only, never
/// from the value itself. The store is probed once here so a wrong endpoint or
/// rejected credentials fail the launch before any stage runs: writes to the
/// remote tier are best-effort later on, and a run that silently kept its
/// outputs local would look like a success to whoever reads the store.
fn remote_cache_from(
    reg: &crate::framework::Catalog,
    tenant: &crate::tenant::Tenant,
    raw: Option<std::ffi::OsString>,
) -> Result<Option<std::sync::Arc<dyn crate::framework::store_backend::RemoteTier>>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let raw = raw
        .into_string()
        .map_err(|_| anyhow!("{REMOTE_CACHE_ENV} is not valid UTF-8"))?;
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(None);
    }
    // Only an Open launch attaches the tier, at the Open partition
    // (docs/EXPORT_BOUNDARY.md §10): an entry written before it existed is
    // never read.
    let partition = crate::framework::cache::OPEN_REMOTE_PARTITION;
    let prefix = if tenant.is_default() {
        format!("cache/{partition}")
    } else {
        format!("cache/{}/{partition}", tenant.as_path().display())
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

#[cfg(test)]
mod custody_tests {
    use blut_types::trust::DataClass;

    /// A Restricted launch attaches no remote tier, though one is named; an
    /// Internal launch attaches it.
    #[test]
    fn a_restricted_launch_attaches_no_remote_tier() {
        let dir = tempfile::tempdir().unwrap();
        let reg = crate::framework::Catalog::new();
        let tenant = crate::tenant::Tenant::parse("research/dev").unwrap();
        let raw = Some(dir.path().as_os_str().to_os_string());
        let restricted =
            super::remote_cache_for_launch(&reg, &tenant, DataClass::Restricted, raw.clone())
                .unwrap();
        assert!(restricted.is_none());
        let internal =
            super::remote_cache_for_launch(&reg, &tenant, DataClass::Internal, raw).unwrap();
        assert!(internal.is_some());
    }

    /// The remote tier is shared by every host, and was opened for any
    /// launch at the bare `cache/` prefix. An Open launch opens it at
    /// `cache[/<tenant>]/custody-v2/open/`, so an entry written before that
    /// partition existed is never read.
    #[test]
    fn the_remote_tier_uses_the_custody_v2_prefix() {
        use crate::framework::object_store::ObjectKey;
        let dir = tempfile::tempdir().unwrap();
        let reg = crate::framework::Catalog::new();
        let raw = dir.path().to_str().unwrap();
        let record = ObjectKey::CacheInvocation(crate::framework::InvocationKey::from_digest(
            crate::framework::ContentHash::of_bytes(b"remote entry"),
        ))
        .relative_path();
        let legacy = super::open_remote_tier(&reg, raw, "cache").unwrap();
        assert!(legacy.put_if_absent(&record, b"legacy bytes").unwrap());
        for (tenant, partition) in [
            ("", "cache/custody-v2/open"),
            ("research/dev", "cache/research/dev/custody-v2/open"),
        ] {
            let tenant = crate::tenant::Tenant::parse(tenant).unwrap();
            let tier = super::remote_cache_for_launch(
                &reg,
                &tenant,
                DataClass::Internal,
                Some(dir.path().as_os_str().to_os_string()),
            )
            .unwrap()
            .expect("an Open launch attaches the tier");
            assert_eq!(tier.get(&record).unwrap(), None, "no legacy entry");
            assert!(tier.put_if_absent(&record, b"open bytes").unwrap());
            assert!(dir.path().join(partition).join(&record).is_file());
            assert_eq!(
                tier.get(&record).unwrap().as_deref(),
                Some(&b"open bytes"[..])
            );
        }
    }
}
