// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The remote tier's custody: which launch attaches it, and where.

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
        super::remote_cache_for_launch(&reg, &tenant, DataClass::Restricted, raw.clone()).unwrap();
    assert!(restricted.is_none());
    let internal = super::remote_cache_for_launch(&reg, &tenant, DataClass::Internal, raw).unwrap();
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
