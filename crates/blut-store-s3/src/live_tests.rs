// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The live run against a real S3-compatible endpoint. Ignored by default,
//! and a skip unless `BLUT_REQUIRE_S3_LIVE` is set:
//!
//! ```text
//! BLUT_REQUIRE_S3_LIVE=1 BLUT_S3_LIVE_URL=s3://bucket/scratch \
//!   secrets run -- cargo test --manifest-path crates/blut-store-s3/Cargo.toml -- --ignored
//! ```
//!
//! It writes beneath a fresh `blut-store-s3-live-<pid>-<nanos>` prefix under
//! the URL and deletes everything under that prefix afterwards, pass or fail.

use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt};

use blut::framework::store_backend::StoreBackend;
use blut::framework::store_backend::conformance::run_conformance;

use crate::S3Backend;
use crate::env::AwsEnv;
use crate::location::S3Location;

#[test]
#[ignore = "needs an S3-compatible endpoint: BLUT_REQUIRE_S3_LIVE=1, BLUT_S3_LIVE_URL and AWS_*"]
fn live_s3_conformance_then_cleanup() {
    if std::env::var_os("BLUT_REQUIRE_S3_LIVE").is_none() {
        eprintln!(
            "skipped: set BLUT_REQUIRE_S3_LIVE=1, BLUT_S3_LIVE_URL=s3://bucket/scratch-prefix \
             and the AWS_* variables to run the live S3 test"
        );
        return;
    }
    let url = std::env::var("BLUT_S3_LIVE_URL").expect(
        "BLUT_REQUIRE_S3_LIVE is set, so BLUT_S3_LIVE_URL=s3://bucket/scratch-prefix must be too",
    );
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let scratch = format!(
        "{}/blut-store-s3-live-{}-{nanos}",
        url.trim().trim_end_matches('/'),
        std::process::id()
    );
    let outcome = std::panic::catch_unwind(|| exercise(&scratch));
    let removed = remove_everything_under(&scratch);
    eprintln!("live S3 test: deleted {removed} objects under the scratch prefix");
    if let Err(panic) = outcome {
        std::panic::resume_unwind(panic);
    }
}

fn exercise(scratch: &str) {
    let started = std::time::Instant::now();
    run_conformance(&S3Backend::new(), scratch).unwrap();
    eprintln!(
        "live S3 test: conformance passed in {:?}",
        started.elapsed()
    );

    // Many sequential calls through one tier and its one runtime.
    let started = std::time::Instant::now();
    let tier = S3Backend::new().open(scratch, "sequential").unwrap();
    const KEYS: usize = 50;
    for i in 0..KEYS {
        // A chunk is content-addressed: its key is the hash of the bytes the
        // tier stores, or the envelope refuses the write as a hash mismatch.
        let bytes = format!("sequential value {i}").into_bytes();
        let key = blut::framework::object_store::ObjectKey::Chunk(
            blut::framework::ContentHash::of_bytes(&bytes),
        )
        .relative_path();
        assert!(!tier.exists(&key).unwrap(), "{key}");
        assert!(tier.put_if_absent(&key, &bytes).unwrap(), "{key}");
        assert!(!tier.put_if_absent(&key, &bytes).unwrap(), "{key}");
        assert_eq!(tier.get(&key).unwrap(), Some(bytes), "{key}");
    }
    assert_eq!(tier.list_prefix("").unwrap().len(), KEYS);
    eprintln!(
        "live S3 test: {KEYS} keys x 4 sequential calls in {:?}",
        started.elapsed()
    );
}

/// Delete every object under the scratch prefix and require that none is
/// left. Returns how many were deleted.
fn remove_everything_under(scratch: &str) -> usize {
    let location = S3Location::parse(scratch).unwrap();
    let client = crate::build_s3_client(&location, &AwsEnv::from_process()).unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let prefix = Path::parse(&location.path).unwrap();
        let paths: Vec<Path> = client
            .list(Some(&prefix))
            .map_ok(|meta| meta.location)
            .try_collect()
            .await
            .unwrap();
        for path in &paths {
            client.delete(path).await.unwrap();
        }
        let left: Vec<_> = client.list(Some(&prefix)).try_collect().await.unwrap();
        assert!(
            left.is_empty(),
            "{} objects left under the scratch prefix",
            left.len()
        );
        paths.len()
    })
}
