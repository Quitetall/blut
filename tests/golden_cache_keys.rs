// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! G0 cache-key goldens (blut#146): five stage invocation keys, computed
//! through the public key functions from fixed inputs and pinned as hex.
//!
//! A changed key is a global cache bust: every cached artifact re-keys and
//! re-runs. These goldens make such a change visible in CI. Plan-level keys
//! are not pinned, because the executor folds the crate version and build
//! commit into each node's code identity.
//!
//! The goldens live in `tests/goldens/cache_keys.txt`; there is no bless
//! switch, and a mismatch prints the actual text.

use std::fmt::Write as _;

use blut::framework::artifact::ContentHash;
use blut::framework::cache::CacheHandle;
use blut_types::partition::{PartitionKey, PartitionValue};
use serde_json::json;

const GOLDEN: &str = include_str!("goldens/cache_keys.txt");

const STAGE: &str = "golden_cache_stage";
const SCHEMA: u32 = 3;
const CODE_SHA: &[u8] = b"golden-code-sha";

fn input_hash() -> ContentHash {
    ContentHash::of_bytes(b"golden cache input")
}

#[test]
fn invocation_keys_match_golden() {
    let empty_args = json!({});
    let scalar_args = json!({"lr": 0.001, "name": "run", "steps": 10});
    let nested_args = json!({"flag": true, "nested": {"b": [1, 2], "a": "x"}, "tag": null});
    let cell = PartitionKey::new(vec![PartitionValue::new("d", "v")]).expect("valid partition");

    let unpartitioned = |args: &serde_json::Value| {
        CacheHandle::key_for_partitioned(STAGE, SCHEMA, input_hash(), args, CODE_SHA, None)
    };
    let empty = unpartitioned(&empty_args);
    let scalar = unpartitioned(&scalar_args);
    let nested = unpartitioned(&nested_args);
    let partitioned = CacheHandle::key_for_partitioned(
        STAGE,
        SCHEMA,
        input_hash(),
        &empty_args,
        CODE_SHA,
        Some(&cell),
    );
    let canon = CacheHandle::key_for_canon_bytes(
        STAGE,
        SCHEMA,
        input_hash(),
        &CacheHandle::canonical_json_bytes(&scalar_args),
        CODE_SHA,
    );
    assert_eq!(
        canon, scalar,
        "key_for_canon_bytes over canonical bytes equals key_for_partitioned(.., None)"
    );

    let mut actual = String::new();
    for (name, key) in [
        ("empty_args", empty),
        ("scalar_args", scalar),
        ("nested_args", nested),
        ("empty_args_partition_d_v", partitioned),
        ("scalar_args_canon_bytes", canon),
    ] {
        writeln!(actual, "{name} {}", key.to_hex()).expect("write to String");
    }

    let golden = GOLDEN.replace("\r\n", "\n");
    assert!(
        golden == actual,
        "cache keys differ from tests/goldens/cache_keys.txt: a changed key re-keys every \
         cached artifact. Fix the change, or update the golden only if the bust is intended.\n\
         --- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
}
