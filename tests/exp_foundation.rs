// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-FND (BLUT 0.4): the foundation types, ledger and seams of the
//! experiments work. Only the public API is used here; seams that are
//! `pub(crate)` are tested beside their code.

use std::fmt::Write as _;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(root().join(rel))
        .unwrap_or_else(|e| panic!("read {rel}: {e}"))
        .replace("\r\n", "\n")
}

/// `actual` equals `tests/goldens/<name>`. There is no bless switch; a
/// mismatch prints the actual text.
fn assert_golden(name: &str, actual: &str) {
    let golden = read(&format!("tests/goldens/{name}"));
    assert!(
        golden == actual,
        "golden {name} differs; fix the change, or update tests/goldens/{name} only if the \
         change is intended.\n--- golden ---\n{golden}--- actual ---\n{actual}--- end ---"
    );
}

// ── command-node cache keys ─────────────────────────────────────────

/// Three command nodes as a person writes them. None uses `checkpoint`, so
/// their args, and therefore their cache keys, are those of 0.3.
#[cfg(unix)]
const COMMAND_DAG: &str = r#"
version = 1

[[node]]
id = "argv"
run = ["cargo", "build", "--release"]
inputs = ["Cargo.toml"]
outputs = ["target/release/app"]

[[node]]
id = "shell"
sh = "cargo test 2>&1 | tee test.log"
after = ["argv"]
env = { RUST_LOG = "info" }
outputs = ["test.log"]

[[node]]
id = "env_pass"
run = ["./upload.sh"]
after = ["shell"]
env_pass = ["GITHUB_TOKEN"]
"#;

/// The cache key of every command node of [`COMMAND_DAG`], from fixed input
/// and code digests. The key covers the node's args JSON, so a field
/// serialized without `skip_serializing_if` moves all three.
#[cfg(unix)]
#[test]
fn command_node_cache_keys_match_golden() {
    use blut::framework::artifact::ContentHash;
    use blut::framework::cache::CacheHandle;

    let spec = blut::commands::dag_file::lower_toml(COMMAND_DAG, std::path::Path::new("/golden"))
        .expect("the DAG lowers");
    assert_eq!(spec.nodes.len(), 3);
    let mut actual = String::new();
    for node in &spec.nodes {
        let key = CacheHandle::key_for_partitioned(
            &node.stage,
            1,
            ContentHash::of_bytes(b"golden command input"),
            &node.args,
            b"golden-code-sha",
            None,
        );
        let id = node.args["node_id"].as_str().expect("node_id");
        writeln!(actual, "{id} {}", key.to_hex()).unwrap();
    }
    assert_golden("command_cache_keys_v1.txt", &actual);
}
