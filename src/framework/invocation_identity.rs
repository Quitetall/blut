// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cache extras: invocation identity that is not in a stage's args
//! (general runner, #143; docs/GENERAL_RUNNER.md).
//!
//! A command node's result also depends on things outside its args: input
//! files, environment variables, the toolchain. A stage that sets
//! `Stage::RESOLVES_CACHE_EXTRAS` reports them before its cache lookup as
//! [`NodeCacheExtras`], and the executor folds them into the node's canonical
//! args with `extend_canon_args`, so the cache key changes when they do.
//!
//! The executor's downstream identity (`compute_logical_output_hash`) folds
//! the canonical args of a NONDETERMINISTIC stage, so extras also reach the
//! keys of its downstream nodes; a deterministic stage passes on its output
//! content hash instead.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Identity inputs of one invocation that are not in its args. Each map is
/// name to digest: values in `env` are digests of the variables' values,
/// never the raw values (secrets must not reach cache keys or logs).
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeCacheExtras {
    /// Environment variable name to the digest of its value.
    pub env: BTreeMap<String, String>,
    /// Tool name to its version or binary digest.
    pub toolchain: BTreeMap<String, String>,
    /// Input path to the digest of its contents.
    pub input_digests: BTreeMap<String, String>,
    /// The args to key on in place of the node's own, when they hold a
    /// value that names this machine and not the work: a command node's
    /// absolute `cwd` inside a git repository becomes its path relative to
    /// the repository root. `None` keys on the node's canonical args.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_args: Option<serde_json::Value>,
}

impl NodeCacheExtras {
    /// No extras.
    pub fn new() -> Self {
        Self::default()
    }

    /// No extras at all: the canonical args stay as they are.
    pub fn is_empty(&self) -> bool {
        self.env.is_empty()
            && self.toolchain.is_empty()
            && self.input_digests.is_empty()
            && self.key_args.is_none()
    }

    /// Add an environment variable's value digest.
    pub fn with_env(mut self, name: impl Into<String>, digest: impl Into<String>) -> Self {
        self.env.insert(name.into(), digest.into());
        self
    }

    /// Add a tool's version or digest.
    pub fn with_toolchain(mut self, tool: impl Into<String>, version: impl Into<String>) -> Self {
        self.toolchain.insert(tool.into(), version.into());
        self
    }

    /// Add an input's content digest.
    pub fn with_input_digest(mut self, path: impl Into<String>, digest: impl Into<String>) -> Self {
        self.input_digests.insert(path.into(), digest.into());
        self
    }

    /// Key on `args` in place of the node's canonical args.
    pub fn with_key_args(mut self, args: serde_json::Value) -> Self {
        self.key_args = Some(args);
        self
    }
}

/// Domain tag separating the extras suffix from the canonical args.
const EXTRAS_TAG: &[u8] = b"blut.extras/v1";

/// Fold `extras` into `canon_args`: unchanged when there are none, else
/// `base ++ [0x00] ++ "blut.extras/v1" ++ sha256(canonical JSON of extras)`,
/// where `base` is the canonical JSON of `extras.key_args` when set and
/// `canon_args` otherwise.
pub(crate) fn extend_canon_args(canon_args: &[u8], extras: &NodeCacheExtras) -> Vec<u8> {
    if extras.is_empty() {
        return canon_args.to_vec();
    }
    use sha2::{Digest, Sha256};
    let key_args = extras
        .key_args
        .as_ref()
        .map(crate::framework::cache::CacheHandle::canonical_json_bytes);
    let canon_args = key_args.as_deref().unwrap_or(canon_args);
    let json = serde_json::to_value(extras).unwrap_or(serde_json::Value::Null);
    let canonical = crate::framework::cache::CacheHandle::canonical_json_bytes(&json);
    let digest = Sha256::digest(&canonical);
    let mut out = Vec::with_capacity(canon_args.len() + 1 + EXTRAS_TAG.len() + digest.len());
    out.extend_from_slice(canon_args);
    out.push(0x00);
    out.extend_from_slice(EXTRAS_TAG);
    out.extend_from_slice(&digest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_extras_keep_the_bytes() {
        let canon = b"{\"a\":1}".to_vec();
        assert_eq!(extend_canon_args(&canon, &NodeCacheExtras::new()), canon);
    }

    #[test]
    fn each_map_changes_the_bytes() {
        let canon = b"{\"a\":1}".to_vec();
        let variants = [
            NodeCacheExtras::new().with_env("CC", "d1"),
            NodeCacheExtras::new().with_toolchain("cc", "13.2"),
            NodeCacheExtras::new().with_input_digest("src/main.c", "d2"),
            NodeCacheExtras::new().with_env("CC", "d3"),
        ];
        let outs: Vec<Vec<u8>> = variants
            .iter()
            .map(|extras| extend_canon_args(&canon, extras))
            .collect();
        for (i, out) in outs.iter().enumerate() {
            assert_ne!(out, &canon, "variant {i} changes the bytes");
            assert!(out.starts_with(&canon));
            for (j, other) in outs.iter().enumerate() {
                if i != j {
                    assert_ne!(out, other, "variants {i} and {j} differ");
                }
            }
        }
        assert_eq!(
            extend_canon_args(&canon, &variants[0]),
            outs[0],
            "deterministic"
        );
    }

    #[test]
    fn key_args_replace_the_canonical_args() {
        let here = b"{\"cwd\":\"/a/repo\"}".to_vec();
        let there = b"{\"cwd\":\"/b/repo\"}".to_vec();
        let key = NodeCacheExtras::new().with_key_args(serde_json::json!({ "cwd_in_repo": "." }));
        assert!(!key.is_empty());
        assert_eq!(
            extend_canon_args(&here, &key),
            extend_canon_args(&there, &key)
        );
        assert_ne!(
            extend_canon_args(&here, &key),
            extend_canon_args(&here, &NodeCacheExtras::new().with_env("CC", "d1"))
        );
    }
}
