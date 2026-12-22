// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests for cache extras, cache policy and restore on hit (#143, P143-cache).
//!
//! These pin how cache extras reach keys: a node's own key, and through
//! `compute_logical_output_hash` the keys of its downstream nodes. The
//! executor itself is not changed by #143; these keep it honest.

use super::*;
use crate::framework::artifact::Artifact;
use crate::framework::invocation_identity::{NodeCacheExtras, extend_canon_args};
use crate::framework::stage::Stage;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "gr143-test.tag";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.0.to_le_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new("")
    }
    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct NoArgs {}

/// Nondeterministic, with identity outside its args.
struct NondetExtras;
#[async_trait]
impl Stage for NondetExtras {
    const NAME: &'static str = "gr143_nondet_extras";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const RESOLVES_CACHE_EXTRAS: bool = true;
    type Input = ();
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
        Ok(Tag(1))
    }
}

/// Deterministic, with identity outside its args.
struct DetExtras;
#[async_trait]
impl Stage for DetExtras {
    const NAME: &'static str = "gr143_det_extras";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const RESOLVES_CACHE_EXTRAS: bool = true;
    type Input = ();
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
        Ok(Tag(1))
    }
}

/// A deterministic consumer of a Tag.
struct Consumer;
#[async_trait]
impl Stage for Consumer {
    const NAME: &'static str = "gr143_consumer";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = Tag;
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, input: Tag, _: &NoArgs) -> Result<Tag, StageError> {
        Ok(Tag(input.0 + 1))
    }
}

fn erased<S: Stage>(s: S) -> (Arc<dyn StageDyn>, serde_json::Value) {
    (Arc::new(s), serde_json::json!({}))
}

/// `upstream -> consumer`.
fn chain<S: Stage>(upstream: S) -> CompiledPlan {
    CompiledPlan::from_erased_graph(
        "gr143-chain",
        serde_json::Value::Null,
        vec![erased(upstream), erased(Consumer)],
        vec![(0, 1)],
    )
    .unwrap()
}

/// The key the executor computes for `node` once its extras are folded in
/// (run_node_with_admission's cache-extras step).
fn key_with(
    node: &crate::framework::plan::PlanNode,
    input_hash: ContentHash,
    extras: &NodeCacheExtras,
) -> InvocationKey {
    CacheHandle::key_for_canon_bytes_partitioned(
        node.stage.name(),
        node.stage.schema(),
        input_hash,
        &extend_canon_args(&node.canon_args, extras),
        &node_code_sha(node.stage.as_ref()),
        node.partition.as_ref(),
        node.seed,
    )
}

/// The consumer's key when the upstream node ran with `extras` and produced
/// `output`.
fn downstream_key(plan: &CompiledPlan, extras: &NodeCacheExtras, output: &Tag) -> InvocationKey {
    let (up, down) = (&plan.nodes[0], &plan.nodes[1]);
    let input_hash = ContentHash::of_bytes(b"graph input");
    let logical = compute_logical_output_hash(
        up.stage.as_ref(),
        &ErasedArtifact::from_typed(output).unwrap(),
        up.stage.deterministic(),
        up.stage.name(),
        up.stage.schema(),
        input_hash,
        &extend_canon_args(&up.canon_args, extras),
        up.seed,
    );
    let logical_outputs = HashMap::from([(up.id, logical)]);
    let down_input = gather_input_hash(down.id, &[up.id], &logical_outputs).unwrap();
    node_cache_key(down, down_input)
}

#[test]
fn gr143_empty_extras_give_the_node_cache_key() {
    for plan in [chain(NondetExtras), chain(DetExtras)] {
        for node in &plan.nodes {
            let input_hash = ContentHash::of_bytes(b"input");
            assert_eq!(
                key_with(node, input_hash, &NodeCacheExtras::new()),
                node_cache_key(node, input_hash),
                "{}",
                node.stage.name()
            );
        }
    }
}

#[test]
fn gr143_env_toolchain_and_input_digests_each_change_the_key() {
    let plan = chain(NondetExtras);
    let node = &plan.nodes[0];
    let input_hash = ContentHash::of_bytes(b"input");
    let base = node_cache_key(node, input_hash);
    let variants = [
        NodeCacheExtras::new().with_env("CC", "digest-1"),
        NodeCacheExtras::new().with_env("CC", "digest-2"),
        NodeCacheExtras::new().with_env("CXX", "digest-1"),
        NodeCacheExtras::new().with_toolchain("rustc", "1.100.1"),
        NodeCacheExtras::new().with_toolchain("rustc", "1.101.0"),
        NodeCacheExtras::new().with_input_digest("src/lib.rs", "digest-1"),
        NodeCacheExtras::new().with_input_digest("src/lib.rs", "digest-2"),
    ];
    let keys: Vec<InvocationKey> = variants
        .iter()
        .map(|extras| key_with(node, input_hash, extras))
        .collect();
    for (i, key) in keys.iter().enumerate() {
        assert_ne!(*key, base, "variant {i} changes the key");
        for (j, other) in keys.iter().enumerate().skip(i + 1) {
            assert_ne!(key, other, "variants {i} and {j} give different keys");
        }
        assert_eq!(
            *key,
            key_with(node, input_hash, &variants[i]),
            "variant {i} keys the same way twice"
        );
    }
}

#[test]
fn gr143_nondeterministic_upstream_extras_reach_the_downstream_key() {
    let plan = chain(NondetExtras);
    let same_output = Tag(1);
    let before = downstream_key(
        &plan,
        &NodeCacheExtras::new().with_toolchain("tool", "1"),
        &same_output,
    );
    let after = downstream_key(
        &plan,
        &NodeCacheExtras::new().with_toolchain("tool", "2"),
        &same_output,
    );
    assert_ne!(
        before, after,
        "a nondeterministic node passes on a fingerprint of its canonical args, extras included"
    );
    assert_eq!(
        before,
        downstream_key(
            &plan,
            &NodeCacheExtras::new().with_toolchain("tool", "1"),
            &Tag(7),
        ),
        "and not its output bytes"
    );
}

#[test]
fn gr143_deterministic_upstream_with_identical_output_keeps_the_downstream_key() {
    let plan = chain(DetExtras);
    let up = &plan.nodes[0];
    let input_hash = ContentHash::of_bytes(b"input");
    let (one, two) = (
        NodeCacheExtras::new().with_input_digest("data.csv", "digest-1"),
        NodeCacheExtras::new().with_input_digest("data.csv", "digest-2"),
    );
    assert_ne!(
        key_with(up, input_hash, &one),
        key_with(up, input_hash, &two),
        "the upstream node itself reruns"
    );
    assert_eq!(
        downstream_key(&plan, &one, &Tag(1)),
        downstream_key(&plan, &two, &Tag(1)),
        "a deterministic node passes on its output content hash, so identical output keeps the \
         downstream key"
    );
    assert_ne!(
        downstream_key(&plan, &one, &Tag(1)),
        downstream_key(&plan, &one, &Tag(2)),
        "while different output changes it"
    );
}
