// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Scheduler helpers shared by both executors: input gathering, task
//! building, cache-key/warm-hint refresh and ready-set selection.

use super::*;

/// Predecessor node ids of `node_id`, in edge order (which preserves
/// the order a recipe author called `fork`/`merge`).
pub(super) fn predecessors(
    edges: &[crate::framework::plan::PlanEdge],
    node_id: NodeId,
) -> Vec<NodeId> {
    edges
        .iter()
        .filter(|e| e.to == node_id)
        .map(|e| e.from)
        .collect()
}

/// Build a node's input artifact from its predecessors' outputs
/// (or, for a graph-input node, from the pre-seeded `initial` output).
/// An `any_upstream` stage gets every predecessor output as one
/// [`Upstream`](crate::framework::upstream::Upstream) instead.
pub(super) fn gather_input(
    stage: &dyn StageDyn,
    node_id: NodeId,
    preds: &[NodeId],
    outputs: &HashMap<NodeId, ErasedArtifact>,
) -> Result<ErasedArtifact, PlanError> {
    if stage.input_kind() == crate::framework::upstream::ANY_UPSTREAM_KIND {
        return crate::framework::upstream::gather_any_upstream(node_id, preds, outputs);
    }
    match preds {
        [] => outputs.get(&node_id).cloned().ok_or_else(|| {
            PlanError::Other(format!(
                "node {node_id} has no predecessors and no initial input"
            ))
        }),
        [single] => outputs.get(single).cloned().ok_or_else(|| {
            PlanError::Other(format!(
                "node {node_id} predecessor {single} produced no output"
            ))
        }),
        multi => {
            // Merge: a `tuple<N>` envelope (B4). Payload is a
            // length-prefixed `bincode(Vec<ErasedArtifact>)` of the
            // children in edge (fork-call) order — each child keeps its
            // own kind+schema, so the tuple-consuming stage's
            // `decode_erased` validates every member recursively (a
            // wrong child kind names the ACTUAL kind, not an opaque
            // concat-decode error).
            // Collect child references (no clone) — serde serializes
            // `Vec<&ErasedArtifact>` byte-identically to `Vec<ErasedArtifact>`,
            // which the consumer's `decode_erased` reads as owned.
            let mut children: Vec<&ErasedArtifact> = Vec::with_capacity(multi.len());
            for &pid in multi {
                let art = outputs.get(&pid).ok_or_else(|| {
                    PlanError::Other(format!(
                        "node {node_id} predecessor {pid} produced no output"
                    ))
                })?;
                children.push(art);
            }
            let payload = bincode::serialize(&children).map_err(|e| {
                PlanError::Other(format!("encode tuple<{}> input: {e}", multi.len()))
            })?;
            Ok(ErasedArtifact {
                kind: format!("tuple<{}>", multi.len()),
                schema: crate::framework::stage::TUPLE_ENVELOPE_SCHEMA,
                payload,
            })
        }
    }
}

/// The LOGICAL input hash a node folds into its cache key — built from
/// predecessors' logical hashes (stable across stochastic re-runs), not
/// from real content bytes.
pub(super) fn gather_input_hash(
    node_id: NodeId,
    preds: &[NodeId],
    logical_outputs: &HashMap<NodeId, ContentHash>,
) -> Result<ContentHash, PlanError> {
    match preds {
        [] => logical_outputs
            .get(&node_id)
            .copied()
            .ok_or_else(|| PlanError::Other(format!("node {node_id} has no logical input hash"))),
        [single] => logical_outputs.get(single).copied().ok_or_else(|| {
            PlanError::Other(format!(
                "node {node_id} predecessor {single} missing logical hash"
            ))
        }),
        multi => {
            use sha2::{Digest, Sha256};
            let mut h = Sha256::new();
            h.update(b"tuple");
            h.update([multi.len() as u8]);
            for &pid in multi {
                let lh = logical_outputs.get(&pid).ok_or_else(|| {
                    PlanError::Other(format!(
                        "node {node_id} predecessor {pid} missing logical hash"
                    ))
                })?;
                h.update(lh.0);
            }
            Ok(ContentHash(h.finalize().into()))
        }
    }
}

/// The code identity that keys the cache for a node (S4 / P9): the process's
/// [`code_identity`](crate::framework::code_identity) digest — the engine and
/// every registered cookbook, each by name, version, build commit and dirty
/// digest — folded with the stage's own `code_fingerprint` (the content hash
/// of an external script the binary does not contain). A stage with no
/// external code is keyed on the code identity alone.
pub(super) fn node_code_sha(stage: &dyn StageDyn) -> Vec<u8> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"blut.code-sha.v3");
    h.update(crate::framework::code_identity::current_digest());
    if let Some(fp) = stage.code_fingerprint() {
        h.update([0u8]);
        h.update(&fp);
    }
    h.finalize().to_vec()
}

pub(super) fn build_task(
    node: &crate::framework::plan::PlanNode,
    node_idx: u32,
    edges: &[crate::framework::plan::PlanEdge],
    outputs: &HashMap<NodeId, ErasedArtifact>,
    logical_outputs: &HashMap<NodeId, ContentHash>,
    content_outputs: &HashMap<NodeId, ArtifactContentId>,
    node_cancel: KillSlot,
) -> Result<NodeTask, PlanError> {
    let preds = predecessors(edges, node.id);
    let input = gather_input(node.stage.as_ref(), node.id, &preds, outputs)?;
    let input_hash = gather_input_hash(node.id, &preds, logical_outputs)?;
    let input_content_ids = preds
        .iter()
        .filter_map(|predecessor| content_outputs.get(predecessor).copied())
        .collect();
    let key = node_cache_key(node, input_hash);
    // Resolve retry/timeout: a per-node override wins over the stage const.
    let retry = node.retry.unwrap_or_else(|| node.stage.retry());
    let timeout = node.timeout.unwrap_or_else(|| node.stage.timeout());
    Ok(NodeTask {
        node_id: node.id,
        node_idx,
        stage: node.stage.clone(),
        args: node.args.clone(),
        canon_args: node.canon_args.clone(),
        input,
        input_content_ids,
        input_hash,
        key,
        prepared_cache_hit: None,
        retry,
        timeout,
        node_cancel,
        pipeline_emitter: None,
        control: node.control.clone(),
        partition: node.partition.clone(),
        seed: node.seed,
    })
}

/// Exact ADR-0078/0101 cache key for one node after predecessor hashes resolve.
/// Scheduling probes and `build_task` share this function, so cache-aware order
/// cannot drift from the key `run_node` later reads and writes.
pub(super) fn node_cache_key(
    node: &crate::framework::plan::PlanNode,
    input_hash: ContentHash,
) -> InvocationKey {
    let code_sha = node_code_sha(node.stage.as_ref());
    CacheHandle::key_for_canon_bytes_partitioned(
        node.stage.name(),
        node.stage.schema(),
        input_hash,
        &node.canon_args,
        &code_sha,
        node.partition.as_ref(),
        node.seed,
    )
}

/// Resolve a node id to its `PlanNode` across the ORIGINAL plan (borrowed
/// immutably for the run) and the runtime-`Spawn`-`appended` side-vec. Spawned
/// ids are `orig_n + appended_index`, so the split is a single bound check. Kept
/// a free fn (not a closure) so it never holds a borrow across an `appended`
/// push — the two happen at different points in the coordinator loop.
pub(super) fn node_at<'a>(
    view: &'a crate::framework::plan::ExecView<'a>,
    appended: &'a [crate::framework::plan::PlanNode],
    orig_n: usize,
    id: NodeId,
) -> &'a crate::framework::plan::PlanNode {
    let i = id as usize;
    if i < orig_n {
        &view.nodes[i]
    } else {
        &appended[i - orig_n]
    }
}

/// Hard backstop on runtime spawns — a runaway policy must not append forever.
/// Real PBT/TPE runs spawn O(trials), far below this; it only guards a bug.
pub(super) const MAX_RUNTIME_SPAWNS: usize = 4096;

/// Resolve real cache warmth for every currently-ready node. Ready means every
/// predecessor logical hash exists, so the exact input-dependent key is known.
/// [`CacheHandle::lookup`] requires a live, decodable entry and matches the read
/// path `run_node` uses. Exact-key results are memoized for the run and a miss is
/// invalidated only when that key completes, avoiding quadratic
/// remote/filesystem probes on wide DAGs. Blocking I/O runs off the coordinator.
/// Force-recompute makes every node cold without touching the cache.
pub(super) const MAX_CACHE_PROBE_CONCURRENCY: usize = 8;

#[allow(clippy::too_many_arguments)]
pub(super) async fn refresh_cache_warm_hints(
    ready: &BTreeSet<NodeId>,
    pruned: &HashSet<NodeId>,
    view: &crate::framework::plan::ExecView<'_>,
    appended: &[crate::framework::plan::PlanNode],
    orig_n: usize,
    edges: &[crate::framework::plan::PlanEdge],
    logical_outputs: &HashMap<NodeId, ContentHash>,
    node_idx_of: &HashMap<NodeId, u32>,
    job_dir: &std::path::Path,
    cache: Arc<CacheHandle>,
    bypass_cache: bool,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
    started: Instant,
    hints: &mut HashMap<NodeId, crate::framework::dag_opt::ScheduleHint>,
    probes: &mut HashMap<InvocationKey, Option<Arc<CacheHit>>>,
    prepared_hits: &mut HashMap<NodeId, Arc<CacheHit>>,
) -> Result<(), PlanError> {
    prepared_hits.clear();
    if bypass_cache {
        for &node_id in ready {
            if !pruned.contains(&node_id) {
                hints.entry(node_id).or_default().cache_warm = false;
            }
        }
        return Ok(());
    }

    let mut node_keys = Vec::with_capacity(ready.len());
    let mut unseen_keys = Vec::new();
    let mut unseen = HashSet::new();
    for &node_id in ready {
        // A control-policy-pruned descendant can be re-added to `ready` when a
        // different parent completes. Its killed input intentionally has no
        // logical hash; the spawn loop will discard it, so do not probe it.
        if pruned.contains(&node_id) {
            continue;
        }
        let node = node_at(view, appended, orig_n, node_id);
        // A node whose key depends on cache extras resolved at run time, or
        // that is never cached, has no probeable key here: it is cold.
        if node.stage.resolves_cache_extras()
            || node.control.cache == Some(blut_types::admission::CachePolicy::Never)
        {
            hints.entry(node_id).or_default().cache_warm = false;
            continue;
        }
        let preds = predecessors(edges, node_id);
        let input_hash = gather_input_hash(node_id, &preds, logical_outputs)?;
        let key = node_cache_key(node, input_hash);
        node_keys.push((node_id, key));
        if !probes.contains_key(&key) && unseen.insert(key) {
            let node_idx = node_idx_of[&node_id];
            let into_stage_dir = job_dir
                .join("stages")
                .join(format!("{node_idx}-{}", node.stage.name()));
            unseen_keys.push((key, node.stage.clone(), into_stage_dir));
        }
    }

    let mut pending = Vec::with_capacity(unseen_keys.len());
    for (key, stage, path) in unseen_keys {
        pending.push(tagged_cache_lookup_off_thread(
            cache.clone(),
            key,
            stage,
            path,
        ));
    }
    let completed = futures::stream::iter(pending)
        .buffer_unordered(MAX_CACHE_PROBE_CONCURRENCY)
        .collect::<Vec<_>>();
    tokio::pin!(completed);
    let completed = tokio::select! {
        // If deadline and cancellation become ready together, preserve the
        // deadline error the loop's pre-probe check would have reported.
        biased;
        _ = sleep_until_opt(deadline), if deadline.is_some() => {
            return Err(PlanError::DeadlineExceeded {
                elapsed: started.elapsed(),
            });
        }
        _ = cancel.cancelled() => return Err(PlanError::Cancelled),
        completed = &mut completed => completed,
    };
    for (key, result) in completed {
        let hit = result.map_err(|error| {
            PlanError::Other(format!(
                "cache-aware probe worker failed for {}: {error}",
                key.to_hex()
            ))
        })?;
        probes.insert(key, hit.map(Arc::new));
    }

    for (node_id, key) in node_keys {
        let hit = probes.get(&key).and_then(Option::as_ref);
        hints.entry(node_id).or_default().cache_warm = hit.is_some();
        if let Some(hit) = hit {
            prepared_hits.insert(node_id, hit.clone());
        }
    }
    // `completed` may win immediately before expiry/cancellation, and the
    // synchronous result + hint loops above can still take time on a wide DAG.
    // Recheck after that work so a probe cannot return launchable hints after
    // the plan has stopped accepting new stages.
    if let Some(error) = plan_stop_error(deadline, started, cancel) {
        return Err(error);
    }
    Ok(())
}

/// Pick a real cache hit first when ADR 0102's cache-aware pass is enabled,
/// then highest user priority, then longest critical path. Ties use ascending
/// `NodeId`, keeping no-optimizer/all-neutral order byte-identical to historical
/// `ready.iter().next()`. Nodes absent from hints remain fully neutral.
///
/// Determinism: iteration is driven by the sorted `ready` set and only does
/// point `get`s into the `HashMap` `hints`; the composite key
/// `(cache_warm, user_priority, critical_path_len, Reverse(id))` is unique per
/// node (the
/// `Reverse(id)` tail is a total order), so the argmax never depends on
/// `max_by_key`'s tie rule. `user_priority` (ADR 0102) is 0 unless the
/// `priority_aware` pass ran, and `cache_warm` is false unless the cache-aware
/// pass ran, so default selection remains historical.
///
/// Cost: O(|ready|) per call (a linear argmax), vs the old `ready.iter().next()`
/// at O(log n). The `max_in_flight` cap bounds calls per loop pass and ML
/// training DAGs keep the ready set in the single-to-low-hundreds range, so the
/// linear scan is negligible; revisit only if a workload makes `ready` very wide.
pub(super) fn next_ready(
    ready: &BTreeSet<NodeId>,
    hints: &HashMap<NodeId, crate::framework::dag_opt::ScheduleHint>,
) -> Option<NodeId> {
    ready.iter().copied().max_by_key(|id| {
        let h = hints.get(id);
        // ADR 0102: a real cache hit is cheapest progress and dominates user
        // priority. Both fields stay neutral unless their default-off passes ran.
        let warm = h.map(|h| h.cache_warm).unwrap_or(false);
        let prio = h.map(|h| h.user_priority).unwrap_or(0);
        let cp = h.map(|h| h.critical_path_len).unwrap_or(0);
        (warm, prio, cp, std::cmp::Reverse(*id))
    })
}

/// Release a cache-key reservation that will never produce a completion.
///
/// Pipeline prediction is the only path that can abandon an in-flight key.
/// Ordinary completion performs the same cache-probe invalidation and waiter
/// wake-up inline. Keeping this operation explicit prevents a waiter deferred
/// behind a rejected manifest from disappearing permanently.
#[allow(clippy::too_many_arguments)]
pub(super) fn abandon_inflight_key(
    node_id: NodeId,
    key: InvocationKey,
    inflight_keys: &mut HashSet<InvocationKey>,
    node_key_of: &mut HashMap<NodeId, InvocationKey>,
    deferred: &mut HashMap<InvocationKey, Vec<NodeId>>,
    cache_probes: &mut HashMap<InvocationKey, Option<Arc<CacheHit>>>,
    prepared_cache_hits: &mut HashMap<NodeId, Arc<CacheHit>>,
    ready: &mut BTreeSet<NodeId>,
    pruned: &HashSet<NodeId>,
) {
    node_key_of.remove(&node_id);
    cache_probes.remove(&key);
    inflight_keys.remove(&key);
    if let Some(waiters) = deferred.remove(&key) {
        for waiter in waiters {
            prepared_cache_hits.remove(&waiter);
            if !pruned.contains(&waiter) {
                ready.insert(waiter);
            }
        }
    }
}
