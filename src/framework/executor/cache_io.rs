// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Cache lookups off the async runtime, keyed cache extras, and serving
//! cache hits.

use super::*;

/// Run ONE node: cache lookup → tmp dir → resource permits → run →
/// (cancel check) → atomic promote → rebase → sidecar → cache insert →
/// events. The single home of the FW-2 atomicity contract. Emits
/// lifecycle events via `env.status`; never manages the status
/// writer's lifecycle (the coordinator owns that).
pub(super) async fn cache_lookup_off_thread(
    cache: Arc<CacheHandle>,
    key: InvocationKey,
    stage: Arc<dyn StageDyn>,
    into_stage_dir: PathBuf,
) -> Result<Option<CacheHit>, tokio::task::JoinError> {
    tokio::task::spawn_blocking(move || cache.lookup(key, stage.as_ref(), &into_stage_dir)).await
}

pub(super) async fn tagged_cache_lookup_off_thread(
    cache: Arc<CacheHandle>,
    key: InvocationKey,
    stage: Arc<dyn StageDyn>,
    into_stage_dir: PathBuf,
) -> (
    InvocationKey,
    Result<Option<CacheHit>, tokio::task::JoinError>,
) {
    (
        key,
        cache_lookup_off_thread(cache, key, stage, into_stage_dir).await,
    )
}

pub(super) async fn cache_presence_probe_off_thread(
    cache: Arc<CacheHandle>,
    key: InvocationKey,
) -> Result<std::io::Result<bool>, tokio::task::JoinError> {
    tokio::task::spawn_blocking(move || cache.probe_presence(key)).await
}

/// A node's cache extras (#143) and the key they give it.
///
/// The extras are resolved before the cache lookup, again once the node is
/// admitted, just before its program starts, and once more when the program
/// has ended (#179). A declared input edited while the node waited gives it
/// a new key, under which it looks the cache up again; one edited while the
/// program ran keeps its output out of the cache.
pub(super) struct KeyedExtras {
    /// The key from `build_task`, before any extras.
    pub(super) base_key: InvocationKey,
    /// The canonical args from `build_task`, before any extras.
    pub(super) base_canon_args: Vec<u8>,
    /// The extras the node's current key was made from.
    pub(super) extras: crate::framework::invocation_identity::NodeCacheExtras,
}

impl KeyedExtras {
    pub(super) fn new(task: &NodeTask) -> Self {
        Self {
            base_key: task.key,
            base_canon_args: task.canon_args.clone(),
            extras: Default::default(),
        }
    }

    /// Key `task` by `extras`. No extras keep the key from `build_task`.
    pub(super) fn key(
        &mut self,
        task: &mut NodeTask,
        extras: crate::framework::invocation_identity::NodeCacheExtras,
    ) {
        if extras.is_empty() {
            task.canon_args = self.base_canon_args.clone();
            task.key = self.base_key;
        } else {
            task.canon_args = crate::framework::invocation_identity::extend_canon_args(
                &self.base_canon_args,
                &extras,
            );
            task.key = CacheHandle::key_for_canon_bytes_partitioned(
                task.stage.name(),
                task.stage.schema(),
                task.input_hash,
                &task.canon_args,
                &node_code_sha(task.stage.as_ref()),
                task.partition.as_ref(),
                task.seed,
            );
        }
        self.extras = extras;
    }
}

/// Resolve `task`'s cache extras on a blocking thread: a stage reads its
/// input files there and may run toolchain probes.
pub(super) async fn resolve_cache_extras(
    task: &NodeTask,
) -> Result<crate::framework::invocation_identity::NodeCacheExtras, String> {
    let stage = task.stage.clone();
    let args = task.args.clone();
    tokio::task::spawn_blocking(move || stage.cache_extras_erased(&args))
        .await
        .map_err(|error| {
            format!(
                "cache extras worker failed for {}: {error}",
                task.stage.name()
            )
        })
}

/// What differs between two resolutions of a node's extras, by name only
/// (never a value): `input a.txt, env NAME, toolchain rustc -Vv`.
pub(super) fn changed_extras(
    before: &crate::framework::invocation_identity::NodeCacheExtras,
    after: &crate::framework::invocation_identity::NodeCacheExtras,
) -> String {
    let mut changed = Vec::new();
    for (what, before, after) in [
        ("input", &before.input_digests, &after.input_digests),
        ("env", &before.env, &after.env),
        ("toolchain", &before.toolchain, &after.toolchain),
    ] {
        let names: BTreeSet<&String> = before.keys().chain(after.keys()).collect();
        changed.extend(
            names
                .into_iter()
                .filter(|name| before.get(*name) != after.get(*name))
                .map(|name| format!("{what} {name}")),
        );
    }
    changed.join(", ")
}

/// Whether `task` is neither looked up nor stored: `cache = "never"` on the
/// node, or a stage that says this invocation is not cacheable.
pub(super) fn cache_disabled_for(task: &NodeTask) -> bool {
    task.control.cache == Some(blut_types::admission::CachePolicy::Never)
        || !task.stage.cacheable_erased(&task.args)
}

/// What resolving a node's extras again after admission found (#179).
pub(super) enum AdmittedExtras {
    /// Nothing changed; the node keeps its key.
    Same,
    /// Something changed; the node has its new key and missed the cache.
    Rekeyed,
    /// Something changed and the new key is a cache hit, served.
    Hit(Box<NodeOutcome>),
}

/// Resolve `task`'s extras again once it is admitted, just before its
/// program starts. On a change `task` takes the new key and looks the cache
/// up again. Kept out of `run_node_with_admission` so its temporaries are
/// not part of that function's (large) frame.
pub(super) async fn recheck_extras_after_admission(
    task: &mut NodeTask,
    keyed: &mut KeyedExtras,
    env: &NodeEnv,
    final_stage_dir: &std::path::Path,
) -> Result<AdmittedExtras, NodeFailure> {
    let extras = Box::pin(resolve_cache_extras(task))
        .await
        .map_err(NodeFailure::Other)?;
    if extras == keyed.extras {
        return Ok(AdmittedExtras::Same);
    }
    tracing::info!(
        "{} (node {}): {} changed while it waited; looking it up again under its new key",
        task.stage.name(),
        task.node_idx,
        changed_extras(&keyed.extras, &extras)
    );
    keyed.key(task, extras);
    if !(env.bypass_cache || cache_disabled_for(task))
        && let Some(hit) = Box::pin(lookup_cache_hit(task, env, final_stage_dir)).await?
        && let Some(outcome) = Box::pin(serve_cache_hit(task, env, hit, final_stage_dir)).await
    {
        return Ok(AdmittedExtras::Hit(Box::new(outcome)));
    }
    Ok(AdmittedExtras::Rekeyed)
}

/// Resolve `task`'s extras once its program has ended: why its output must
/// not be cached under its key, or `None` when nothing changed. An input
/// that changed while the program ran may or may not be what it read, so
/// neither key describes the output.
pub(super) async fn recheck_extras_after_run(
    task: &NodeTask,
    keyed: &KeyedExtras,
) -> Option<String> {
    match Box::pin(resolve_cache_extras(task)).await {
        Ok(extras) if extras == keyed.extras => None,
        Ok(extras) => Some(format!(
            "{} changed while it ran",
            changed_extras(&keyed.extras, &extras)
        )),
        Err(error) => Some(format!(
            "its cache extras could not be resolved after the run ({error})"
        )),
    }
}

/// Say that `task`'s output is not cached because of `why`: a warning when
/// it would otherwise have been, info when it never would have been (only
/// downstream identity changes then).
pub(super) fn log_unkeyed_output(task: &NodeTask, why: &str, would_cache: bool) {
    let (stage_name, idx) = (task.stage.name(), task.node_idx);
    if would_cache {
        tracing::warn!("{stage_name} (node {idx}): {why}; its output is kept but not cached");
    } else {
        tracing::info!(
            "{stage_name} (node {idx}): {why}; downstream nodes key on its output's content"
        );
    }
}

/// Point an attempt's execution request at `task`'s current key.
pub(super) fn rekey_request(request: &mut ExecutionRequest, task: &NodeTask) {
    request.invocation_key = task.key;
    request.args_hash = ContentHash::of_bytes(&task.canon_args);
}

/// Look `task.key` up in the cache; a hit restores into `final_stage_dir`.
pub(super) async fn lookup_cache_hit(
    task: &NodeTask,
    env: &NodeEnv,
    final_stage_dir: &std::path::Path,
) -> Result<Option<Arc<CacheHit>>, NodeFailure> {
    let hit = cache_lookup_off_thread(
        env.cache.clone(),
        task.key,
        task.stage.clone(),
        final_stage_dir.to_path_buf(),
    )
    .await
    .map_err(|error| {
        NodeFailure::Other(format!(
            "cache lookup worker failed for {}: {error}",
            task.stage.name()
        ))
    })?;
    Ok(hit.map(Arc::new))
}

/// Serve `task` from `hit`, the cache's entry for `task.key`. The stage's
/// effects are restored first (a command's output files); `None` when that
/// fails, and the node then runs as a miss.
pub(super) async fn serve_cache_hit(
    task: &NodeTask,
    env: &NodeEnv,
    hit: Arc<CacheHit>,
    final_stage_dir: &std::path::Path,
) -> Option<NodeOutcome> {
    let idx = task.node_idx;
    let stage_name = task.stage.name().to_string();
    let stage = task.stage.clone();
    let args = task.args.clone();
    let restore_hit = hit.clone();
    let stage_dir = final_stage_dir.to_path_buf();
    let restored = tokio::task::spawn_blocking(move || {
        stage.restore_on_hit_erased(&args, &restore_hit.artifact, &stage_dir)
    })
    .await;
    match restored {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            tracing::warn!(
                "{stage_name}: restoring the cached result failed ({error}); running it"
            );
            return None;
        }
        Err(error) => {
            tracing::warn!("{stage_name}: restore worker failed ({error}); running it");
            return None;
        }
    }
    let hit = Arc::try_unwrap(hit).unwrap_or_else(|shared| (*shared).clone());
    env.status.emit(StageEvent::StageSkipped {
        node_idx: idx,
        stage_name: stage_name.clone(),
        invocation_key: task.key,
        content_id: Some(hit.content_id),
        tier: Some(hit.tier.to_string()),
    });
    let logical = compute_logical_output_hash(
        task.stage.as_ref(),
        &hit.artifact,
        task.stage.deterministic(),
        &stage_name,
        task.stage.schema(),
        task.input_hash,
        &task.canon_args,
        task.seed,
    );
    // A cache hit is still a materialization of THIS job. Mirror a small
    // sidecar + cache proof into its stage directory so lineage ingestion
    // and partition status do not produce artifact-less "done" jobs.
    let stage_dir = final_stage_dir;
    if let Err(e) = std::fs::create_dir_all(stage_dir) {
        tracing::warn!("cache-hit stage dir {}: {e}", stage_dir.display());
    } else {
        let metadata = ArtifactMetadata::new(
            hit.artifact.kind.clone(),
            hit.artifact.schema,
            hit.content_id,
        )
        .with_logical_hash(logical)
        .with_extra("persisted", serde_json::Value::Bool(true))
        .with_stage(stage_name.clone())
        .with_files(hit.files.clone());
        if let Err(e) = metadata.write_to(&stage_dir.join("output.metadata.json")) {
            tracing::warn!("cache-hit sidecar {}: {e}", stage_dir.display());
        }
        let proof = crate::framework::cache::CacheProof {
            key: task.key,
            entry_path: env.cache.entry_path_for_write(task.key),
        };
        if let Err(e) = proof.write_to(&stage_dir.join("cache-proof.json")) {
            tracing::warn!("cache-hit proof {}: {e}", stage_dir.display());
        }
    }
    Some(NodeOutcome {
        node_id: task.node_id,
        output: hit.artifact,
        in_process_output: None,
        content_id: hit.content_id,
        logical,
        cache_hit: true,
        key: task.key,
    })
}
