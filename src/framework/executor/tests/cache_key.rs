// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: FW-1 cross-machine-stable cache keys.

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;

// ── FW-1 cross-machine-stable cache key ──────────────────────────
use crate::framework::artifact::ContentHash as CH;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct PathArt {
    pub(super) content: u8,
    pub(super) path: PathBuf,
}
impl Artifact for PathArt {
    const KIND: &'static str = "test.path_art";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> CH {
        CH::of_bytes(&[self.content])
    }
    fn primary_path(&self) -> &Path {
        &self.path
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub(super) struct PathArtArgs {
    pub(super) abs_path: String,
    pub(super) content: u8,
}

pub(super) struct MakePathArt;
#[async_trait]
impl Stage for MakePathArt {
    const NAME: &'static str = "make_path_art";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = PathArt;
    type Args = PathArtArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        args: &PathArtArgs,
    ) -> Result<PathArt, StageError> {
        Ok(PathArt {
            content: args.content,
            path: PathBuf::from(&args.abs_path),
        })
    }
}
impl Compatible<LamuTrainerBackend> for MakePathArt {}

pub(super) struct ConsumePathArt;
#[async_trait]
impl Stage for ConsumePathArt {
    const NAME: &'static str = "consume_path_art";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = PathArt;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        input: PathArt,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        Ok(Counter {
            n: input.content as u32,
        })
    }
}
impl Compatible<LamuTrainerBackend> for ConsumePathArt {}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct ExternalRef {
    pub(super) path: PathBuf,
    pub(super) content_hash: ContentHash,
}
impl Artifact for ExternalRef {
    const KIND: &'static str = "test.external-ref";
    const SCHEMA: u32 = 1;
    const ALLOW_EXTERNAL_PATHS: bool = true;
    fn content_hash(&self) -> ContentHash {
        self.content_hash
    }
    fn primary_path(&self) -> &Path {
        &self.path
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub(super) struct ExternalArgs {
    pub(super) path: PathBuf,
}

pub(super) struct MakeExternalRef;
#[async_trait]
impl Stage for MakeExternalRef {
    const NAME: &'static str = "make_external_ref";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = ExternalRef;
    type Args = ExternalArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        args: &ExternalArgs,
    ) -> Result<ExternalRef, StageError> {
        Ok(ExternalRef {
            path: args.path.clone(),
            content_hash: ContentHash::hash_file(&args.path).map_err(|source| StageError::Io {
                path: args.path.clone(),
                source,
            })?,
        })
    }
}
impl Compatible<LamuTrainerBackend> for MakeExternalRef {}

pub(super) static EXTERNAL_CONSUME_RUN_COUNT: AtomicU32 = AtomicU32::new(0);

pub(super) struct ConsumeExternalRef;
#[async_trait]
impl Stage for ConsumeExternalRef {
    const NAME: &'static str = "consume_external_ref";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ExternalRef;
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        input: ExternalRef,
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        EXTERNAL_CONSUME_RUN_COUNT.fetch_add(1, Ordering::SeqCst);
        let len = std::fs::metadata(&input.path)
            .map_err(|source| StageError::Io {
                path: input.path,
                source,
            })?
            .len();
        Ok(Counter { n: len as u32 })
    }
}
impl Compatible<LamuTrainerBackend> for ConsumeExternalRef {}

#[tokio::test]
async fn external_reference_succeeds_without_entering_portable_cache() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let external = tempfile::tempdir().unwrap();
    let external_path = external.path().join("corpus.bin");
    std::fs::write(&external_path, b"externally managed corpus").unwrap();
    let (job, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("external", serde_json::json!({}))
        .start(
            MakeExternalRef,
            ExternalArgs {
                path: external_path.clone(),
            },
        )
        .finish()
        .into_compiled();
    let result = SequentialExecutor::execute(plan, ctx).await.unwrap();
    assert_eq!(result.n_cache_hits, 0);
    assert_eq!(result.n_cache_misses, 1);
    assert!(external_path.exists());

    let sidecar = job
        .path()
        .join("stages/0-make_external_ref/output.metadata.json");
    let metadata = ArtifactMetadata::read_from(&sidecar).unwrap();
    assert_eq!(
        metadata.extra.get("persisted"),
        Some(&serde_json::json!(false))
    );
    assert_eq!(cache_entry_count(job.path()), 0);

    let rerun = Plan::<(), LamuTrainerBackend>::new("external", serde_json::json!({}))
        .start(
            MakeExternalRef,
            ExternalArgs {
                path: external_path,
            },
        )
        .finish()
        .into_compiled();
    let rerun = SequentialExecutor::execute(rerun, ExecCtx::new(job.path().to_path_buf()))
        .await
        .unwrap();
    assert_eq!(rerun.n_cache_hits, 0);
    assert_eq!(rerun.n_cache_misses, 1);
}

/// Records every event's level and message on the thread it is installed on.
#[derive(Clone, Default)]
pub(super) struct CapturedEvents(pub(super) Arc<std::sync::Mutex<Vec<(tracing::Level, String)>>>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CapturedEvents {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        struct Message(String);
        impl tracing::field::Visit for Message {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    self.0 = format!("{value:?}");
                }
            }
        }
        let mut message = Message(String::new());
        event.record(&mut message);
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push((*event.metadata().level(), message.0));
    }
}

/// A declared external reference (`ALLOW_EXTERNAL_PATHS`) was logged as a
/// warning on every run: `check_jsonl` and `load_dataset` said "not portable
/// and will not be cached" each time, for an outcome their artifact types
/// declare. It is still recorded, at debug.
#[tokio::test]
async fn a_declared_external_reference_is_not_a_warning() {
    use tracing_subscriber::layer::SubscriberExt as _;
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let external = tempfile::tempdir().unwrap();
    let external_path = external.path().join("corpus.bin");
    std::fs::write(&external_path, b"externally managed corpus").unwrap();
    let (_job, ctx) = fresh_ctx();
    let plan = Plan::<(), LamuTrainerBackend>::new("external", serde_json::json!({}))
        .start(
            MakeExternalRef,
            ExternalArgs {
                path: external_path,
            },
        )
        .finish()
        .into_compiled();
    let events = CapturedEvents::default();
    let subscriber = tracing_subscriber::registry().with(events.clone());
    let result = {
        // The test runtime is current-thread, so the executor's events are
        // emitted on this thread, where the subscriber is installed.
        let _scope = tracing::subscriber::set_default(subscriber);
        SequentialExecutor::execute(plan, ctx).await.unwrap()
    };
    assert_eq!(result.n_cache_misses, 1);
    let events = events.0.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let not_portable: Vec<_> = events
        .iter()
        .filter(|(_, message)| message.contains("not portable"))
        .collect();
    assert_eq!(not_portable.len(), 1, "still recorded once: {events:?}");
    assert_eq!(not_portable[0].0, tracing::Level::DEBUG, "{events:?}");
    assert!(
        events
            .iter()
            .all(|(level, _)| *level > tracing::Level::WARN),
        "no warning for a declared outcome: {events:?}"
    );
}

#[tokio::test]
async fn external_reference_identity_safely_keys_downstream_cache() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    EXTERNAL_CONSUME_RUN_COUNT.store(0, Ordering::SeqCst);
    let external = tempfile::tempdir().unwrap();
    let external_path = external.path().join("corpus.bin");
    std::fs::write(&external_path, b"first").unwrap();
    let (job, ctx) = fresh_ctx();

    let make_plan = || {
        Plan::<(), LamuTrainerBackend>::new("external-chain", serde_json::json!({}))
            .start(
                MakeExternalRef,
                ExternalArgs {
                    path: external_path.clone(),
                },
            )
            .then(ConsumeExternalRef, EmptyArgs)
            .finish()
            .into_compiled()
    };

    let cold = SequentialExecutor::execute(make_plan(), ctx).await.unwrap();
    assert_eq!(cold.n_cache_hits, 0);
    assert_eq!(cold.n_cache_misses, 2);
    assert_eq!(EXTERNAL_CONSUME_RUN_COUNT.load(Ordering::SeqCst), 1);

    let warm = SequentialExecutor::execute(make_plan(), ExecCtx::new(job.path().to_path_buf()))
        .await
        .unwrap();
    assert_eq!(warm.n_cache_hits, 1);
    assert_eq!(warm.n_cache_misses, 1);
    assert_eq!(EXTERNAL_CONSUME_RUN_COUNT.load(Ordering::SeqCst), 1);

    std::fs::write(&external_path, b"second payload").unwrap();
    let changed = SequentialExecutor::execute(make_plan(), ExecCtx::new(job.path().to_path_buf()))
        .await
        .unwrap();
    assert_eq!(changed.n_cache_hits, 0);
    assert_eq!(changed.n_cache_misses, 2);
    assert_eq!(EXTERNAL_CONSUME_RUN_COUNT.load(Ordering::SeqCst), 2);
}

pub(super) async fn downstream_input_hash(abs_path: &str, content: u8) -> CH {
    let td = tempfile::tempdir().unwrap();
    let ctx = ExecCtx::new(td.path().to_path_buf());
    let mut rx = ctx.status.subscribe();
    let plan = Plan::<(), LamuTrainerBackend>::new("fw1", serde_json::json!({}))
        .start(
            MakePathArt,
            PathArtArgs {
                abs_path: abs_path.to_string(),
                content,
            },
        )
        .then(ConsumePathArt, EmptyArgs)
        .finish()
        .into_compiled();
    SequentialExecutor::execute(plan, ctx).await.unwrap();
    let mut found = None;
    while let Ok(evt) = rx.try_recv() {
        if let StageEvent::StageBegin {
            node_idx: 1,
            input_hash,
            ..
        } = evt
        {
            found = Some(input_hash);
        }
    }
    found.expect("downstream StageBegin must carry an input_hash")
}

#[tokio::test]
async fn cache_key_stable_across_abs_path() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let h1 = downstream_input_hash("/machine-a/jobs/run1/stages/0-make_path_art/out", 7).await;
    let h2 = downstream_input_hash("/totally/different/machine-b/xyz/out", 7).await;
    assert_eq!(h1, h2, "FW-1: same content at different paths → same key");
    let h3 = downstream_input_hash("/machine-a/jobs/run1/stages/0-make_path_art/out", 8).await;
    assert_ne!(h1, h3, "different content must still change the key");
}

#[tokio::test]
async fn content_hash_invoked_for_deterministic_stage() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let abs = "/some/abs/path/out";
    let content = 42u8;
    let observed = downstream_input_hash(abs, content).await;
    let art = PathArt {
        content,
        path: PathBuf::from(abs),
    };
    let want = art.content_hash();
    assert_eq!(observed, want, "FW-1: logical hash = content_hash()");
    let erased = ErasedArtifact::from_typed(&art).unwrap();
    let handle_hash = content_hash_from_erased(&erased);
    assert_ne!(
        observed, handle_hash,
        "content hash must differ from handle hash here"
    );
}

#[tokio::test]
async fn downstream_lineage_uses_predecessor_content_id() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let td = tempfile::tempdir().unwrap();
    let ctx = ExecCtx::new(td.path().to_path_buf());
    let mut rx = ctx.status.subscribe();
    let plan = Plan::<(), LamuTrainerBackend>::new("a09-lineage", serde_json::json!({}))
        .start(
            MakePathArt,
            PathArtArgs {
                abs_path: "/machine-local/hint".into(),
                content: 9,
            },
        )
        .then(ConsumePathArt, EmptyArgs)
        .finish()
        .into_compiled();
    SequentialExecutor::execute(plan, ctx).await.unwrap();

    let mut producer = None;
    let mut consumer_inputs = Vec::new();
    while let Ok(event) = rx.try_recv() {
        match event {
            StageEvent::StageEnd {
                node_idx: 0,
                content_id,
                ..
            } => producer = content_id,
            StageEvent::StageBegin {
                node_idx: 1,
                input_content_ids,
                ..
            } => consumer_inputs = input_content_ids,
            _ => {}
        }
    }
    assert_eq!(
        consumer_inputs,
        vec![producer.expect("producer ArtifactContentId")]
    );
}

/// Capture the EMITTED `StageEnd.output_hash` for node 0 of a single-stage
/// plan (the recorded provenance hash my B.1(a) fix changed).
pub(super) async fn recorded_output_hash(abs_path: &str, content: u8) -> CH {
    let td = tempfile::tempdir().unwrap();
    let ctx = ExecCtx::new(td.path().to_path_buf());
    let mut rx = ctx.status.subscribe();
    let plan = Plan::<(), LamuTrainerBackend>::new("fw1b", serde_json::json!({}))
        .start(
            MakePathArt,
            PathArtArgs {
                abs_path: abs_path.to_string(),
                content,
            },
        )
        .finish()
        .into_compiled();
    SequentialExecutor::execute(plan, ctx).await.unwrap();
    let mut found = None;
    while let Ok(evt) = rx.try_recv() {
        if let StageEvent::StageEnd {
            node_idx: 0,
            content_id,
            ..
        } = evt
        {
            found = content_id.map(ArtifactContentId::digest);
        }
    }
    found.expect("StageEnd must carry a ArtifactContentId")
}

#[tokio::test]
async fn recorded_output_hash_is_content_based_and_path_stable() {
    // A09: the emitted StageEnd.content_id is path-stable and intentionally lives in a different domain
    // from the logical artifact hash used by downstream invocation keys.
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let h1 = recorded_output_hash("/machine-a/jobs/r1/stages/0-make/out", 7).await;
    let h2 = recorded_output_hash("/machine-b/elsewhere/out", 7).await;
    assert_eq!(
        h1, h2,
        "B.1(a): recorded output_hash stable across abs paths"
    );
    let art = PathArt {
        content: 7,
        path: PathBuf::from("/machine-a/jobs/r1/stages/0-make/out"),
    };
    assert_ne!(
        h1,
        art.content_hash(),
        "ArtifactContentId and logical content_hash use distinct domains"
    );
    let erased = ErasedArtifact::from_typed(&art).unwrap();
    assert_ne!(
        h1,
        content_hash_from_erased(&erased),
        "must not be the path-embedding handle hash"
    );
    let h3 = recorded_output_hash("/machine-a/jobs/r1/stages/0-make/out", 8).await;
    assert_ne!(h1, h3, "different content must change the recorded hash");
}
