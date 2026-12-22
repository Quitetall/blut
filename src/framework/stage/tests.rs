// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam

use super::erased::rebase_path_strings;
use super::*;
use crate::framework::artifact::{ContentHash, ListOf};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

// ── A toy artifact + a toy stage to exercise erased dispatch ──

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Words {
    text: String,
}

impl Artifact for Words {
    const KIND: &'static str = "test.words";
    const SCHEMA: u32 = 1;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(self.text.as_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Count {
    n: usize,
}

impl Artifact for Count {
    const KIND: &'static str = "test.count";
    const SCHEMA: u32 = 1;
    const PIPELINE_STANDARD_ENCODING: bool = true;
    fn pipeline_storage_is_stable(&self, _producer_stage_dir: &Path) -> bool {
        true
    }
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.n.to_le_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Deserialize)]
struct FailsSerialize;

impl Serialize for FailsSerialize {
    fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        Err(serde::ser::Error::custom(
            "intentional pipeline test failure",
        ))
    }
}

impl Artifact for FailsSerialize {
    const KIND: &'static str = "test.fails_serialize";
    const SCHEMA: u32 = 1;
    const PIPELINE_STANDARD_ENCODING: bool = true;

    fn pipeline_storage_is_stable(&self, _producer_stage_dir: &Path) -> bool {
        true
    }

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(b"never reached")
    }

    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

static OVERSIZED_ENCODE_CALLS: AtomicUsize = AtomicUsize::new(0);
static CUSTOM_ENCODE_CALLS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Debug, Serialize, Deserialize)]
struct OversizedEncodeProbe {
    bytes: Vec<u8>,
}

impl Artifact for OversizedEncodeProbe {
    const KIND: &'static str = "test.oversized_encode_probe";
    const SCHEMA: u32 = 1;
    const PIPELINE_STANDARD_ENCODING: bool = true;

    fn pipeline_storage_is_stable(&self, _producer_stage_dir: &Path) -> bool {
        true
    }

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.bytes)
    }

    fn primary_path(&self) -> &Path {
        Path::new(".")
    }

    fn encode_erased(&self) -> Result<ErasedArtifact, ErasedEncodeError> {
        OVERSIZED_ENCODE_CALLS.fetch_add(1, Ordering::SeqCst);
        Ok(ErasedArtifact {
            kind: Self::KIND.into(),
            schema: Self::SCHEMA,
            payload: self.bytes.clone(),
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct CustomEncodeBomb {
    marker: u8,
}

impl Artifact for CustomEncodeBomb {
    const KIND: &'static str = "test.custom_encode_bomb";
    const SCHEMA: u32 = 1;
    const PIPELINE_STANDARD_ENCODING: bool = true;

    fn pipeline_storage_is_stable(&self, _producer_stage_dir: &Path) -> bool {
        true
    }

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&[self.marker])
    }

    fn primary_path(&self) -> &Path {
        Path::new(".")
    }

    fn encode_erased(&self) -> Result<ErasedArtifact, ErasedEncodeError> {
        CUSTOM_ENCODE_CALLS.fetch_add(1, Ordering::SeqCst);
        Ok(ErasedArtifact {
            kind: Self::KIND.into(),
            schema: Self::SCHEMA,
            payload: vec![self.marker; 1024 * 1024],
        })
    }
}

/// Counts words. The minimal complete stage.
struct WordCount;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct WordCountArgs {
    delimiter: String,
}

#[async_trait]
impl Stage for WordCount {
    const NAME: &'static str = "word_count";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Words;
    type Output = Count;
    type Args = WordCountArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: Self::Input,
        args: &Self::Args,
    ) -> Result<Self::Output, StageError> {
        let n = input.text.split(args.delimiter.as_str()).count();
        Ok(Count { n })
    }
}

/// Pipeline-certified list producer used to prove the typed/erased
/// manifest seam without changing the minimal default stage above.
struct PipelineWordLengths;

#[async_trait]
impl Stage for PipelineWordLengths {
    const NAME: &'static str = "pipeline_word_lengths";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const PIPELINE_OUTPUT_SAFE: bool = true;
    type Input = Words;
    type Output = ListOf<Count>;
    type Args = WordCountArgs;

    fn pipeline_manifest(
        &self,
        input: &Self::Input,
        args: &Self::Args,
    ) -> Option<PipelineManifest> {
        Some(PipelineManifest::new(
            input
                .text
                .split(args.delimiter.as_str())
                .map(|word| Count { n: word.len() }.content_hash())
                .collect(),
        ))
    }

    async fn run(
        &self,
        _ctx: &StageContext,
        input: Self::Input,
        args: &Self::Args,
    ) -> Result<Self::Output, StageError> {
        Ok(ListOf(
            input
                .text
                .split(args.delimiter.as_str())
                .map(|word| Count { n: word.len() })
                .collect(),
        ))
    }
}

/// A stage context whose job directory is a temporary directory removed
/// when the test drops it. It used to leak the directory
/// (`mem::forget`), one per test per run.
struct TestCtx {
    ctx: StageContext,
    _dir: tempfile::TempDir,
}

impl std::ops::Deref for TestCtx {
    type Target = StageContext;
    fn deref(&self) -> &StageContext {
        &self.ctx
    }
}

impl std::ops::DerefMut for TestCtx {
    fn deref_mut(&mut self) -> &mut StageContext {
        &mut self.ctx
    }
}

fn ctx() -> TestCtx {
    let dir = tempfile::tempdir().unwrap();
    let job = dir.path().to_path_buf();
    let stage = job.join("stages/0-word_count");
    TestCtx {
        ctx: StageContext::for_test(job, stage),
        _dir: dir,
    }
}

// ── ErasedArtifact round trip ─────────────────────────────────

#[test]
fn erased_round_trip_preserves_kind_and_schema() {
    let w = Words {
        text: "a b c".into(),
    };
    let e = ErasedArtifact::from_typed(&w).unwrap();
    assert_eq!(e.kind, "test.words");
    assert_eq!(e.schema, 1);
    let back: Words = e.into_typed().unwrap();
    assert_eq!(back.text, "a b c");
}

#[test]
fn erased_into_typed_kind_mismatch_errors() {
    let w = Words { text: "x".into() };
    let e = ErasedArtifact::from_typed(&w).unwrap();
    // Try to decode as Count.
    let r: Result<Count, _> = e.into_typed();
    match r {
        Err(ErasedDecodeError::Kind { expected, got }) => {
            assert_eq!(expected, "test.count");
            assert_eq!(got, "test.words");
        }
        other => panic!("wrong variant: {:?}", other.err()),
    }
}

#[test]
fn erased_into_typed_schema_mismatch_errors() {
    // Hand-craft an ErasedArtifact with mismatched schema. The
    // payload bytes are still valid bincode of Words; the schema
    // check fires before deserialize.
    let payload = bincode::serialize(&Words { text: "x".into() }).unwrap();
    let e = ErasedArtifact {
        kind: "test.words".into(),
        schema: 99,
        payload,
    };
    let r: Result<Words, _> = e.into_typed();
    assert!(matches!(
        r,
        Err(ErasedDecodeError::Schema {
            expected: 1,
            got: 99
        })
    ));
}

// ── Stage typed contract ─────────────────────────────────────

#[tokio::test]
async fn typed_stage_run_returns_output() {
    let ctx = ctx();
    let s = WordCount;
    let out = s
        .run(
            &ctx,
            Words {
                text: "a b c".into(),
            },
            &WordCountArgs {
                delimiter: " ".into(),
            },
        )
        .await
        .unwrap();
    assert_eq!(out.n, 3);
}

// ── Erased dispatch through StageDyn ─────────────────────────

#[tokio::test]
async fn erased_dispatch_round_trip_via_stagedyn() {
    let ctx = ctx();
    let s: Box<dyn StageDyn> = Box::new(WordCount);

    let input = ErasedArtifact::from_typed(&Words {
        text: "alpha,beta,gamma".into(),
    })
    .unwrap();
    let args = serde_json::json!({"delimiter": ","});

    let output = s.run_erased(&ctx, input, args).await.unwrap();
    assert_eq!(output.kind, "test.count");
    assert_eq!(output.schema, 1);
    let count: Count = output.into_typed().unwrap();
    assert_eq!(count.n, 3);
}

#[tokio::test]
async fn erased_dispatch_kind_mismatch_returns_kind_error() {
    let ctx = ctx();
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    let wrong = ErasedArtifact::from_typed(&Count { n: 5 }).unwrap();
    let r = s
        .run_erased(&ctx, wrong, serde_json::json!({"delimiter": " "}))
        .await;
    match r {
        Err(StageError::KindMismatch {
            stage,
            expected,
            got,
        }) => {
            assert_eq!(stage, "word_count");
            assert_eq!(expected, "test.words");
            assert_eq!(got, "test.count");
        }
        other => panic!("wrong variant: {:?}", other.err()),
    }
}

#[tokio::test]
async fn erased_dispatch_bad_args_returns_args_deserialize() {
    let ctx = ctx();
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    let input = ErasedArtifact::from_typed(&Words { text: "x".into() }).unwrap();
    // Args expects a `delimiter` String — pass an int. Must
    // surface as ArgsDeserialize, NOT InputDeserialize, so log
    // readers can tell "bad recipe args" from "bad upstream
    // artifact".
    let bad_args = serde_json::json!({"delimiter": 42});
    let r = s.run_erased(&ctx, input, bad_args).await;
    match r {
        Err(StageError::ArgsDeserialize { stage, .. }) => {
            assert_eq!(stage, "word_count");
        }
        other => panic!("wrong variant: {:?}", other.err()),
    }
}

#[tokio::test]
async fn erased_dispatch_bad_input_returns_input_deserialize() {
    let ctx = ctx();
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    // Hand-craft an input whose kind matches but whose payload
    // doesn't deserialize as Words (garbage bytes).
    let bad_input = ErasedArtifact {
        kind: "test.words".into(),
        schema: 1,
        payload: vec![0xFF, 0xFF, 0xFF, 0xFF],
    };
    let good_args = serde_json::json!({"delimiter": " "});
    let r = s.run_erased(&ctx, bad_input, good_args).await;
    match r {
        Err(StageError::InputDeserialize { stage, .. }) => {
            assert_eq!(stage, "word_count");
        }
        other => panic!("wrong variant: {:?}", other.err()),
    }
}

// ── P7/P6 defaulted hooks: a non-overriding stage gets the defaults ──

#[tokio::test]
async fn default_stage_hooks_are_inert() {
    let ctx = ctx();
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    // preflight defaults to Ok(()).
    assert!(
        s.preflight_erased(&serde_json::json!({"delimiter": " "}))
            .await
            .is_ok(),
        "default preflight is Ok"
    );
    // resume_handle defaults to None (not resumable).
    assert!(
        s.resume_handle_erased(&ctx, &serde_json::json!({"delimiter": " "}))
            .is_none(),
        "default resume_handle is None"
    );
    // divergence_check defaults to false (KillOnNaN still independently scans).
    assert!(
        !s.divergence_check(&serde_json::json!({"loss": 0.4})),
        "default divergence_check is false"
    );
}

#[tokio::test]
async fn preflight_erased_surfaces_bad_args() {
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    // delimiter must be a String; an int fails the args-deserialize → a
    // preflight failure (the recipe gave the stage args it can't parse).
    let r = s
        .preflight_erased(&serde_json::json!({"delimiter": 42}))
        .await;
    assert!(matches!(r, Err(StageError::ArgsDeserialize { stage, .. }) if stage == "word_count"));
}

/// A stage whose args all have defaults: the shape most cookbook stages
/// use, and the one where a typo'd key used to vanish without a trace.
struct DefaultedWordCount;

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
struct DefaultedArgs {
    delimiter: String,
}

#[async_trait]
impl Stage for DefaultedWordCount {
    const NAME: &'static str = "defaulted_word_count";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Words;
    type Output = Count;
    type Args = DefaultedArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: Self::Input,
        _args: &Self::Args,
    ) -> Result<Self::Output, StageError> {
        Ok(Count {
            n: input.text.len(),
        })
    }
}

#[test]
fn check_args_refuses_unknown_keys_and_bad_types_before_anything_runs() {
    let s: Box<dyn StageDyn> = Box::new(DefaultedWordCount);
    let err = s
        .check_args(&serde_json::json!({"delimitor": " "}))
        .expect_err("a typo'd key must not be dropped");
    assert!(err.to_string().contains("'delimitor'"), "{err}");
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    assert!(matches!(
        s.check_args(&serde_json::json!({"delimiter": 42})),
        Err(StageError::ArgsDeserialize { stage, .. }) if stage == "word_count"
    ));
    assert!(s.check_args(&serde_json::json!({"delimiter": " "})).is_ok());
}

/// A `.toml`/`.json` node that omits `args` carries `null`; an
/// all-defaults args struct used to fail on it at run time.
#[tokio::test]
async fn omitted_args_decode_for_an_all_defaults_stage() {
    let s: Box<dyn StageDyn> = Box::new(DefaultedWordCount);
    assert!(s.check_args(&serde_json::Value::Null).is_ok());
    assert!(s.preflight_erased(&serde_json::Value::Null).await.is_ok());
    // A stage with a required field still refuses `null`.
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    assert!(s.check_args(&serde_json::Value::Null).is_err());
}

#[tokio::test]
async fn resume_handle_erased_bad_args_is_none_not_error() {
    let ctx = ctx();
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    // Unparseable args ⇒ None (can't determine a resume point) — never
    // blocks; the run just starts fresh.
    assert!(
        s.resume_handle_erased(&ctx, &serde_json::json!({"delimiter": 42}))
            .is_none()
    );
}

// ── Constants accessible through StageDyn ────────────────────

#[test]
fn stagedyn_exposes_constants() {
    let s: Box<dyn StageDyn> = Box::new(WordCount);
    assert_eq!(s.name(), "word_count");
    assert_eq!(s.schema(), 1);
    assert_eq!(s.resources(), &[Resource::Cpu]);
    assert_eq!(s.execution_boundary(), StageExecutionBoundary::Opaque);
    assert!(!s.pipeline_output_safe());
    assert!(!s.pipeline_input_safe());
    assert_eq!(s.input_kind(), "test.words");
    assert_eq!(s.output_kind(), "test.count");
    // `args_schema` must be RESOLVABLE, not merely non-null. Asserting
    // only `!= Null` is what let a dangling `$ref` — a reference into a
    // definitions map that was never emitted — pass for as long as it did,
    // while every consumer resolved it to a stage with no arguments.
    let schema = s.args_schema();
    assert!(
        schema != serde_json::Value::Null,
        "args_schema unexpectedly null"
    );
    if let Some(reference) = schema.get("$ref").and_then(|r| r.as_str()) {
        let key = reference
            .strip_prefix("#/definitions/")
            .unwrap_or_else(|| panic!("unexpected $ref form {reference}"));
        let target = schema
            .get("definitions")
            .and_then(|d| d.get(key))
            .unwrap_or_else(|| {
                panic!("args_schema $ref '{reference}' has no definition; consumers see no args")
            });
        assert!(
            target.get("properties").is_some(),
            "resolved args schema carries no properties"
        );
    }
}

#[test]
fn stagedyn_decodes_the_typed_pipeline_manifest() {
    let stage: Box<dyn StageDyn> = Box::new(PipelineWordLengths);
    let input = ErasedArtifact::from_typed(&Words {
        text: "a,three".into(),
    })
    .unwrap();
    let args = serde_json::json!({"delimiter": ","});

    assert!(stage.pipeline_output_safe());
    let manifest = stage
        .pipeline_manifest_erased(&input, &args)
        .unwrap()
        .expect("certified producer declares a manifest");
    assert_eq!(
        manifest.element_hashes,
        vec![Count { n: 1 }.content_hash(), Count { n: 5 }.content_hash()]
    );
}

#[test]
fn default_pipeline_manifest_is_inert() {
    let stage: Box<dyn StageDyn> = Box::new(WordCount);
    let input = ErasedArtifact::from_typed(&Words { text: "a b".into() }).unwrap();
    let args = serde_json::json!({"delimiter": " "});

    assert!(!stage.pipeline_output_safe());
    assert_eq!(stage.pipeline_manifest_erased(&input, &args).unwrap(), None);
}

#[tokio::test]
async fn pipeline_slot_is_held_across_queued_and_running_states() {
    let first = Count { n: 7 };
    let envelope = ErasedArtifact::from_typed(&first).unwrap();
    let max_item_bytes = u64::try_from(bincode::serialize(&envelope).unwrap().len()).unwrap();
    let (emitter, mut receiver) =
        pipeline_channel(1, max_item_bytes, Count::KIND, "pipeline_word_lengths");
    let mut ctx = ctx();
    ctx.pipeline_emitter = Some(emitter);

    assert!(ctx.pipeline_enabled());
    assert!(ctx.emit_pipeline_item(4, &first).await.unwrap());
    let running = receiver.recv().await.expect("first emission");
    assert_eq!(running.index, 4);
    assert_eq!(running.artifact.kind, Count::KIND);
    assert_eq!(running.content_hash, first.content_hash());

    let blocked = tokio::time::timeout(
        std::time::Duration::from_millis(20),
        ctx.emit_pipeline_item(5, &Count { n: 8 }),
    )
    .await;
    assert!(
        blocked.is_err(),
        "running item must continue holding its slot"
    );

    drop(running);
    assert!(ctx.emit_pipeline_item(5, &Count { n: 8 }).await.unwrap());
    assert_eq!(receiver.recv().await.expect("second emission").index, 5);
}

#[tokio::test]
async fn pipeline_slot_wait_honors_stage_cancellation() {
    let item = Count { n: 7 };
    let envelope = ErasedArtifact::from_typed(&item).unwrap();
    let max_item_bytes = u64::try_from(bincode::serialize(&envelope).unwrap().len()).unwrap();
    let (emitter, mut receiver) =
        pipeline_channel(1, max_item_bytes, Count::KIND, "pipeline_word_lengths");
    let mut ctx = ctx();
    ctx.pipeline_emitter = Some(emitter);
    assert!(ctx.emit_pipeline_item(0, &item).await.unwrap());
    let running = receiver.recv().await.expect("slot-holding emission");

    let cancel = ctx.cancel.clone();
    let cancel_task = tokio::spawn(async move {
        tokio::task::yield_now().await;
        cancel.cancel();
    });
    assert!(matches!(
        ctx.emit_pipeline_item(1, &item).await,
        Err(StageError::Cancelled)
    ));
    cancel_task.await.unwrap();
    drop(running);
}

#[tokio::test]
async fn pipeline_declines_absent_closed_wrong_kind_and_oversize_lanes() {
    let mut ctx = ctx();
    let item = Count { n: 11 };
    assert!(!ctx.pipeline_enabled());
    assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());

    let envelope = ErasedArtifact::from_typed(&item).unwrap();
    let exact = u64::try_from(bincode::serialize(&envelope).unwrap().len()).unwrap();
    let (emitter, mut receiver) = pipeline_channel(1, exact, Count::KIND, "pipeline_word_lengths");
    ctx.pipeline_emitter = Some(emitter);
    assert!(
        !ctx.emit_pipeline_item(
            0,
            &Words {
                text: "wrong".into()
            }
        )
        .await
        .unwrap()
    );
    assert!(ctx.emit_pipeline_item(0, &item).await.unwrap());
    drop(receiver.recv().await.expect("exact-size emission"));

    let (emitter, receiver) = pipeline_channel(1, exact - 1, Count::KIND, "pipeline_word_lengths");
    ctx.pipeline_emitter = Some(emitter);
    assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());

    drop(receiver);
    assert!(!ctx.pipeline_enabled());
    assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());
}

#[tokio::test]
async fn pipeline_propagates_artifact_serialization_errors() {
    let (emitter, _receiver) =
        pipeline_channel(1, 4096, FailsSerialize::KIND, "pipeline_word_lengths");
    let mut ctx = ctx();
    ctx.pipeline_emitter = Some(emitter);

    assert!(matches!(
        ctx.emit_pipeline_item(0, &FailsSerialize).await,
        Err(StageError::OutputSerialize {
            stage: "pipeline_word_lengths",
            ..
        })
    ));
}

#[tokio::test]
async fn pipeline_bounded_encoder_refuses_oversize_before_allocation() {
    OVERSIZED_ENCODE_CALLS.store(0, Ordering::SeqCst);
    let (emitter, _receiver) =
        pipeline_channel(1, 16, OversizedEncodeProbe::KIND, "pipeline_word_lengths");
    let mut ctx = ctx();
    ctx.pipeline_emitter = Some(emitter);
    let item = OversizedEncodeProbe {
        bytes: vec![7; 4096],
    };

    assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());
    assert_eq!(
        OVERSIZED_ENCODE_CALLS.load(Ordering::SeqCst),
        0,
        "the engine must reject a normal oversized payload before encode_erased allocates"
    );
}

#[tokio::test]
async fn pipeline_bounded_encoder_bypasses_unbounded_custom_hook() {
    CUSTOM_ENCODE_CALLS.store(0, Ordering::SeqCst);
    let item = CustomEncodeBomb { marker: 7 };
    let standard = ErasedArtifact {
        kind: CustomEncodeBomb::KIND.into(),
        schema: CustomEncodeBomb::SCHEMA,
        payload: bincode::serialize(&item).unwrap(),
    };
    let exact = bincode::serialized_size(&standard).unwrap();
    let (emitter, mut receiver) =
        pipeline_channel(1, exact, CustomEncodeBomb::KIND, "pipeline_word_lengths");
    let mut ctx = ctx();
    ctx.pipeline_emitter = Some(emitter);

    assert!(ctx.emit_pipeline_item(0, &item).await.unwrap());
    let emitted = receiver.recv().await.expect("bounded standard envelope");
    assert_eq!(emitted.artifact.payload, standard.payload);
    assert_eq!(
        CUSTOM_ENCODE_CALLS.load(Ordering::SeqCst),
        0,
        "pipeline emission must never invoke an unbounded custom encoder"
    );
}

#[tokio::test]
async fn pipeline_declines_producer_attempt_local_file_handles() {
    let mut ctx = ctx();
    let item = PathyOut {
        content: 9,
        path: ctx.stage_dir.join("chunk.bin"),
    };
    let (emitter, mut receiver) =
        pipeline_channel(1, u64::MAX, PathyOut::KIND, "pipeline_word_lengths");
    ctx.pipeline_emitter = Some(emitter);

    assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());
    assert!(receiver.try_recv().is_err());
}

#[tokio::test]
async fn pipeline_declines_uncertified_composite_with_hidden_local_backing() {
    let mut ctx = ctx();
    let item = CompositePathOut {
        primary: std::path::PathBuf::from("/stable/shared/chunk.bin"),
        secondary: ctx.stage_dir.join("hidden-index.bin"),
    };
    let (emitter, mut receiver) =
        pipeline_channel(1, u64::MAX, CompositePathOut::KIND, "pipeline_word_lengths");
    ctx.pipeline_emitter = Some(emitter);

    assert!(!ctx.emit_pipeline_item(0, &item).await.unwrap());
    assert!(receiver.try_recv().is_err());
}

// ── StageContext constructible for tests ─────────────────────

#[tokio::test]
async fn context_carries_cancel_token_observable_to_stage() {
    let ctx = ctx();
    ctx.cancel.cancel();
    assert!(ctx.cancel.is_cancelled());
}

#[tokio::test]
async fn context_status_tx_can_be_subscribed() {
    let ctx = ctx();
    let mut rx = ctx.status_tx.subscribe();
    ctx.status_tx
        .send(StageEvent::StageBegin {
            node_idx: 0,
            stage_name: "x".into(),
            input_hash: ContentHash::of_bytes(b""),
            input_content_ids: Vec::new(),
        })
        .unwrap();
    let _evt = rx.recv().await.unwrap();
}

// ── FW-1: StageDyn::output_content_hash ──────────────────────

/// Artifact carrying a content byte + a path. content_hash
/// ignores the path (content-addressed); the handle bincode does
/// NOT — so the two hashes diverge, exactly as a real artifact.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PathyOut {
    content: u8,
    path: std::path::PathBuf,
}

/// Composite whose `primary_path` hides another serialized backing. It
/// deliberately keeps the default fail-closed pipeline storage contract.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct CompositePathOut {
    primary: std::path::PathBuf,
    secondary: std::path::PathBuf,
}

impl Artifact for CompositePathOut {
    const KIND: &'static str = "test.composite-pathy";
    const SCHEMA: u32 = 1;
    const PIPELINE_STANDARD_ENCODING: bool = true;

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(self.secondary.as_os_str().as_encoded_bytes())
    }

    fn primary_path(&self) -> &Path {
        &self.primary
    }
}
impl Artifact for PathyOut {
    const KIND: &'static str = "test.pathy";
    const SCHEMA: u32 = 1;
    const PIPELINE_STANDARD_ENCODING: bool = true;

    fn pipeline_storage_is_stable(&self, producer_stage_dir: &Path) -> bool {
        !self.path.starts_with(producer_stage_dir)
    }
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&[self.content])
    }
    fn primary_path(&self) -> &Path {
        &self.path
    }
}

struct MakePathy;
#[async_trait]
impl Stage for MakePathy {
    const NAME: &'static str = "make_pathy";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = PathyOut;
    type Args = ();
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &(),
    ) -> Result<PathyOut, StageError> {
        Ok(PathyOut {
            content: 9,
            path: std::path::PathBuf::from("/x"),
        })
    }
}

#[test]
fn output_content_hash_uses_artifact_content_hash_not_handle() {
    let s: Box<dyn StageDyn> = Box::new(MakePathy);
    let art = PathyOut {
        content: 9,
        path: std::path::PathBuf::from("/some/abs/path"),
    };
    let erased = ErasedArtifact::from_typed(&art).unwrap();
    // The StageDyn hook must return the artifact's OWN content
    // address (path-independent), not a hash of the bincode
    // handle (which embeds the path).
    let via_dyn = s.output_content_hash(&erased).expect("decodes as PathyOut");
    assert_eq!(via_dyn, art.content_hash(), "must be the content_hash()");

    // A different path with the SAME content → same hook output.
    let art2 = PathyOut {
        content: 9,
        path: std::path::PathBuf::from("/totally/other"),
    };
    let erased2 = ErasedArtifact::from_typed(&art2).unwrap();
    assert_eq!(
        s.output_content_hash(&erased2).unwrap(),
        via_dyn,
        "content_hash must be path-independent"
    );
}

#[test]
fn output_content_hash_none_on_kind_mismatch() {
    // A tuple/merge or foreign-kind payload doesn't decode as the
    // stage's Output → None (executor then synthesizes the hash).
    let s: Box<dyn StageDyn> = Box::new(MakePathy);
    let foreign = ErasedArtifact {
        kind: "tuple<2>".into(),
        schema: 1,
        payload: vec![0, 1, 2],
    };
    assert!(s.output_content_hash(&foreign).is_none());
}

// ── FW-2: rebase_output_paths ────────────────────────────────

#[test]
fn rebase_output_paths_repoints_embedded_path() {
    let s: Box<dyn StageDyn> = Box::new(MakePathy);
    let from = std::path::Path::new("/job/stages/.tmp-0-make_pathy-deadbeef");
    let to = std::path::Path::new("/job/stages/0-make_pathy");
    let art = PathyOut {
        content: 3,
        path: from.join("checkpoint/model.pt"),
    };
    let erased = ErasedArtifact::from_typed(&art).unwrap();
    let rebased = s.rebase_output_paths(erased, from, to);
    let back: PathyOut = rebased.into_typed().unwrap();
    assert_eq!(
        back.path,
        to.join("checkpoint/model.pt"),
        "FW-2: a tmp-rooted embedded path must be re-pointed at the promoted final dir"
    );
    // Content byte untouched by the rebase.
    assert_eq!(back.content, 3);
}

#[test]
fn rebase_output_paths_leaves_unrelated_paths_alone() {
    let s: Box<dyn StageDyn> = Box::new(MakePathy);
    let from = std::path::Path::new("/job/stages/.tmp-0-x");
    let to = std::path::Path::new("/job/stages/0-x");
    // A path NOT under `from` (a sibling whose prefix only shares
    // the parent) must NOT be rewritten — guards against the
    // `/a/b` ⊄ `/a/bc` footgun.
    let art = PathyOut {
        content: 1,
        path: std::path::PathBuf::from("/job/stages/.tmp-0-xyz/f"),
    };
    let erased = ErasedArtifact::from_typed(&art).unwrap();
    let rebased = s.rebase_output_paths(erased, from, to);
    let back: PathyOut = rebased.into_typed().unwrap();
    assert_eq!(
        back.path,
        std::path::PathBuf::from("/job/stages/.tmp-0-xyz/f")
    );
}

#[test]
fn rebase_path_strings_exact_and_child_prefix() {
    use serde_json::json;
    // Every path is built with the host separator, because that is the
    // separator `rebase_path_strings` matches on; on Unix these are the
    // same "/a/b"-style literals as before.
    let sep = std::path::MAIN_SEPARATOR;
    let mut v = json!({
        "exact": format!("{sep}a{sep}b"),
        "child": format!("{sep}a{sep}b{sep}c{sep}d.txt"),
        "sibling": format!("{sep}a{sep}bc"),       // must NOT match
        "unrelated": format!("{sep}x{sep}y"),
        "nested": {"p": format!("{sep}a{sep}b{sep}inner")},
        "list": [format!("{sep}a{sep}b{sep}k"), "keep"],
    });
    let from = format!("{sep}a{sep}b");
    let to = format!("{sep}new{sep}root");
    rebase_path_strings(&mut v, &from, &to);
    assert_eq!(v["exact"], json!(to));
    assert_eq!(v["child"], json!(format!("{to}{sep}c{sep}d.txt")));
    assert_eq!(
        v["sibling"],
        json!(format!("{sep}a{sep}bc")),
        "sibling prefix must not match"
    );
    assert_eq!(v["unrelated"], json!(format!("{sep}x{sep}y")));
    assert_eq!(v["nested"]["p"], json!(format!("{to}{sep}inner")));
    assert_eq!(v["list"][0], json!(format!("{to}{sep}k")));
    assert_eq!(v["list"][1], json!("keep"));
}

// ── P2P data-plane: backing discovery + rebase + recompute (C1a) ──────

/// A file-backed toy artifact: carries an absolute `path` whose bytes live
/// on disk (so recompute / backing-discovery have something real to walk).
#[derive(Clone, Debug, Serialize, Deserialize)]
struct FileArt {
    path: std::path::PathBuf,
    content_hash: ContentHash,
}
impl Artifact for FileArt {
    const KIND: &'static str = "test.filed";
    const SCHEMA: u32 = 1;
    fn content_hash(&self) -> ContentHash {
        self.content_hash // self-attested (like DatasetJsonl)
    }
    fn primary_path(&self) -> &Path {
        &self.path
    }
}

/// A stage whose INPUT is the file-backed artifact, so the blanket
/// `StageDyn` P2P methods monomorphize on `S::Input = FileArt`.
struct FileStage;
#[async_trait]
impl Stage for FileStage {
    const NAME: &'static str = "file_stage";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = FileArt;
    type Output = FileArt;
    type Args = EmptyTestArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        input: Self::Input,
        _args: &Self::Args,
    ) -> Result<Self::Output, StageError> {
        Ok(input)
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
struct EmptyTestArgs;

fn write_file(dir: &Path, name: &str, body: &[u8]) -> std::path::PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, body).unwrap();
    p
}

#[test]
fn recompute_content_hash_default_file() {
    let td = tempfile::tempdir().unwrap();
    let p = write_file(td.path(), "data.bin", b"hello bytes");
    let art = FileArt {
        path: p.clone(),
        content_hash: ContentHash([0u8; 32]), // deliberately WRONG self-attest
    };
    // recompute re-walks disk and ignores the (wrong) cached field.
    let got = art.recompute_content_hash().unwrap();
    assert_eq!(got, ContentHash::hash_file(&p).unwrap());
    assert_ne!(
        got,
        art.content_hash(),
        "recompute must not trust the field"
    );
}

#[test]
fn stagedyn_input_backing_under_finds_the_file() {
    let td = tempfile::tempdir().unwrap();
    let root = td.path();
    let p = write_file(root, "in.bin", b"abc");
    let art = ErasedArtifact::from_typed(&FileArt {
        path: p.clone(),
        content_hash: ContentHash::hash_file(&p).unwrap(),
    })
    .unwrap();
    let stage = FileStage;
    let backing = StageDyn::input_backing_under(&stage, &art, root).unwrap();
    assert_eq!(backing, vec![p]);
    // A root that contains nothing of the artifact → empty.
    let other = tempfile::tempdir().unwrap();
    let empty = StageDyn::input_backing_under(&stage, &art, other.path()).unwrap();
    assert!(empty.is_empty(), "path not under `root` is not collected");
}

#[test]
fn stagedyn_rebase_input_paths_repoints_under_new_root() {
    let from = tempfile::tempdir().unwrap();
    let to = tempfile::tempdir().unwrap();
    let p = from.path().join("in.bin");
    let art = ErasedArtifact::from_typed(&FileArt {
        path: p.clone(),
        content_hash: ContentHash([7u8; 32]),
    })
    .unwrap();
    let stage = FileStage;
    let rebased = StageDyn::rebase_input_paths(&stage, art, from.path(), to.path()).unwrap();
    let typed: FileArt = rebased.into_typed().unwrap();
    assert_eq!(
        typed.path,
        to.path().join("in.bin"),
        "path re-rooted under `to`"
    );
}

#[test]
fn stagedyn_recompute_input_hash_walks_disk() {
    let td = tempfile::tempdir().unwrap();
    let p = write_file(td.path(), "in.bin", b"payload");
    let art = ErasedArtifact::from_typed(&FileArt {
        path: p.clone(),
        content_hash: ContentHash([0u8; 32]), // wrong on purpose
    })
    .unwrap();
    let stage = FileStage;
    let got = StageDyn::recompute_input_hash(&stage, &art)
        .unwrap()
        .unwrap();
    assert_eq!(got, ContentHash::hash_file(&p).unwrap());
}
