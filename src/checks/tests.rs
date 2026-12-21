// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Tests of the checks cookbook.

use super::*;
use crate::framework::error_domain::FailureSummary;

/// Write `n` JSONL rows to a temp file and return the artifact.
fn write_jsonl(dir: &Path, n: u64) -> JsonlArtifact {
    let path = dir.join("data.jsonl");
    let mut body = String::new();
    for i in 0..n {
        body.push_str(&format!("{{\"i\":{i}}}\n"));
    }
    std::fs::write(&path, &body).unwrap();
    let content_hash = ContentHash::hash_file(&path).unwrap();
    JsonlArtifact { path, content_hash }
}

fn test_ctx(dir: &Path) -> StageContext {
    StageContext::for_test(dir.to_path_buf(), dir.to_path_buf())
}

/// The block-severity min_rows breach fails the node with the right
/// `checks`-domain failure — so the executor skips the downstream.
#[tokio::test]
async fn check_jsonl_below_min_blocks_fail_closed() {
    let tmp = tempfile::tempdir().unwrap();
    let art = write_jsonl(tmp.path(), 900);
    let ctx = test_ctx(tmp.path());
    let args = CheckJsonlArgs {
        min_rows: Some(1000),
        max_rows: None,
        on_breach: OnBreach::Block,
    };
    let err = CheckJsonl.run(&ctx, art, &args).await.unwrap_err();
    let StageError::Backend(anyhow_err) = &err else {
        panic!("expected Backend failure, got {err:?}");
    };
    let f = StageFailure::try_extract(anyhow_err).expect("checks StageFailure in the chain");
    assert_eq!(f.domain, "checks");
    assert_eq!(f.code, "DATA_QUALITY_MIN_ROWS");
    assert_eq!(f.severity, Severity::Major);
}

/// The passing run returns the input BYTE-IDENTICAL — same path + hash, so a
/// downstream node's cache key is unchanged.
#[tokio::test]
async fn check_jsonl_at_min_passes_through_byte_identical() {
    let tmp = tempfile::tempdir().unwrap();
    let art = write_jsonl(tmp.path(), 1000);
    let (in_path, in_hash) = (art.path.clone(), art.content_hash);
    let ctx = test_ctx(tmp.path());
    let args = CheckJsonlArgs {
        min_rows: Some(1000),
        max_rows: None,
        on_breach: OnBreach::Block,
    };
    let out = CheckJsonl.run(&ctx, art, &args).await.unwrap();
    assert_eq!(out.path, in_path, "passthrough keeps the path");
    assert_eq!(
        out.content_hash, in_hash,
        "passthrough keeps the content hash"
    );
}

/// A warn-severity breach records a lineage breach event AND passes through
/// (the DAG continues).
#[tokio::test]
async fn check_jsonl_warn_passes_through_and_records_lineage() {
    let tmp = tempfile::tempdir().unwrap();
    let art = write_jsonl(tmp.path(), 3);
    let (in_hash, ctx) = (art.content_hash, test_ctx(tmp.path()));
    let mut rx = ctx.status_tx.subscribe();
    let args = CheckJsonlArgs {
        min_rows: Some(1000),
        max_rows: None,
        on_breach: OnBreach::Warn,
    };
    let out = CheckJsonl.run(&ctx, art, &args).await.unwrap();
    assert_eq!(out.content_hash, in_hash, "warn still passes through");
    let ev = rx.try_recv().expect("a breach event was emitted");
    match ev {
        StageEvent::StageStep { update, .. } => {
            assert_eq!(update["checks_breach"]["severity"], "warn");
            assert_eq!(update["checks_breach"]["code"], "DATA_QUALITY_MIN_ROWS");
        }
        other => panic!("expected StageStep breach, got {other:?}"),
    }
}

/// A satisfied assertion passes through; a violated one fail-closes with an
/// `ASSERT_FAILED` failure.
#[tokio::test]
async fn assert_predicate_gates_the_pipeline() {
    let tmp = tempfile::tempdir().unwrap();
    let art = write_jsonl(tmp.path(), 5);
    let ctx = test_ctx(tmp.path());

    // 0.86 >= 0.85 holds → passthrough.
    let ok_args = AssertArgs {
        actual: 0.86,
        op: CmpOp::Ge,
        expected: 0.85,
        tolerance: 0.0,
        on_breach: OnBreach::Block,
    };
    assert!(Assert.run(&ctx, art.clone(), &ok_args).await.is_ok());

    // 0.80 >= 0.85 fails → block.
    let bad_args = AssertArgs {
        actual: 0.80,
        expected: 0.85,
        ..ok_args.clone()
    };
    let err = Assert.run(&ctx, art, &bad_args).await.unwrap_err();
    let StageError::Backend(a) = &err else {
        panic!("expected Backend");
    };
    let summary = FailureSummary::from(StageFailure::try_extract(a).unwrap());
    assert_eq!(summary.code, "ASSERT_FAILED");
    assert_eq!(summary.domain, "checks");
}

/// The error domain publishes its data-quality codes for `blut catalog errors`.
#[test]
fn checks_error_domain_lists_codes() {
    let mut reg = Catalog::new();
    register(&mut reg);
    let codes: Vec<_> = reg.all_error_domains().flat_map(|d| d.codes).collect();
    assert!(codes.iter().any(|(c, _)| *c == "DATA_QUALITY_MIN_ROWS"));
    assert!(codes.iter().any(|(c, _)| *c == "ASSERT_FAILED"));
}

// ── end-to-end: the `checks-demo` DAG through the real executor ─────
//
// gen(rows) → check_jsonl(min_rows=1000) → sink. Proves the fail-closed
// contract THROUGH the executor: a block breach skips the downstream sink;
// a pass runs it; a warn continues. This is the ADR 0091 gate's `blut run
// checks-demo` behaviour — run in-crate because the executor/plan
// constructors are `pub(crate)` and the engine ships no binary of its own.

use async_trait::async_trait;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct DemoGenArgs {
    rows: u64,
    /// 1-based row written as `{"i":"oops"}` (a string where the schema
    /// demo wants an integer). `None` = every row is `{"i":<n>}`.
    #[serde(default)]
    corrupt_row: Option<u64>,
}

/// Demo source: write `rows` JSONL lines and hand on a `JsonlArtifact`.
struct DemoGen;
#[async_trait]
impl Stage for DemoGen {
    const NAME: &'static str = "checks_demo_gen";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = JsonlArtifact;
    type Args = DemoGenArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _input: (),
        args: &DemoGenArgs,
    ) -> Result<JsonlArtifact, StageError> {
        std::fs::create_dir_all(&ctx.stage_dir).ok();
        let path = ctx.stage_dir.join("data.jsonl");
        let mut body = String::new();
        for i in 0..args.rows {
            if args.corrupt_row == Some(i + 1) {
                body.push_str("{\"i\":\"oops\"}\n");
            } else {
                body.push_str(&format!("{{\"i\":{i}}}\n"));
            }
        }
        std::fs::write(&path, &body)
            .map_err(|e| StageError::Backend(anyhow::anyhow!("demo gen write: {e}")))?;
        let content_hash = ContentHash::hash_file(&path)
            .map_err(|e| StageError::Backend(anyhow::anyhow!("demo gen hash: {e}")))?;
        Ok(JsonlArtifact { path, content_hash })
    }
}

/// Demo sink: bump a PER-RUN counter (its execution is the downstream we must
/// prove is skipped on a block breach). Each run owns its own `Arc<AtomicUsize>`
/// so the tests need no shared static or lock — they run concurrently.
struct DemoSink(Arc<AtomicUsize>);
#[async_trait]
impl Stage for DemoSink {
    const NAME: &'static str = "checks_demo_sink";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = JsonlArtifact;
    type Output = ();
    type Args = ();
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: JsonlArtifact,
        _args: &(),
    ) -> Result<(), StageError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

/// Build + run the demo DAG at `rows` with breach policy `on_breach`; return
/// the executor result, the captured `StageEvent`s, and how many times the
/// downstream sink ran (0 ⇒ skipped).
async fn run_demo(
    rows: u64,
    on_breach: OnBreach,
) -> (
    Result<crate::framework::executor::PlanResult, crate::framework::error::PlanError>,
    Vec<StageEvent>,
    usize,
) {
    let mut check_args = serde_json::json!({ "min_rows": 1000 });
    check_args["on_breach"] = serde_json::to_value(on_breach).unwrap();
    run_demo_with(serde_json::json!({ "rows": rows }), check_args).await
}

/// The stage a plan's `check_jsonl` gets: the cookbook's own registration.
fn registered_check_jsonl() -> Arc<dyn crate::framework::stage::StageDyn> {
    let (_, ctor) = ChecksCookbook
        .stages_erased()
        .iter()
        .find(|(name, _)| *name == CHECK_JSONL)
        .expect("the checks cookbook registers check_jsonl");
    ctor()
}

/// The demo DAG with explicit `gen` and `check_jsonl` args.
async fn run_demo_with(
    gen_args: serde_json::Value,
    check_args: serde_json::Value,
) -> (
    Result<crate::framework::executor::PlanResult, crate::framework::error::PlanError>,
    Vec<StageEvent>,
    usize,
) {
    use crate::framework::executor::{ExecCtx, SequentialExecutor};
    use crate::framework::plan::CompiledPlan;
    use crate::framework::stage::StageDyn;

    let td = tempfile::tempdir().unwrap();
    let sink_ran = Arc::new(AtomicUsize::new(0));
    let nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)> = vec![
        (Arc::new(DemoGen), gen_args),
        (registered_check_jsonl(), check_args),
        (
            Arc::new(DemoSink(sink_ran.clone())),
            serde_json::Value::Null,
        ),
    ];
    let plan = CompiledPlan::from_erased_graph(
        "checks-demo",
        serde_json::json!({}),
        nodes,
        vec![(0, 1), (1, 2)],
    )
    .expect("demo plan compiles (kinds line up)");
    let ctx = ExecCtx::new(td.path().to_path_buf());
    let mut rx = ctx.status.subscribe();
    let res = SequentialExecutor::execute(plan, ctx).await;
    let mut events = Vec::new();
    while let Ok(ev) = rx.try_recv() {
        events.push(ev);
    }
    (res, events, sink_ran.load(Ordering::SeqCst))
}

/// rows=900 < min_rows=1000, on_breach=block: the run FAILS and the
/// downstream sink NEVER runs (fail-closed), and the report shows the
/// DataQuality block breach.
#[tokio::test]
async fn checks_demo_block_skips_downstream() {
    let (res, events, sink_ran) = run_demo(900, OnBreach::Block).await;
    assert!(res.is_err(), "a block breach must fail the run");
    assert_eq!(sink_ran, 0, "downstream sink must be skipped (fail-closed)");
    let breaches = scan_breaches(events);
    assert!(
        breaches
            .iter()
            .any(|b| b.disposition == "block" && b.category() == "DataQuality"),
        "the report must show the blocked DataQuality breach: {breaches:?}"
    );
    assert!(render_report(&breaches).contains("DataQuality"));
}

/// rows=1000 >= min_rows: the run SUCCEEDS and the downstream sink runs.
#[tokio::test]
async fn checks_demo_pass_runs_downstream() {
    let (res, _events, sink_ran) = run_demo(1000, OnBreach::Block).await;
    assert!(
        res.is_ok(),
        "a passing check must not fail the run: {res:?}"
    );
    assert_eq!(sink_ran, 1, "downstream sink runs when the check passes");
}

/// rows=900 with on_breach=warn: the DAG CONTINUES (sink runs) and the
/// advisory DataQuality breach is on the record.
#[tokio::test]
async fn checks_demo_warn_continues_and_records() {
    let (res, events, sink_ran) = run_demo(900, OnBreach::Warn).await;
    assert!(res.is_ok(), "a warn breach must NOT fail the run: {res:?}");
    assert_eq!(sink_ran, 1, "downstream sink runs under a warn breach");
    let breaches = scan_breaches(events);
    assert!(
        breaches
            .iter()
            .any(|b| b.disposition == "warn" && b.category() == "DataQuality"),
        "the report must show the advisory DataQuality breach: {breaches:?}"
    );
}

/// `gen → check_jsonl(schema) → sink` with row 500 of 1000 written as
/// `{"i":"oops"}`: under `block` the run fails with a
/// `DATA_QUALITY_SCHEMA` breach naming that line and field, and the sink
/// never runs.
#[tokio::test]
async fn checks_demo_schema_block_skips_downstream() {
    let (res, events, sink_ran) = run_demo_with(
        serde_json::json!({ "rows": 1000, "corrupt_row": 500 }),
        serde_json::json!({ "min_rows": 1000, "schema": { "i": "integer" } }),
    )
    .await;
    assert!(
        res.is_err(),
        "a schema breach under block must fail the run"
    );
    assert_eq!(sink_ran, 0, "downstream sink must be skipped (fail-closed)");
    let breaches = scan_breaches(events);
    let b = breaches
        .iter()
        .find(|b| b.disposition == "block")
        .unwrap_or_else(|| panic!("no block breach recorded: {breaches:?}"));
    assert_eq!(b.code, "DATA_QUALITY_SCHEMA");
    assert_eq!(b.category(), "DataQuality");
    assert!(
        b.detail
            .contains("line 500 field \"i\": expected integer, got string"),
        "the breach names the line and field: {}",
        b.detail
    );
    assert!(
        !b.detail.contains("oops"),
        "row contents never reach a breach"
    );
    let report = render_report(&breaches);
    assert!(
        report.contains("[DataQuality] BLOCK @check_jsonl"),
        "{report}"
    );
    assert!(report.contains("DATA_QUALITY_SCHEMA"), "{report}");
}

/// The same DAG over clean rows passes the schema and the sink runs.
#[tokio::test]
async fn checks_demo_schema_pass_runs_downstream() {
    let (res, events, sink_ran) = run_demo_with(
        serde_json::json!({ "rows": 1000 }),
        serde_json::json!({
            "min_rows": 1000,
            "required_fields": ["i"],
            "schema": { "i": "integer" },
        }),
    )
    .await;
    assert!(
        res.is_ok(),
        "a passing schema must not fail the run: {res:?}"
    );
    assert_eq!(sink_ran, 1, "downstream sink runs when the check passes");
    assert!(scan_breaches(events).is_empty());
}

/// Under `warn` the schema breach is recorded and the sink still runs.
#[tokio::test]
async fn checks_demo_schema_warn_continues_and_records() {
    let (res, events, sink_ran) = run_demo_with(
        serde_json::json!({ "rows": 1000, "corrupt_row": 7 }),
        serde_json::json!({ "schema": { "i": "integer" }, "on_breach": "warn" }),
    )
    .await;
    assert!(res.is_ok(), "a warn breach must NOT fail the run: {res:?}");
    assert_eq!(sink_ran, 1, "downstream sink runs under a warn breach");
    let breaches = scan_breaches(events);
    assert!(
        breaches.iter().any(|b| b.disposition == "warn"
            && b.code == "DATA_QUALITY_SCHEMA"
            && b.detail.contains("line 7 field \"i\"")),
        "the advisory schema breach is on the record: {breaches:?}"
    );
}
