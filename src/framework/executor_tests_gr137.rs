// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests for generic command nodes and --keep-going (#137, P137):
//! under `FailurePolicy::ContinueIndependent` a failed node stops only the
//! nodes that depend on it, each of which reports `StageUpstreamFailed`, and
//! the plan ends in `PlanError::NodesFailed`; advisory failures, cancellation
//! and admission failures keep their own paths.

// The tests serialize on one std Mutex held across `.await`, as
// executor_tests.rs does; it is never contended by real async work.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostVerdict};
use crate::framework::artifact::Artifact;
use crate::framework::stage::Stage;
use async_trait::async_trait;
use blut_types::admission::{HoldKind, HoldReason};
use blut_types::semantics::StageSemantics;
use serde::{Deserialize, Serialize};
use std::path::Path;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Num(u64);

impl Artifact for Num {
    const KIND: &'static str = "gr137-test.num";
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
#[serde(default)]
struct ToyArgs {
    /// Fail with a stage error.
    fail: bool,
    /// Return `StageError::Cancelled` without being cancelled.
    cancel_self: bool,
    /// Keeps otherwise identical nodes distinct.
    tag: u32,
}

const TOY_FAILURE: &str = "gr137 toy failure";

fn act(args: &ToyArgs) -> Result<(), StageError> {
    if args.fail {
        Err(StageError::BadInput(TOY_FAILURE.into()))
    } else if args.cancel_self {
        Err(StageError::Cancelled)
    } else {
        Ok(())
    }
}

/// A root with effects, like a command node: never pruned by the optimizer.
struct Root;
#[async_trait]
impl Stage for Root {
    const NAME: &'static str = "gr137_root";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    type Input = ();
    type Output = Num;
    type Args = ToyArgs;
    async fn run(&self, _: &StageContext, _: (), args: &ToyArgs) -> Result<Num, StageError> {
        act(args)?;
        Ok(Num(u64::from(args.tag)))
    }
}

struct Step;
#[async_trait]
impl Stage for Step {
    const NAME: &'static str = "gr137_step";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    type Input = Num;
    type Output = Num;
    type Args = ToyArgs;
    async fn run(&self, _: &StageContext, input: Num, args: &ToyArgs) -> Result<Num, StageError> {
        act(args)?;
        Ok(Num(input.0 + 1))
    }
}

struct Join;
#[async_trait]
impl Stage for Join {
    const NAME: &'static str = "gr137_join";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    type Input = (Num, Num);
    type Output = Num;
    type Args = ToyArgs;
    async fn run(
        &self,
        _: &StageContext,
        input: (Num, Num),
        args: &ToyArgs,
    ) -> Result<Num, StageError> {
        act(args)?;
        Ok(Num(input.0.0 + input.1.0))
    }
}

/// An advisory step (ADR 0156).
struct AdvisoryStep;
#[async_trait]
impl Stage for AdvisoryStep {
    const NAME: &'static str = "gr137_advisory";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    const ADVISORY: bool = true;
    type Input = Num;
    type Output = Num;
    type Args = ToyArgs;
    async fn run(&self, _: &StageContext, input: Num, args: &ToyArgs) -> Result<Num, StageError> {
        act(args)?;
        Ok(Num(input.0))
    }
}

/// A root that runs until the plan is cancelled (at most ten seconds).
struct UntilCancelled;
#[async_trait]
impl Stage for UntilCancelled {
    const NAME: &'static str = "gr137_until_cancelled";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    type Input = ();
    type Output = Num;
    type Args = ToyArgs;
    async fn run(&self, ctx: &StageContext, _: (), args: &ToyArgs) -> Result<Num, StageError> {
        tokio::select! {
            _ = ctx.cancel.cancelled() => Err(StageError::Cancelled),
            _ = tokio::time::sleep(std::time::Duration::from_secs(10)) => Ok(Num(u64::from(args.tag))),
        }
    }
}

fn node<S: Stage>(stage: S, args: serde_json::Value) -> (Arc<dyn StageDyn>, serde_json::Value) {
    (Arc::new(stage), args)
}

fn ok(tag: u32) -> serde_json::Value {
    serde_json::json!({ "tag": tag })
}

fn failing(tag: u32) -> serde_json::Value {
    serde_json::json!({ "tag": tag, "fail": true })
}

fn compile(
    nodes: Vec<(Arc<dyn StageDyn>, serde_json::Value)>,
    edges: Vec<(NodeId, NodeId)>,
) -> CompiledPlan {
    CompiledPlan::from_erased_graph("gr137", serde_json::Value::Null, nodes, edges).unwrap()
}

/// Run `plan` keep-going in a fresh job directory; return the result and the
/// status lines.
async fn run_keep_going(
    plan: CompiledPlan,
    configure: impl FnOnce(ExecCtx) -> ExecCtx,
) -> (Result<PlanResult, PlanError>, Vec<serde_json::Value>) {
    let td = tempfile::tempdir().unwrap();
    let job = td.path().join("job-gr137");
    std::fs::create_dir_all(&job).unwrap();
    let ctx = configure(
        ExecCtx::new(job.clone()).with_failure_policy(FailurePolicy::ContinueIndependent),
    );
    let result = execute_plan(plan, ctx).await;
    let body = std::fs::read_to_string(job.join("status.jsonl")).unwrap_or_default();
    let lines = body
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (result, lines)
}

/// The node indices of every status line of `kind`.
fn nodes_with(lines: &[serde_json::Value], kind: &str) -> Vec<u64> {
    let mut out: Vec<u64> = lines
        .iter()
        .filter(|line| line["kind"] == kind)
        .map(|line| line["node_idx"].as_u64().unwrap())
        .collect();
    out.sort_unstable();
    out
}

/// `(node_idx, upstream_idx)` of every `stage_upstream_failed` line.
fn upstream_failed(lines: &[serde_json::Value]) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = lines
        .iter()
        .filter(|line| line["kind"] == "stage_upstream_failed")
        .map(|line| {
            (
                line["node_idx"].as_u64().unwrap(),
                line["upstream_idx"].as_u64().unwrap(),
            )
        })
        .collect();
    out.sort_unstable();
    out
}

fn assert_nodes_failed(result: &Result<PlanResult, PlanError>, failed: &[usize], not_run: usize) {
    match result {
        Err(PlanError::NodesFailed {
            failed: got,
            not_run: got_not_run,
        }) => {
            let idx: Vec<usize> = got.iter().map(|(idx, _)| *idx).collect();
            assert_eq!(idx, failed, "failed nodes");
            assert_eq!(*got_not_run, not_run, "nodes not run");
        }
        other => panic!(
            "expected NodesFailed, got {:?}",
            other.as_ref().map(|_| "Ok")
        ),
    }
}

#[tokio::test]
async fn a_failed_branch_of_a_diamond_stops_only_the_join() {
    let _g = lock();
    // a -> {b, c} -> d; b fails. Topological order is a, b, c, d.
    let plan = compile(
        vec![
            node(Root, ok(0)),
            node(Step, failing(1)),
            node(Step, ok(2)),
            node(Join, ok(3)),
        ],
        vec![(0, 1), (0, 2), (1, 3), (2, 3)],
    );
    let (result, lines) = run_keep_going(plan, |ctx| ctx).await;
    assert_nodes_failed(&result, &[1], 1);
    assert_eq!(nodes_with(&lines, "stage_end"), [0, 2], "a and c ran");
    assert_eq!(nodes_with(&lines, "stage_failed"), [1]);
    assert_eq!(
        upstream_failed(&lines),
        [(3, 1)],
        "d names b as its upstream"
    );
    assert!(
        !nodes_with(&lines, "stage_begin").contains(&3),
        "d never began"
    );
    let err = result.unwrap_err().to_string();
    assert_eq!(err, "1 node(s) failed: 1 gr137_step; 1 not run");
}

#[tokio::test]
async fn an_independent_branch_runs_to_completion() {
    let _g = lock();
    // Two chains: a -> b -> c (b fails) and d -> e. Executor order (FIFO
    // topological): a 0, d 1, b 2, e 3, c 4.
    let plan = compile(
        vec![
            node(Root, ok(0)),
            node(Step, failing(1)),
            node(Step, ok(2)),
            node(Root, ok(3)),
            node(Step, ok(4)),
        ],
        vec![(0, 1), (1, 2), (3, 4)],
    );
    let (result, lines) = run_keep_going(plan, |ctx| ctx).await;
    assert_nodes_failed(&result, &[2], 1);
    assert_eq!(nodes_with(&lines, "stage_end"), [0, 1, 3], "a, d and e ran");
    assert_eq!(upstream_failed(&lines), [(4, 2)], "c names b");
}

#[tokio::test]
async fn every_descendant_of_a_failed_root_is_reported_once() {
    let _g = lock();
    // a (fails) -> {b, c} -> d, plus an unrelated root e.
    let plan = compile(
        vec![
            node(Root, failing(0)),
            node(Step, ok(1)),
            node(Step, ok(2)),
            node(Join, ok(3)),
            node(Root, ok(4)),
        ],
        vec![(0, 1), (0, 2), (1, 3), (2, 3)],
    );
    let (result, lines) = run_keep_going(plan, |ctx| ctx).await;
    // Executor order: a 0, e 1, b 2, c 3, d 4.
    assert_nodes_failed(&result, &[0], 3);
    assert_eq!(nodes_with(&lines, "stage_end"), [1]);
    assert_eq!(upstream_failed(&lines), [(2, 0), (3, 0), (4, 0)]);
}

#[tokio::test]
async fn two_failures_are_both_listed() {
    let _g = lock();
    let plan = compile(
        vec![
            node(Root, failing(0)),
            node(Root, failing(1)),
            node(Root, ok(2)),
        ],
        vec![],
    );
    let (result, lines) = run_keep_going(plan, |ctx| ctx).await;
    assert_nodes_failed(&result, &[0, 1], 0);
    assert_eq!(nodes_with(&lines, "stage_end"), [2]);
    assert!(upstream_failed(&lines).is_empty());
}

#[tokio::test]
async fn an_advisory_failure_still_prunes_silently_and_succeeds() {
    let _g = lock();
    // a -> adv (fails, advisory) -> c; plus an independent root d.
    let plan = compile(
        vec![
            node(Root, ok(0)),
            node(AdvisoryStep, failing(1)),
            node(Step, ok(2)),
            node(Root, ok(3)),
        ],
        vec![(0, 1), (1, 2)],
    );
    let (result, lines) = run_keep_going(plan, |ctx| ctx).await;
    let result = result.expect("an advisory failure does not fail the plan");
    assert_eq!(result.warnings.len(), 1);
    assert_eq!(result.warnings[0].stage, "gr137_advisory");
    assert!(
        upstream_failed(&lines).is_empty(),
        "the advisory path emits nothing for its pruned descendants"
    );
    // Executor order: a 0, d 1, adv 2, c 3.
    assert!(
        !nodes_with(&lines, "stage_begin").contains(&3),
        "c is pruned"
    );
}

#[tokio::test]
async fn a_stage_that_reports_cancelled_still_fails_fast() {
    let _g = lock();
    // b returns Cancelled on its own; the slow independent root a must be
    // cancelled rather than kept running.
    let plan = compile(
        vec![
            node(UntilCancelled, ok(0)),
            node(Root, serde_json::json!({ "tag": 1, "cancel_self": true })),
        ],
        vec![],
    );
    let started = std::time::Instant::now();
    let (result, _lines) = run_keep_going(plan, |ctx| ctx).await;
    assert!(
        started.elapsed() < std::time::Duration::from_secs(8),
        "the sibling was cancelled, not waited for"
    );
    match result {
        Err(PlanError::StageFailed { source, .. }) => {
            assert!(matches!(source, StageError::Cancelled), "{source}")
        }
        Err(PlanError::Cancelled) => {}
        Err(other) => panic!("expected a cancellation, got {other}"),
        Ok(_) => panic!("expected a cancellation, got Ok"),
    }
}

/// A host layer that never admits.
#[derive(Debug)]
struct NeverAdmit;

impl HostAdmission for NeverAdmit {
    fn name(&self) -> &str {
        "never"
    }
    fn try_admit(&self, _q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        HostVerdict::Hold(vec![HoldReason::new("gr137-test", HoldKind::Capacity)])
    }
}

#[tokio::test]
async fn a_node_not_admitted_still_fails_the_plan_fast() {
    let _g = lock();
    let plan = compile(vec![node(Root, ok(0)), node(Root, ok(1))], vec![]);
    let (result, _lines) = run_keep_going(plan, |ctx| {
        ctx.with_host_admission(Some(Arc::new(NeverAdmit) as Arc<dyn HostAdmission>))
            .with_admission_wait(Some(std::time::Duration::ZERO))
    })
    .await;
    assert!(
        matches!(result, Err(PlanError::NotAdmitted { .. })),
        "{:?}",
        result.as_ref().err().map(ToString::to_string)
    );
}

#[tokio::test]
async fn keep_going_forces_the_parallel_executor() {
    let _g = lock();
    let plan = compile(vec![node(Root, ok(0))], vec![]);
    let ctx = ExecCtx::new(PathBuf::from("/nonexistent-gr137"));
    assert!(!plan_requires_parallel(&plan, &ctx));
    let ctx = ctx.with_failure_policy(FailurePolicy::ContinueIndependent);
    assert!(plan_requires_parallel(&plan, &ctx));
}
