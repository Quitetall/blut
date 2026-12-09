// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The failure policy through the public API (#137, keep-going).
//!
//! Plan: `a -> b` where `b` fails, `c` independent, and `d` after `b`. The
//! executor numbers nodes in FIFO topological order (roots in index order),
//! so the node indices are a 0, c 1, b 2, d 3.
//!
//! - `ContinueIndependent`: `c` runs, `d` reports one `stage_upstream_failed`
//!   naming `b`, and the plan ends in `NodesFailed` listing `b` with one node
//!   not run; the same with pure stages and no optimizer.
//! - `FailFast` (the default) is unchanged: `b`'s `StageFailed` ends the
//!   plan, and `a` and `b` show the lifecycle of the G0 chain golden.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::{PlanError, StageError};
use blut::framework::executor::{ExecCtx, FailurePolicy, PlanResult, execute_plan};
use blut::framework::plan::CompiledPlan;
use blut::framework::plan_spec::PlanSpec;
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use blut_types::semantics::StageSemantics;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// The G0 chain golden (`a -> b`, `b` fails); the fail-fast run must show
/// the same lifecycle for `a` and `b`.
const CHAIN_FAILURE_GOLDEN: &str = include_str!("goldens/event_stream_chain_failure.txt");

/// One test at a time: every test mutates the process environment.
static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const FAILURE_MESSAGE: &str = "failure-policy toy failure";

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
struct ToyArgs {
    fail: bool,
    tag: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Num(u64);

impl Artifact for Num {
    const KIND: &'static str = "failure-policy.num";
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

fn act(args: &ToyArgs) -> Result<(), StageError> {
    if args.fail {
        Err(StageError::BadInput(FAILURE_MESSAGE.into()))
    } else {
        Ok(())
    }
}

/// A root. `PURE = false` gives it command semantics, so the default
/// optimizer keeps it even when nothing consumes it.
struct Source<const PURE: bool>;

#[async_trait]
impl<const PURE: bool> Stage for Source<PURE> {
    const NAME: &'static str = if PURE { "fp_pure_source" } else { "fp_source" };
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = PURE;
    const SEMANTICS: Option<StageSemantics> = if PURE {
        None
    } else {
        Some(StageSemantics::COMMAND_DEFAULT)
    };
    type Input = ();
    type Output = Num;
    type Args = ToyArgs;

    async fn run(&self, _: &StageContext, _: (), args: &ToyArgs) -> Result<Num, StageError> {
        act(args)?;
        Ok(Num(1))
    }
}

/// A one-input step.
struct Step<const PURE: bool>;

#[async_trait]
impl<const PURE: bool> Stage for Step<PURE> {
    const NAME: &'static str = if PURE { "fp_pure_step" } else { "fp_step" };
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = PURE;
    const SEMANTICS: Option<StageSemantics> = if PURE {
        None
    } else {
        Some(StageSemantics::COMMAND_DEFAULT)
    };
    type Input = Num;
    type Output = Num;
    type Args = ToyArgs;

    async fn run(&self, _: &StageContext, input: Num, args: &ToyArgs) -> Result<Num, StageError> {
        act(args)?;
        Ok(Num(input.0 + 1))
    }
}

struct FailurePolicyCookbook;

impl Cookbook for FailurePolicyCookbook {
    fn name(&self) -> &'static str {
        "failure-policy"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("fp_source", || Arc::new(Source::<false>)),
            ("fp_step", || Arc::new(Step::<false>)),
            ("fp_pure_source", || Arc::new(Source::<true>)),
            ("fp_pure_step", || Arc::new(Step::<true>)),
        ];
        STAGES
    }
}

/// `a -> b` (`b` fails), `c`, and `b -> d`, from stages named with `prefix`.
fn plan(prefix: &str) -> CompiledPlan {
    let mut registry = Registry::new();
    registry.register(Box::new(FailurePolicyCookbook));
    let spec: PlanSpec = serde_json::from_value(json!({
        "name": "failure-policy",
        "nodes": [
            {"stage": format!("{prefix}source"), "args": {"tag": "a"}},
            {"stage": format!("{prefix}step"), "args": {"tag": "b", "fail": true}},
            {"stage": format!("{prefix}source"), "args": {"tag": "c"}},
            {"stage": format!("{prefix}step"), "args": {"tag": "d"}}
        ],
        "edges": [[0, 1], [1, 3]]
    }))
    .expect("the PlanSpec parses");
    spec.compile(&registry).expect("the PlanSpec compiles")
}

/// Executor indices (see the module docs).
const A: u64 = 0;
const C: u64 = 1;
const B: u64 = 2;
const D: u64 = 3;

/// Point every host-state location at `root` so no real configuration or
/// state is read. The caller holds [`ENV_LOCK`].
fn hermetic_env(root: &Path) {
    for name in ["BLUT_EXECUTOR", "BLUT_KILL_ON_NAN"] {
        assert!(
            std::env::var_os(name).is_none(),
            "unset {name}: these tests run under the default executor mode"
        );
    }
    let dirs: &[(&str, &str)] = &[
        ("HOME", "home"),
        ("XDG_CONFIG_HOME", "xdg-config"),
        ("XDG_DATA_HOME", "xdg-data"),
        ("XDG_STATE_HOME", "xdg-state"),
        ("XDG_CACHE_HOME", "xdg-cache"),
        ("XDG_RUNTIME_DIR", "xdg-runtime"),
        ("BLUT_ADMISSION_DIR", "admission"),
        ("LAMU_TRAIN_JOBS_DIR", "lamu-jobs"),
        ("LAMU_TRAIN_DATA_DIR", "lamu-data"),
    ];
    for (name, sub) in dirs {
        let path = root.join(sub);
        std::fs::create_dir_all(&path).expect("create hermetic dir");
        // SAFETY: every test in this binary holds ENV_LOCK for its whole
        // duration, so no other test thread reads the environment meanwhile.
        unsafe { std::env::set_var(name, &path) };
    }
    // SAFETY: as above.
    unsafe { std::env::set_var("BLUT_BROKER_CONFIG", root.join("no-broker.toml")) };
}

struct Run {
    result: Result<PlanResult, PlanError>,
    /// node_idx -> every status kind, in order.
    kinds: BTreeMap<u64, Vec<String>>,
    /// `(node_idx, upstream_idx)` of every `stage_upstream_failed`.
    upstream_failed: Vec<(u64, u64)>,
}

async fn run(plan: CompiledPlan, configure: impl FnOnce(ExecCtx) -> ExecCtx) -> Run {
    let root = tempfile::tempdir().expect("tempdir");
    hermetic_env(root.path());
    let job = root.path().join("job-failure-policy");
    std::fs::create_dir_all(&job).expect("job dir");
    let result = execute_plan(plan, configure(ExecCtx::new(job.clone()))).await;
    let body = std::fs::read_to_string(job.join("status.jsonl")).expect("status.jsonl");
    let mut kinds: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    let mut upstream_failed = Vec::new();
    for line in body.lines().filter(|line| !line.trim().is_empty()) {
        let event: serde_json::Value = serde_json::from_str(line).expect("status line is JSON");
        let Some(idx) = event["node_idx"].as_u64() else {
            continue;
        };
        let kind = event["kind"].as_str().expect("kind").to_string();
        if kind == "stage_upstream_failed" {
            upstream_failed.push((idx, event["upstream_idx"].as_u64().expect("upstream_idx")));
        }
        kinds.entry(idx).or_default().push(kind);
    }
    Run {
        result,
        kinds,
        upstream_failed,
    }
}

fn has(run: &Run, node: u64, kind: &str) -> bool {
    run.kinds
        .get(&node)
        .is_some_and(|kinds| kinds.iter().any(|k| k == kind))
}

fn assert_keep_going(run: &Run, step: &str) {
    match &run.result {
        Err(PlanError::NodesFailed { failed, not_run }) => {
            assert_eq!(failed, &[(B as usize, step.to_string())], "b failed");
            assert_eq!(*not_run, 1, "d did not run");
        }
        Err(other) => panic!("expected NodesFailed, got {other}"),
        Ok(_) => panic!("expected NodesFailed, got Ok"),
    }
    assert!(has(run, A, "stage_end"), "a ran: {:?}", run.kinds);
    assert!(has(run, C, "stage_end"), "c ran: {:?}", run.kinds);
    assert!(has(run, B, "stage_failed"), "b failed: {:?}", run.kinds);
    assert_eq!(run.upstream_failed, [(D, B)], "one event names b for d");
    assert!(
        !has(run, D, "stage_begin"),
        "d never began: {:?}",
        run.kinds
    );
}

#[tokio::test]
async fn keep_going_runs_the_independent_node_and_reports_the_dependant() {
    let _guard = ENV_LOCK.lock().await;
    let run = run(plan("fp_"), |ctx| {
        ctx.with_failure_policy(FailurePolicy::ContinueIndependent)
    })
    .await;
    assert_keep_going(&run, "fp_step");
}

#[tokio::test]
async fn keep_going_with_pure_stages_and_no_optimizer_matches() {
    let _guard = ENV_LOCK.lock().await;
    let run = run(plan("fp_pure_"), |mut ctx| {
        ctx.dag_optimizer = None;
        ctx.with_failure_policy(FailurePolicy::ContinueIndependent)
    })
    .await;
    assert_keep_going(&run, "fp_pure_step");
}

/// The kinds the G0 projection keeps.
const KEPT_KINDS: &[&str] = &[
    "stage_begin",
    "stage_end",
    "stage_skipped",
    "stage_failed",
    "stage_pruned",
];

fn projected(run: &Run, node: u64) -> String {
    run.kinds
        .get(&node)
        .map(|kinds| {
            kinds
                .iter()
                .filter(|k| KEPT_KINDS.contains(&k.as_str()))
                .cloned()
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_default()
}

/// The kinds of node `node` in the G0 chain golden.
fn golden_line(node: u64) -> String {
    let prefix = format!("node {node}:");
    CHAIN_FAILURE_GOLDEN
        .lines()
        .find_map(|line| line.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("the chain golden has no {prefix}"))
        .trim()
        .to_string()
}

#[tokio::test]
async fn fail_fast_is_unchanged() {
    let _guard = ENV_LOCK.lock().await;
    let run = run(plan("fp_"), |ctx| ctx).await;
    match &run.result {
        Err(PlanError::StageFailed { idx, stage, source }) => {
            assert_eq!(u64::from(*idx), B);
            assert_eq!(stage, "fp_step");
            assert!(source.to_string().contains(FAILURE_MESSAGE), "{source}");
        }
        Err(other) => panic!("expected StageFailed, got {other}"),
        Ok(_) => panic!("expected StageFailed, got Ok"),
    }
    assert_eq!(projected(&run, A), golden_line(0), "a: {:?}", run.kinds);
    assert_eq!(projected(&run, B), golden_line(1), "b: {:?}", run.kinds);
    assert!(
        run.upstream_failed.is_empty(),
        "fail-fast emits no upstream failures"
    );
    assert!(!has(&run, D, "stage_begin"));
}
