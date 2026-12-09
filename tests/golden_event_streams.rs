// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! G0 lifecycle goldens (blut#146): the per-node lifecycle sequence the
//! executor persists to `status.jsonl`, recorded from unmodified behaviour so
//! that later work can prove it left the default path unchanged.
//!
//! Each status line is projected to `node_idx -> [kind, ...]`, keeping only
//! `stage_begin`, `stage_end`, `stage_skipped`, `stage_failed` and
//! `stage_pruned`. Everything else is dropped by construction: `stage_blocked`
//! depends on the runner's core count, and events added later must not
//! disturb the goldens. Sibling interleaving, timestamps, hosts, hashes and
//! keys are dropped as well. The goldens live in `tests/goldens/`; there is no
//! bless switch, and a mismatch prints the actual text.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cache::CacheHandle;
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::StageError;
use blut::framework::executor::{ExecCtx, execute_plan};
use blut::framework::plan::CompiledPlan;
use blut::framework::plan_spec::PlanSpec;
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;

const CHAIN_FAILURE_GOLDEN: &str = include_str!("goldens/event_stream_chain_failure.txt");
const DIAMOND_CACHED_GOLDEN: &str = include_str!("goldens/event_stream_diamond_cached.txt");

/// The lifecycle kinds the projection keeps. Any other kind is ignored.
const KEPT_KINDS: &[&str] = &[
    "stage_begin",
    "stage_end",
    "stage_skipped",
    "stage_failed",
    "stage_pruned",
];

/// Variables that change the executor mode (`BLUT_EXECUTOR`) or install a
/// control policy that forces the parallel executor (`BLUT_KILL_ON_NAN`).
const MODE_VARS: &[&str] = &["BLUT_EXECUTOR", "BLUT_KILL_ON_NAN"];

/// One lock for this test binary: both tests mutate the process environment
/// and hold the lock across their awaits.
static ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

const FAILURE_MESSAGE: &str = "golden toy failure requested";

#[derive(Clone, Debug, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
struct ToyArgs {
    /// Fail the stage instead of producing output.
    fail: bool,
    /// Distinguishes sibling invocations so they do not share a cache key.
    tag: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Num(u64);

impl Artifact for Num {
    const KIND: &'static str = "golden-event-streams.num";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;

    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.0.to_le_bytes())
    }

    fn primary_path(&self) -> &Path {
        Path::new("")
    }
}

fn refuse_if_asked(args: &ToyArgs) -> Result<(), StageError> {
    if args.fail {
        Err(StageError::BadInput(FAILURE_MESSAGE.into()))
    } else {
        Ok(())
    }
}

/// Graph root: produces a fixed number.
struct SourceStage;

#[async_trait]
impl Stage for SourceStage {
    const NAME: &'static str = "golden_source";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Num;
    type Args = ToyArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        args: &ToyArgs,
    ) -> Result<Num, StageError> {
        refuse_if_asked(args)?;
        Ok(Num(1))
    }
}

/// One-input step: adds one.
struct StepStage;

#[async_trait]
impl Stage for StepStage {
    const NAME: &'static str = "golden_step";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = Num;
    type Output = Num;
    type Args = ToyArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: Num,
        args: &ToyArgs,
    ) -> Result<Num, StageError> {
        refuse_if_asked(args)?;
        Ok(Num(input.0 + 1))
    }
}

/// Two-input merge: sums its predecessors.
struct JoinStage;

#[async_trait]
impl Stage for JoinStage {
    const NAME: &'static str = "golden_join";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = (Num, Num);
    type Output = Num;
    type Args = ToyArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        input: (Num, Num),
        args: &ToyArgs,
    ) -> Result<Num, StageError> {
        refuse_if_asked(args)?;
        Ok(Num(input.0.0 + input.1.0))
    }
}

struct GoldenCookbook;

impl Cookbook for GoldenCookbook {
    fn name(&self) -> &'static str {
        "golden-event-streams"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("golden_source", || Arc::new(SourceStage)),
            ("golden_step", || Arc::new(StepStage)),
            ("golden_join", || Arc::new(JoinStage)),
        ];
        STAGES
    }
}

fn compile(spec: serde_json::Value) -> CompiledPlan {
    let mut registry = Registry::new();
    registry.register(Box::new(GoldenCookbook));
    let spec: PlanSpec = serde_json::from_value(spec).expect("golden PlanSpec parses");
    spec.compile(&registry).expect("golden PlanSpec compiles")
}

/// Chain `a -> b`, where `b` fails.
fn chain_failure_plan() -> CompiledPlan {
    compile(json!({
        "name": "golden-chain-failure",
        "nodes": [
            {"stage": "golden_source", "args": {}},
            {"stage": "golden_step", "args": {"fail": true}}
        ],
        "edges": [[0, 1]]
    }))
}

/// Diamond `a -> {b, c} -> d`, all succeeding. `b` and `c` carry different
/// tags so they are distinct invocations.
fn diamond_plan() -> CompiledPlan {
    compile(json!({
        "name": "golden-diamond",
        "nodes": [
            {"stage": "golden_source", "args": {}},
            {"stage": "golden_step", "args": {"tag": "b"}},
            {"stage": "golden_step", "args": {"tag": "c"}},
            {"stage": "golden_join", "args": {}}
        ],
        "edges": [[0, 1], [0, 2], [1, 3], [2, 3]]
    }))
}

/// Refuse to run under an environment that changes the executor mode, then
/// point every host-state location at `root` so no real configuration or
/// state is read. The caller holds [`ENV_LOCK`].
fn hermetic_env(root: &Path) {
    let set: Vec<&str> = MODE_VARS
        .iter()
        .copied()
        .filter(|name| std::env::var_os(name).is_some())
        .collect();
    assert!(
        set.is_empty(),
        "the lifecycle goldens are recorded under the default executor mode; unset {} \
         (BLUT_EXECUTOR and BLUT_KILL_ON_NAN must both be unset)",
        set.join(" and ")
    );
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
    // A broker config path that does not exist: no broker is wanted.
    // SAFETY: as above.
    unsafe { std::env::set_var("BLUT_BROKER_CONFIG", root.join("no-broker.toml")) };
}

/// Project `<job>/status.jsonl` to the per-node kind sequence.
fn project(job: &Path) -> String {
    let path = job.join("status.jsonl");
    let body = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut per_node: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for (lineno, line) in body.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line)
            .unwrap_or_else(|error| panic!("status.jsonl line {} is JSON: {error}", lineno + 1));
        let Some(kind) = value.get("kind").and_then(serde_json::Value::as_str) else {
            continue;
        };
        if !KEPT_KINDS.contains(&kind) {
            continue;
        }
        let node = value
            .get("node_idx")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or_else(|| panic!("a {kind} line carries node_idx: {line}"));
        per_node.entry(node).or_default().push(kind.to_string());
    }
    let mut out = String::new();
    for (node, kinds) in per_node {
        writeln!(out, "node {node}: {}", kinds.join(" ")).expect("write to String");
    }
    out
}

fn assert_golden(name: &str, golden: &str, actual: &str) {
    let golden = golden.replace("\r\n", "\n");
    assert!(
        golden == actual,
        "golden {name} differs from current behaviour; fix the change, or update \
         tests/goldens/{name} only if the change is intended.\n--- golden ---\n{golden}\
         --- actual ---\n{actual}--- end ---"
    );
}

fn job_dir(root: &Path, name: &str) -> PathBuf {
    let job = root.join(name);
    std::fs::create_dir_all(&job).expect("create job dir");
    job
}

#[tokio::test]
async fn chain_with_failing_stage_matches_golden() {
    let _guard = ENV_LOCK.lock().await;
    let temp = tempfile::tempdir().expect("tempdir");
    hermetic_env(&temp.path().join("env"));

    let job = job_dir(temp.path(), "chain");
    let error = execute_plan(chain_failure_plan(), ExecCtx::new(job.clone()))
        .await
        .expect_err("the chain's second stage fails");

    let mut actual = project(&job);
    writeln!(actual, "error: {error}").expect("write to String");
    assert_golden(
        "event_stream_chain_failure.txt",
        CHAIN_FAILURE_GOLDEN,
        &actual,
    );
}

#[tokio::test]
async fn diamond_twice_with_shared_cache_matches_golden() {
    let _guard = ENV_LOCK.lock().await;
    let temp = tempfile::tempdir().expect("tempdir");
    hermetic_env(&temp.path().join("env"));
    let shared_cache = Arc::new(CacheHandle::job_local(temp.path().join("shared-cache")));

    let mut actual = String::new();
    for run in ["first", "second"] {
        let job = job_dir(temp.path(), run);
        let mut ctx = ExecCtx::new(job.clone());
        ctx.cache = shared_cache.clone();
        execute_plan(diamond_plan(), ctx)
            .await
            .unwrap_or_else(|error| panic!("{run} diamond run succeeds: {error}"));
        writeln!(actual, "run {run}").expect("write to String");
        actual.push_str(&project(&job));
    }
    assert_golden(
        "event_stream_diamond_cached.txt",
        DIAMOND_CACHED_GOLDEN,
        &actual,
    );
}
