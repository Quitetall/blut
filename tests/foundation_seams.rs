// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The general runner's foundation seams, through the public API only
//! (docs/GENERAL_RUNNER.md): any_upstream fan-in, the host-admission hook,
//! cache policy and cache extras, restore on hit, the optimizer's semantics
//! guard, node needs in plan.json, `at_ms` on status lines, typed CLI exit
//! codes and the `plan run` resume records.
//!
//! Every case here must stay true after every later package: none asserts a
//! stub's message, a skip tier, a resolved class or a wait default.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cache::CacheHandle;
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::{PlanError, StageError};
use blut::framework::executor::{ExecCtx, ParallelExecutor, SequentialExecutor};
use blut::framework::invocation_identity::NodeCacheExtras;
use blut::framework::plan::CompiledPlan;
use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedArtifact, ErasedStageCtor, Stage, StageContext};
use blut::framework::upstream::Upstream;
use blut::recipes::recipe::RecipeDef;
use blut_types::admission::{CachePolicy, HoldKind, HoldReason, ResourceNeeds};
use blut_types::semantics::StageSemantics;
use serde::{Deserialize, Serialize};

/// One test at a time: the cases share counters and the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Holds the test lock and points every BLUT state directory into a temp dir
/// for the test's life, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("XDG_DATA_HOME", root.join("xdg-data").into()),
            ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
            ("XDG_STATE_HOME", root.join("xdg-state").into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            ("CUDA_VISIBLE_DEVICES", "".into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            // SAFETY: TEST_LOCK serializes every env mutation in this binary.
            unsafe { std::env::set_var(key, value) };
        }
        Self {
            dir,
            saved,
            _lock: lock,
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    fn job(&self, name: &str) -> PathBuf {
        let job = self.dir.path().join(name);
        std::fs::create_dir_all(&job).unwrap();
        job
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

// ── Toy artifacts and stages ────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "foundation-seams.tag";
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
struct TagArgs {
    #[serde(default)]
    value: u32,
}

static SOURCE_RUNS: AtomicU32 = AtomicU32::new(0);
static FAN_MEMBERS: Mutex<Vec<Vec<u32>>> = Mutex::new(Vec::new());
static EXTRAS_RUNS: AtomicU32 = AtomicU32::new(0);
static DOWNSTREAM_RUNS: AtomicU32 = AtomicU32::new(0);
static EXTRAS_VERSION: AtomicU32 = AtomicU32::new(0);
static RESTORE_RUNS: AtomicU32 = AtomicU32::new(0);
static COMMAND_RUNS: AtomicU32 = AtomicU32::new(0);
static PURE_ISOLATED_RUNS: AtomicU32 = AtomicU32::new(0);

struct Source;
#[async_trait]
impl Stage for Source {
    const NAME: &'static str = "fs_source";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = Tag;
    type Args = TagArgs;
    async fn run(&self, _: &StageContext, _: (), args: &TagArgs) -> Result<Tag, StageError> {
        SOURCE_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(args.value))
    }
}

/// any_upstream: records the members it was handed.
struct Fan;
#[async_trait]
impl Stage for Fan {
    const NAME: &'static str = "fs_fan";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = Upstream;
    type Output = Tag;
    type Args = TagArgs;
    async fn run(&self, _: &StageContext, up: Upstream, args: &TagArgs) -> Result<Tag, StageError> {
        let members: Vec<u32> = up
            .members
            .into_iter()
            .map(|m| Tag::decode_erased(m).map(|t| t.0).unwrap_or(u32::MAX))
            .collect();
        FAN_MEMBERS.lock().unwrap().push(members);
        Ok(Tag(args.value))
    }
}

/// Nondeterministic, with identity outside its args (EXTRAS_VERSION).
struct WithExtras;
#[async_trait]
impl Stage for WithExtras {
    const NAME: &'static str = "fs_with_extras";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const RESOLVES_CACHE_EXTRAS: bool = true;
    type Input = ();
    type Output = Tag;
    type Args = TagArgs;
    fn cache_extras(&self, _: &TagArgs) -> NodeCacheExtras {
        NodeCacheExtras::new()
            .with_toolchain("fs-tool", EXTRAS_VERSION.load(Ordering::SeqCst).to_string())
    }
    async fn run(&self, _: &StageContext, _: (), args: &TagArgs) -> Result<Tag, StageError> {
        EXTRAS_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(args.value))
    }
}

/// Nondeterministic consumer of a Tag.
struct Downstream;
#[async_trait]
impl Stage for Downstream {
    const NAME: &'static str = "fs_downstream";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = Tag;
    type Output = Tag;
    type Args = TagArgs;
    async fn run(&self, _: &StageContext, input: Tag, _: &TagArgs) -> Result<Tag, StageError> {
        DOWNSTREAM_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(input.0 + 1))
    }
}

/// Its cached result can never be restored.
struct Unrestorable;
#[async_trait]
impl Stage for Unrestorable {
    const NAME: &'static str = "fs_unrestorable";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = Tag;
    type Args = TagArgs;
    fn restore_on_hit(&self, _: &TagArgs, _: &ErasedArtifact, _: &Path) -> Result<(), StageError> {
        Err(StageError::BadInput("restore refused".into()))
    }
    async fn run(&self, _: &StageContext, _: (), args: &TagArgs) -> Result<Tag, StageError> {
        RESTORE_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(args.value))
    }
}

/// A command-like stage: has effects, so it is never dead code.
struct Command;
#[async_trait]
impl Stage for Command {
    const NAME: &'static str = "fs_command";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const SEMANTICS: Option<StageSemantics> = Some(StageSemantics::COMMAND_DEFAULT);
    type Input = ();
    type Output = Tag;
    type Args = TagArgs;
    async fn run(&self, _: &StageContext, _: (), args: &TagArgs) -> Result<Tag, StageError> {
        COMMAND_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(args.value))
    }
}

/// A pure stage that counts its runs, for the isolated-root control case.
struct PureIsolated;
#[async_trait]
impl Stage for PureIsolated {
    const NAME: &'static str = "fs_pure_isolated";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = Tag;
    type Args = TagArgs;
    async fn run(&self, _: &StageContext, _: (), args: &TagArgs) -> Result<Tag, StageError> {
        PURE_ISOLATED_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(args.value))
    }
}

struct SeamsCookbook;

impl Cookbook for SeamsCookbook {
    fn name(&self) -> &'static str {
        "foundation-seams"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("fs_source", || Arc::new(Source)),
            ("fs_fan", || Arc::new(Fan)),
            ("fs_with_extras", || Arc::new(WithExtras)),
            ("fs_downstream", || Arc::new(Downstream)),
            ("fs_unrestorable", || Arc::new(Unrestorable)),
            ("fs_command", || Arc::new(Command)),
            ("fs_pure_isolated", || Arc::new(PureIsolated)),
        ];
        STAGES
    }
}

fn registry() -> Registry {
    let mut registry = Registry::new();
    registry.register(Box::new(SeamsCookbook));
    registry
}

fn node(stage: &str, value: u32) -> SpecNode {
    SpecNode::new(stage, serde_json::json!({ "value": value }))
}

fn spec(name: &str, nodes: Vec<SpecNode>, edges: Vec<(u32, u32)>) -> PlanSpec {
    PlanSpec {
        name: name.into(),
        nodes,
        edges,
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: PLAN_SPEC_VERSION,
    }
}

fn compile(spec: &PlanSpec) -> CompiledPlan {
    spec.compile(&registry()).expect("test plan compiles")
}

/// The `kind` of every status line of `job`, with its `node_idx`.
fn status_lines(job: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .expect("status.jsonl exists")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("status line is JSON"))
        .collect()
}

fn count_kind(lines: &[serde_json::Value], kind: &str) -> usize {
    lines
        .iter()
        .filter(|line| line.get("kind").and_then(|k| k.as_str()) == Some(kind))
        .count()
}

/// Two contexts sharing one cache directory, so the second run can hit.
fn ctx_with_cache(job: PathBuf, cache_dir: &Path) -> ExecCtx {
    let mut ctx = ExecCtx::new(job);
    ctx.cache = Arc::new(CacheHandle::job_local(cache_dir.to_path_buf()));
    ctx
}

// ── 1. any_upstream ────────────────────────────────────────────────────

#[tokio::test]
async fn any_upstream_takes_zero_one_and_three_predecessors_in_edge_order() {
    let sandbox = Sandbox::new();
    FAN_MEMBERS.lock().unwrap().clear();
    let plan = spec(
        "fan",
        vec![
            node("fs_fan", 100), // 0: a root, no members
            node("fs_source", 1),
            node("fs_fan", 101), // 2: one member
            node("fs_source", 2),
            node("fs_source", 3),
            node("fs_fan", 102), // 5: three members, in edge order
        ],
        vec![(1, 2), (4, 5), (1, 5), (3, 5)],
    );
    let mut ctx = ExecCtx::new(sandbox.job("fan"));
    ctx.dag_optimizer = None;
    SequentialExecutor::execute(compile(&plan), ctx)
        .await
        .expect("an any_upstream plan runs");
    let mut seen = FAN_MEMBERS.lock().unwrap().clone();
    seen.sort_by_key(Vec::len);
    assert_eq!(seen, vec![vec![], vec![1], vec![3, 1, 2]]);
}

// ── 2-4. Host admission ────────────────────────────────────────────────

/// A host layer that answers from a script and records every call.
#[derive(Debug)]
struct Scripted {
    script: Mutex<Vec<&'static str>>,
    calls: Mutex<Vec<String>>,
    asked: Arc<tokio::sync::Notify>,
}

impl Scripted {
    fn new(script: &[&'static str]) -> Arc<Self> {
        Arc::new(Self {
            script: Mutex::new(script.iter().rev().copied().collect()),
            calls: Mutex::new(Vec::new()),
            asked: Arc::new(tokio::sync::Notify::new()),
        })
    }

    fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
}

fn hold() -> Vec<HoldReason> {
    vec![
        HoldReason::new("test-rule", HoldKind::Ambient)
            .with_resource("load")
            .with_current(9.0)
            .with_limit("<=", 4.0),
    ]
}

impl HostAdmission for Scripted {
    fn name(&self) -> &str {
        "scripted"
    }
    fn enqueue(&self, q: &AdmissionQuery) {
        self.calls
            .lock()
            .unwrap()
            .push(format!("enqueue {}", q.node_idx));
    }
    fn try_admit(&self, q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        self.calls
            .lock()
            .unwrap()
            .push(format!("try_admit {}", q.node_idx));
        self.asked.notify_one();
        let next = self.script.lock().unwrap().pop().unwrap_or("hold");
        match next {
            "admit" => HostVerdict::Admit(HostLease::new("scripted")),
            _ => HostVerdict::Hold(hold()),
        }
    }
    fn withdraw(&self, q: &AdmissionQuery) {
        self.calls
            .lock()
            .unwrap()
            .push(format!("withdraw {}", q.node_idx));
    }
    fn poll_interval(&self) -> Duration {
        Duration::from_millis(10)
    }
}

fn one_source() -> CompiledPlan {
    compile(&spec("one", vec![node("fs_source", 7)], vec![]))
}

#[tokio::test]
async fn a_held_node_is_admitted_with_one_held_and_one_admitted_event() {
    let sandbox = Sandbox::new();
    let host = Scripted::new(&["hold", "hold", "admit"]);
    let job = sandbox.job("held");
    let ctx =
        ExecCtx::new(job.clone()).with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    SequentialExecutor::execute(one_source(), ctx)
        .await
        .expect("admitted on the third try");
    assert_eq!(
        host.calls(),
        vec!["enqueue 0", "try_admit 0", "try_admit 0", "try_admit 0"],
        "filed once, before the first try"
    );
    let lines = status_lines(&job);
    assert_eq!(
        count_kind(&lines, "stage_held"),
        1,
        "same reasons: one event"
    );
    assert_eq!(count_kind(&lines, "stage_admitted"), 1);
    let kinds: Vec<&str> = lines
        .iter()
        .filter_map(|l| l.get("kind").and_then(|k| k.as_str()))
        .filter(|k| {
            matches!(
                *k,
                "stage_begin" | "stage_held" | "stage_admitted" | "stage_end"
            )
        })
        .collect();
    assert_eq!(
        kinds,
        vec!["stage_begin", "stage_held", "stage_admitted", "stage_end"]
    );
}

#[tokio::test]
async fn a_zero_wait_hold_is_not_admitted_and_withdrawn() {
    let sandbox = Sandbox::new();
    let host = Scripted::new(&["hold"]);
    let ctx = ExecCtx::new(sandbox.job("not-admitted"))
        .with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>))
        .with_admission_wait(Some(Duration::ZERO));
    let err = SequentialExecutor::execute(one_source(), ctx)
        .await
        .expect_err("a single try that holds fails");
    match &err {
        PlanError::NotAdmitted {
            node_idx, holds, ..
        } => {
            assert_eq!(*node_idx, 0);
            assert_eq!(holds.len(), 1);
        }
        other => panic!("expected NotAdmitted, got {other:?}"),
    }
    assert!(err.to_string().contains("not admitted"), "{err}");
    assert_eq!(host.calls().last().map(String::as_str), Some("withdraw 0"));
}

#[tokio::test]
async fn cancelling_a_held_node_withdraws_it() {
    let sandbox = Sandbox::new();
    let host = Scripted::new(&[]);
    let ctx = ExecCtx::new(sandbox.job("cancelled"))
        .with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    let cancel = ctx.cancel.clone();
    let asked = host.asked.clone();
    let canceller = tokio::spawn(async move {
        asked.notified().await;
        cancel.cancel();
    });
    let err = SequentialExecutor::execute(one_source(), ctx)
        .await
        .expect_err("cancelled while held");
    canceller.await.unwrap();
    assert!(matches!(err, PlanError::Cancelled), "{err:?}");
    assert_eq!(host.calls().last().map(String::as_str), Some("withdraw 0"));
}

// ── 5-7. Cache policy, extras, restore ─────────────────────────────────

#[tokio::test]
async fn cache_never_runs_the_node_every_time() {
    let sandbox = Sandbox::new();
    let cache = sandbox.path().join("cache");
    let mut never = node("fs_source", 5);
    never.cache = Some(CachePolicy::Never);
    let plan = spec("never", vec![never], vec![]);
    SOURCE_RUNS.store(0, Ordering::SeqCst);
    for run in ["a", "b"] {
        SequentialExecutor::execute(compile(&plan), ctx_with_cache(sandbox.job(run), &cache))
            .await
            .unwrap();
    }
    assert_eq!(SOURCE_RUNS.load(Ordering::SeqCst), 2);

    // The control: without the policy the second run is a hit.
    SOURCE_RUNS.store(0, Ordering::SeqCst);
    let cached = spec("cached", vec![node("fs_source", 6)], vec![]);
    for run in ["c", "d"] {
        SequentialExecutor::execute(compile(&cached), ctx_with_cache(sandbox.job(run), &cache))
            .await
            .unwrap();
    }
    assert_eq!(SOURCE_RUNS.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cache_extras_key_the_node_and_its_downstream() {
    let sandbox = Sandbox::new();
    let cache = sandbox.path().join("cache");
    let plan = spec(
        "extras",
        vec![node("fs_with_extras", 1), node("fs_downstream", 0)],
        vec![(0, 1)],
    );
    EXTRAS_VERSION.store(1, Ordering::SeqCst);
    EXTRAS_RUNS.store(0, Ordering::SeqCst);
    DOWNSTREAM_RUNS.store(0, Ordering::SeqCst);
    let run = |name: &'static str| {
        SequentialExecutor::execute(compile(&plan), ctx_with_cache(sandbox.job(name), &cache))
    };
    run("first").await.unwrap();
    run("same").await.unwrap();
    assert_eq!(EXTRAS_RUNS.load(Ordering::SeqCst), 1, "same extras hit");
    assert_eq!(DOWNSTREAM_RUNS.load(Ordering::SeqCst), 1);

    EXTRAS_VERSION.store(2, Ordering::SeqCst);
    run("changed").await.unwrap();
    assert_eq!(EXTRAS_RUNS.load(Ordering::SeqCst), 2, "changed extras miss");
    assert_eq!(
        DOWNSTREAM_RUNS.load(Ordering::SeqCst),
        2,
        "and so does the nondeterministic downstream node"
    );
}

#[tokio::test]
async fn a_failed_restore_runs_the_node_again() {
    let sandbox = Sandbox::new();
    let cache = sandbox.path().join("cache");
    let plan = spec("restore", vec![node("fs_unrestorable", 3)], vec![]);
    RESTORE_RUNS.store(0, Ordering::SeqCst);
    for run in ["a", "b"] {
        SequentialExecutor::execute(compile(&plan), ctx_with_cache(sandbox.job(run), &cache))
            .await
            .unwrap();
    }
    assert_eq!(RESTORE_RUNS.load(Ordering::SeqCst), 2);
}

// ── 8. The optimizer keeps effectful nodes ─────────────────────────────

#[tokio::test]
async fn an_isolated_command_node_survives_the_optimizer() {
    let sandbox = Sandbox::new();
    COMMAND_RUNS.store(0, Ordering::SeqCst);
    PURE_ISOLATED_RUNS.store(0, Ordering::SeqCst);
    // A live chain 0 -> 1, plus an isolated root.
    let with = |isolated: &str| {
        spec(
            "isolated",
            vec![
                node("fs_source", 1),
                node("fs_downstream", 0),
                node(isolated, 9),
            ],
            vec![(0, 1)],
        )
    };
    ParallelExecutor::execute(
        compile(&with("fs_command")),
        ExecCtx::new(sandbox.job("command")),
    )
    .await
    .unwrap();
    assert_eq!(COMMAND_RUNS.load(Ordering::SeqCst), 1, "effects are kept");

    ParallelExecutor::execute(
        compile(&with("fs_pure_isolated")),
        ExecCtx::new(sandbox.job("pure")),
    )
    .await
    .unwrap();
    assert_eq!(
        PURE_ISOLATED_RUNS.load(Ordering::SeqCst),
        0,
        "an isolated pure node is still dead code"
    );
}

// ── 9. needs in plan.json ──────────────────────────────────────────────

#[test]
fn node_needs_appear_in_the_plan_graph() {
    let mut declared = node("fs_source", 1);
    declared.needs = Some(
        ResourceNeeds::new()
            .with_cpu_millis(1500)
            .with_ram_bytes(2 << 30),
    );
    let plan = spec(
        "needs",
        vec![declared, node("fs_downstream", 0)],
        vec![(0, 1)],
    );
    let graph = compile(&plan).graph_structure().expect("acyclic");
    let value = serde_json::to_value(&graph).unwrap();
    let nodes = value["nodes"].as_array().expect("nodes array");
    assert!(nodes[0].get("needs").is_some(), "{value}");
    assert!(nodes[1].get("needs").is_none(), "unset needs are omitted");
    let needs: ResourceNeeds = serde_json::from_value(nodes[0]["needs"].clone()).unwrap();
    assert_eq!(needs.cpu_millis, 1500);
}

// ── 10. at_ms ──────────────────────────────────────────────────────────

#[tokio::test]
async fn status_lines_carry_at_ms() {
    let sandbox = Sandbox::new();
    let job = sandbox.job("at-ms");
    SequentialExecutor::execute(one_source(), ExecCtx::new(job.clone()))
        .await
        .unwrap();
    let lines = status_lines(&job);
    assert!(!lines.is_empty());
    for line in &lines {
        let at = line.get("at_ms").and_then(|v| v.as_u64());
        assert!(at.is_some_and(|ms| ms > 0), "line without at_ms: {line}");
    }
}

// ── 11. Typed CLI exit codes ───────────────────────────────────────────

#[tokio::test]
async fn run_from_returns_usage_errors_with_exit_code_2() {
    let _sandbox = Sandbox::new();
    let err = blut::cli::run_from(Registry::new(), ["blut", "--no-such-flag"])
        .await
        .expect_err("an unknown flag is a usage error");
    assert_eq!(blut::cli::exit_code_of(&err), 2);
    blut::cli::run_from(Registry::new(), ["blut", "--help"])
        .await
        .expect("help is not an error");
}

// ── 12. plan run records its PlanSpec and launch ───────────────────────

/// Unix only: the scheduler lock and state directories are pinned through XDG
/// variables, which Windows does not read.
#[cfg(unix)]
#[tokio::test]
async fn plan_run_writes_planspec_and_launch_records() {
    let sandbox = Sandbox::new();
    let launched = spec("records", vec![node("fs_source", 11)], vec![]);
    let spec_path = sandbox.path().join("records.json");
    std::fs::write(&spec_path, serde_json::to_vec(&launched).unwrap()).unwrap();
    blut::cli::run_from(
        registry(),
        [
            "blut".into(),
            "plan".into(),
            "run".into(),
            spec_path.clone().into_os_string(),
        ],
    )
    .await
    .expect("plan run succeeds");

    let jobs: Vec<PathBuf> = std::fs::read_dir(sandbox.path().join("jobs"))
        .expect("jobs dir")
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .collect();
    assert_eq!(jobs.len(), 1, "{jobs:?}");
    let job = &jobs[0];

    let launch: serde_json::Value =
        serde_json::from_slice(&std::fs::read(job.join("launch.json")).unwrap()).unwrap();
    assert_eq!(launch["schema"], "blut.launch/v1");

    let recorded: PlanSpec =
        serde_json::from_slice(&std::fs::read(job.join("planspec.json")).unwrap()).unwrap();
    assert_eq!(
        serde_json::to_value(&recorded).unwrap(),
        serde_json::to_value(&launched).unwrap()
    );
}
