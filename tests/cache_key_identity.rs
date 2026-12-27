// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A node's cache key covers its inputs, toolchain and declared environment
//! (#143, P143-cache), through the public API only.
//!
//! A stage with `RESOLVES_CACHE_EXTRAS` reports them as digests; the same
//! extras hit and changed ones miss; a nondeterministic node's extras reach
//! its downstream node while a deterministic node with unchanged output keeps
//! it cached; and a secret environment value never reaches the cache, the
//! job directory or the log. G0's `golden_cache_keys` pins the keys of nodes
//! without extras.

mod support;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cache::CacheHandle;
use blut::framework::cookbook::{Catalog, Cookbook};
use blut::framework::error::StageError;
use blut::framework::executor::{ExecCtx, SequentialExecutor};
use blut::framework::invocation_identity::NodeCacheExtras;
use blut::framework::plan::CompiledPlan;
use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use serde::{Deserialize, Serialize};

/// One test at a time: the cases share counters and the environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// The environment variable the toy stage declares.
const SECRET_VAR: &str = "BLUT_GR143_TEST_SECRET";

/// Points every BLUT state directory into a temp dir while held.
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
        let vars: Vec<(&'static str, Option<std::ffi::OsString>)> = vec![
            ("BLUT_ADMISSION_DIR", Some(root.join("admission").into())),
            (
                "BLUT_BROKER_CONFIG",
                Some(root.join("absent-broker.toml").into()),
            ),
            ("LAMU_TRAIN_JOBS_DIR", Some(root.join("jobs").into())),
            ("LAMU_TRAIN_DATA_DIR", Some(root.join("data").into())),
            (
                "LAMU_TRAIN_CACHE_DIR",
                Some(root.join("global-cache").into()),
            ),
            ("HOME", Some(root.join("home").into())),
            ("XDG_DATA_HOME", Some(root.join("xdg-data").into())),
            ("XDG_CACHE_HOME", Some(root.join("xdg-cache").into())),
            ("XDG_CONFIG_HOME", Some(root.join("xdg-config").into())),
            ("XDG_STATE_HOME", Some(root.join("xdg-state").into())),
            ("BLUT_NO_CONTAIN", Some("1".into())),
            ("CUDA_VISIBLE_DEVICES", Some("".into())),
            ("BLUT_REMOTE_CACHE", None),
            (SECRET_VAR, None),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            set_env(key, value);
        }
        captured_log();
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
        let job = self.dir.path().join("runs").join(name);
        std::fs::create_dir_all(&job).unwrap();
        job
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            set_env(key, value);
        }
    }
}

fn set_env(key: &str, value: Option<std::ffi::OsString>) {
    // SAFETY: every caller holds TEST_LOCK, which serializes env access in
    // this binary.
    unsafe {
        match value {
            Some(value) => std::env::set_var(key, value),
            None => std::env::remove_var(key),
        }
    }
}

/// Every `tracing` line of this test binary, from the first sandbox on.
fn captured_log() -> Arc<Mutex<Vec<u8>>> {
    static LOG: OnceLock<Arc<Mutex<Vec<u8>>>> = OnceLock::new();
    LOG.get_or_init(|| {
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let sink = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(move || LogSink(sink.clone()))
            .finish();
        tracing::subscriber::set_global_default(subscriber)
            .expect("no other global subscriber in this test binary");
        buffer
    })
    .clone()
}

struct LogSink(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// ── Toy stages ──────────────────────────────────────────────────────────

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "cache-key-identity.tag";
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

/// What the toy stages report as their toolchain and input.
static TOOL_VERSION: Mutex<String> = Mutex::new(String::new());
static INPUT_DIGEST: Mutex<String> = Mutex::new(String::new());

static RESOLVING_RUNS: AtomicU32 = AtomicU32::new(0);
static DETERMINISTIC_RUNS: AtomicU32 = AtomicU32::new(0);
static DOWNSTREAM_RUNS: AtomicU32 = AtomicU32::new(0);

/// The extras a command-like node would report: digests only. The secret's
/// value is read from the environment and only its digest leaves here.
fn current_extras() -> NodeCacheExtras {
    let mut extras = NodeCacheExtras::new()
        .with_toolchain("toy-tool", TOOL_VERSION.lock().unwrap().clone())
        .with_input_digest("input.dat", INPUT_DIGEST.lock().unwrap().clone());
    if let Some(value) = std::env::var_os(SECRET_VAR) {
        extras = extras.with_env(
            SECRET_VAR,
            ContentHash::of_bytes(value.as_encoded_bytes()).to_hex(),
        );
    }
    extras
}

fn set_extras(tool: &str, input: &str) {
    *TOOL_VERSION.lock().unwrap() = tool.to_string();
    *INPUT_DIGEST.lock().unwrap() = input.to_string();
}

/// Nondeterministic, with identity outside its args.
struct Resolving;
#[async_trait]
impl Stage for Resolving {
    const NAME: &'static str = "cki_resolving";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const RESOLVES_CACHE_EXTRAS: bool = true;
    type Input = ();
    type Output = Tag;
    type Args = TagArgs;
    fn cache_extras(&self, _: &TagArgs) -> NodeCacheExtras {
        current_extras()
    }
    async fn run(&self, _: &StageContext, _: (), args: &TagArgs) -> Result<Tag, StageError> {
        RESOLVING_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(args.value))
    }
}

/// Deterministic, with identity outside its args, and an output that does
/// not depend on them.
struct DeterministicResolving;
#[async_trait]
impl Stage for DeterministicResolving {
    const NAME: &'static str = "cki_deterministic_resolving";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const RESOLVES_CACHE_EXTRAS: bool = true;
    type Input = ();
    type Output = Tag;
    type Args = TagArgs;
    fn cache_extras(&self, _: &TagArgs) -> NodeCacheExtras {
        current_extras()
    }
    async fn run(&self, _: &StageContext, _: (), args: &TagArgs) -> Result<Tag, StageError> {
        DETERMINISTIC_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(args.value))
    }
}

/// A deterministic consumer.
struct Downstream;
#[async_trait]
impl Stage for Downstream {
    const NAME: &'static str = "cki_downstream";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = Tag;
    type Output = Tag;
    type Args = TagArgs;
    async fn run(&self, _: &StageContext, input: Tag, _: &TagArgs) -> Result<Tag, StageError> {
        DOWNSTREAM_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Tag(input.0 + 1))
    }
}

struct IdentityCookbook;

impl Cookbook for IdentityCookbook {
    fn name(&self) -> &'static str {
        "cache-key-identity"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("cki_resolving", || Arc::new(Resolving)),
            ("cki_deterministic_resolving", || {
                Arc::new(DeterministicResolving)
            }),
            ("cki_downstream", || Arc::new(Downstream)),
        ];
        STAGES
    }
}

fn registry() -> Catalog {
    let mut registry = Catalog::new();
    registry.register(Box::new(IdentityCookbook));
    registry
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

fn node(stage: &str, value: u32) -> SpecNode {
    SpecNode::new(stage, serde_json::json!({ "value": value }))
}

/// `upstream -> cki_downstream`.
fn chain(upstream: &str) -> CompiledPlan {
    spec(
        "chain",
        vec![node(upstream, 1), node("cki_downstream", 0)],
        vec![(0, 1)],
    )
    .compile(&registry())
    .expect("the test plan compiles")
}

/// Run `plan` in a fresh job dir against one shared job-local cache.
async fn run(sandbox: &Sandbox, job: &str, plan: CompiledPlan) -> PathBuf {
    let job = sandbox.job(job);
    let mut ctx = ExecCtx::new(job.clone());
    ctx.cache = Arc::new(CacheHandle::job_local(sandbox.path().join("cache")));
    SequentialExecutor::execute(plan, ctx)
        .await
        .expect("the plan runs");
    job
}

/// The `tier` of node `idx`'s `stage_skipped` in `job`, or `None` when it ran.
fn skipped(job: &Path, idx: u64) -> Option<String> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .expect("status.jsonl exists")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .find(|line| line["kind"] == "stage_skipped" && line["node_idx"] == idx)
        .map(|line| line["tier"].as_str().unwrap_or("<none>").to_string())
}

fn reset_counters() {
    for counter in [&RESOLVING_RUNS, &DETERMINISTIC_RUNS, &DOWNSTREAM_RUNS] {
        counter.store(0, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn the_same_extras_hit_and_each_change_misses() {
    let sandbox = Sandbox::new();
    reset_counters();
    set_extras("1.0", "digest-a");
    set_env(SECRET_VAR, Some("first".into()));

    let first = run(&sandbox, "first", chain("cki_resolving")).await;
    assert_eq!(skipped(&first, 0), None);
    let same = run(&sandbox, "same", chain("cki_resolving")).await;
    assert_eq!(
        skipped(&same, 0).as_deref(),
        Some("local"),
        "same extras hit"
    );
    assert_eq!(RESOLVING_RUNS.load(Ordering::SeqCst), 1);

    let changes: [(&str, fn()); 3] = [
        ("toolchain", || set_extras("2.0", "digest-a")),
        ("input digest", || set_extras("2.0", "digest-b")),
        ("declared env", || {
            set_env(SECRET_VAR, Some("second".into()))
        }),
    ];
    for (round, (what, change)) in changes.into_iter().enumerate() {
        change();
        let changed = run(
            &sandbox,
            &format!("changed-{round}"),
            chain("cki_resolving"),
        )
        .await;
        assert_eq!(skipped(&changed, 0), None, "a changed {what} misses");
        assert_eq!(
            skipped(&changed, 1),
            None,
            "and the downstream of a nondeterministic node misses with it ({what})"
        );
        let repeat = run(&sandbox, &format!("repeat-{round}"), chain("cki_resolving")).await;
        assert_eq!(
            skipped(&repeat, 0).as_deref(),
            Some("local"),
            "the changed {what} hits once cached"
        );
    }
    assert_eq!(RESOLVING_RUNS.load(Ordering::SeqCst), 4);
    assert_eq!(DOWNSTREAM_RUNS.load(Ordering::SeqCst), 4);
}

#[tokio::test]
async fn a_deterministic_node_with_unchanged_output_keeps_its_downstream_cached() {
    let sandbox = Sandbox::new();
    reset_counters();
    set_extras("1.0", "digest-a");

    run(&sandbox, "first", chain("cki_deterministic_resolving")).await;
    set_extras("1.0", "digest-b");
    let changed = run(&sandbox, "changed", chain("cki_deterministic_resolving")).await;
    assert_eq!(skipped(&changed, 0), None, "the node itself reruns");
    assert_eq!(DETERMINISTIC_RUNS.load(Ordering::SeqCst), 2);
    assert_eq!(
        skipped(&changed, 1).as_deref(),
        Some("local"),
        "its output is the same bytes, so the downstream key is unchanged"
    );
    assert_eq!(DOWNSTREAM_RUNS.load(Ordering::SeqCst), 1);
}

/// Every file under `root` whose bytes contain `needle`.
#[cfg(unix)]
fn files_containing(root: &Path, needle: &[u8]) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                stack.push(path);
            } else if kind.is_file()
                && std::fs::read(&path)
                    .is_ok_and(|bytes| bytes.windows(needle.len()).any(|w| w == needle))
            {
                found.push(path);
            }
        }
    }
    found
}

/// Through `blut plan run`, so launch.json, planspec.json and the remote
/// tier are written too: a secret's value is nowhere under the sandbox and
/// nowhere in the log, on a miss and on a hit.
#[cfg(unix)]
#[tokio::test]
async fn a_secret_env_value_never_reaches_the_cache_the_job_or_the_log() {
    let sandbox = Sandbox::new();
    // An Open launch (the remote tier is only an Open one's): it reads
    // nothing but the checkout it is launched from (its project label).
    support::custody::declare_open_roots(sandbox.path(), &[support::custody::checkout()]);
    reset_counters();
    set_extras("1.0", "digest-a");
    let secret = format!("gr143-secret-{}", uuid::Uuid::new_v4().simple());
    set_env(SECRET_VAR, Some(secret.clone().into()));
    set_env(
        "BLUT_REMOTE_CACHE",
        Some(sandbox.path().join("remote").into()),
    );
    let plan = spec(
        "secret",
        vec![node("cki_resolving", 9), node("cki_downstream", 0)],
        vec![(0, 1)],
    );
    let spec_path = sandbox.path().join("secret.json");
    std::fs::write(&spec_path, serde_json::to_vec(&plan).unwrap()).unwrap();
    for _ in 0..2 {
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
    }
    assert_eq!(
        RESOLVING_RUNS.load(Ordering::SeqCst),
        1,
        "the second run hit the remote tier"
    );
    let jobs: Vec<PathBuf> = std::fs::read_dir(sandbox.path().join("jobs"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_dir())
        .collect();
    assert_eq!(jobs.len(), 2, "{jobs:?}");
    assert!(
        jobs.iter()
            .any(|job| skipped(job, 0).as_deref() == Some("remote")),
        "one job hit the remote tier"
    );
    assert!(
        sandbox
            .path()
            .join("remote")
            .join("cache/custody-v2/open/v1")
            .is_dir(),
        "the remote tier was written, at the Open partition"
    );

    let leaks = files_containing(sandbox.path(), secret.as_bytes());
    assert!(leaks.is_empty(), "the secret leaked into {leaks:?}");
    let log = captured_log().lock().unwrap().clone();
    assert!(
        !log.windows(secret.len()).any(|w| w == secret.as_bytes()),
        "the secret leaked into the log"
    );
}
