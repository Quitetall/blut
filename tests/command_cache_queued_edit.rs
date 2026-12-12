// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A declared input edited while its node waits or runs (#179).
//!
//! A node that resolves cache extras (a command node's input digests) is
//! keyed before it waits for admission. The executor resolves the extras
//! again once the node is admitted, just before its program starts, and once
//! more when the program has ended:
//!
//! - edited while held: the node takes the key of the new content, so a
//!   later run with the old content does not get its result;
//! - edited to content that is already cached: the node is a hit after
//!   admission and gives its lease back without running;
//! - edited during the run: the output is kept, nothing is cached, and one
//!   log line names the input;
//! - unchanged: the key stays the same, and only the two rechecks are added.
//!
//! Every test runs the CLI in-process with BLUT's state directories, its
//! `broker.toml` and its admission readings in a temp dir, containment off
//! (`BLUT_NO_CONTAIN=1`). A `[[rules]]` gate on the `load1` reading, read
//! from a readings file, holds a node until the test releases it. Unix only:
//! the commands are `sh` scripts.
#![cfg(unix)]

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use blut::framework::NodeCacheExtras;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::StageError;
use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use serde::{Deserialize, Serialize};

/// One test at a time: each mutates the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

/// The rules layer's `load1` gate: held at 9, admitted at 0. `[queue]`
/// names the ledger's capacity, so nothing reads this host.
const BROKER: &str = r#"
[queue]
capacity = { cpu = 4, ram = "16G", gpu = 0 }

[[rules]]
name = "fix179_gate"
metric = "load1"
cmp = "<"
limit = 1
reason = "the test holds the node"
"#;

const HELD: &str = r#"{ "load1": 9 }"#;
const ADMITTED: &str = r#"{ "load1": 0 }"#;

/// How long any wait in these tests may take.
const PATIENCE: Duration = Duration::from_secs(120);

/// Holds the test lock and points every BLUT state directory, the global
/// cache, `broker.toml` and the admission readings into a temp dir.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<OsString>)>,
    /// Where this test's lines start in [`captured_log`].
    log_start: usize,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let log_start = captured_log()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(root.join("home")).unwrap();
        std::fs::create_dir_all(root.join("work")).unwrap();
        std::fs::write(root.join("broker.toml"), BROKER).unwrap();
        std::fs::write(root.join("readings.json"), ADMITTED).unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            log_start,
            _lock: lock,
        };
        let vars: Vec<(&str, Option<OsString>)> = vec![
            ("HOME", Some(root.join("home").into())),
            ("BLUT_ADMISSION_DIR", Some(root.join("admission").into())),
            ("BLUT_BROKER_CONFIG", Some(root.join("broker.toml").into())),
            (
                blut::broker::rules::READINGS_ENV,
                Some(root.join("readings.json").into()),
            ),
            (blut::broker::rules::POLL_MS_ENV, Some("50".into())),
            ("BLUT_BOOT_ID", Some("fix179-boot".into())),
            ("LAMU_TRAIN_JOBS_DIR", Some(root.join("jobs").into())),
            ("LAMU_TRAIN_DATA_DIR", Some(root.join("data").into())),
            (
                "LAMU_TRAIN_CACHE_DIR",
                Some(root.join("global-cache").into()),
            ),
            ("XDG_DATA_HOME", Some(root.join("xdg-data").into())),
            ("XDG_CACHE_HOME", Some(root.join("xdg-cache").into())),
            ("XDG_CONFIG_HOME", Some(root.join("xdg-config").into())),
            ("XDG_STATE_HOME", Some(root.join("xdg-state").into())),
            ("BLUT_NO_CONTAIN", Some("1".into())),
            ("CUDA_VISIBLE_DEVICES", Some("".into())),
            ("BLUT_REMOTE_CACHE", None),
        ];
        for (key, value) in vars {
            sandbox.set(key, value);
        }
        sandbox
    }

    /// Set (or, with `None`, remove) `key` for the test's life.
    fn set(&mut self, key: &str, value: Option<OsString>) {
        self.saved.push((key.to_string(), std::env::var_os(key)));
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// The work directory the DAG files and their commands live in.
    fn work(&self) -> PathBuf {
        self.path().join("work")
    }

    /// Write `name` with `body` into the work directory.
    fn write(&self, name: &str, body: &str) -> PathBuf {
        let path = self.work().join(name);
        std::fs::write(&path, body).unwrap();
        path
    }

    fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.work().join(name)).unwrap()
    }

    /// Hold every node at the rules gate.
    fn hold(&self) {
        std::fs::write(self.path().join("readings.json"), HELD).unwrap();
    }

    /// Admit every node at the rules gate.
    fn release(&self) {
        std::fs::write(self.path().join("readings.json"), ADMITTED).unwrap();
    }

    fn jobs(&self) -> BTreeSet<PathBuf> {
        match std::fs::read_dir(self.path().join("jobs")) {
            Ok(entries) => entries
                .map(|entry| entry.unwrap().path())
                .filter(|path| path.is_dir())
                .collect(),
            Err(_) => BTreeSet::new(),
        }
    }

    /// Lower the DAG file `name` (in the work directory) to a PlanSpec file.
    fn planspec(&self, name: &str, body: &str) -> PathBuf {
        let file = self.write(name, body);
        let spec = blut::commands::dag_file::lower_file(&file).expect("the DAG lowers");
        let path = file.with_extension("json");
        std::fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
        path
    }

    /// Start `blut plan run SPEC --shared-cache` on a thread of its own.
    fn start(&self, spec: &Path, registry: fn() -> Registry) -> Run {
        let before = self.jobs();
        let argv: Vec<OsString> = ["blut", "plan", "run"]
            .into_iter()
            .map(OsString::from)
            .chain([spec.as_os_str().to_os_string(), "--shared-cache".into()])
            .collect();
        let thread = std::thread::spawn(move || {
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .unwrap()
                .block_on(blut::cli::run_from(registry(), argv))
        });
        Run {
            before,
            thread: Some(thread),
        }
    }

    /// The job `run` created, once it exists.
    fn job_of(&self, run: &Run) -> PathBuf {
        self.wait_for("the job directory", || {
            self.jobs()
                .difference(&run.before)
                .find(|job| job.join("status.jsonl").exists())
                .cloned()
        })
    }

    /// `blut plan run SPEC --shared-cache` to its end, which must succeed.
    fn plan_run(&self, spec: &Path, registry: fn() -> Registry) -> PathBuf {
        let mut run = self.start(spec, registry);
        let result = run.join();
        let job = self.job_of(&run);
        result.unwrap_or_else(|e| panic!("plan run fails: {e:#}\n{}", status_text(&job)));
        job
    }

    /// Poll `probe` until it gives a value.
    fn wait_for<T>(&self, what: &str, mut probe: impl FnMut() -> Option<T>) -> T {
        let deadline = Instant::now() + PATIENCE;
        loop {
            if let Some(value) = probe() {
                return value;
            }
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// This test's lines of the captured log.
    fn log(&self) -> String {
        let log = captured_log();
        let bytes = log.lock().unwrap_or_else(|p| p.into_inner());
        String::from_utf8_lossy(&bytes[self.log_start..]).into_owned()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        // A test that failed while a node was held must not leave it held.
        self.release();
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(&key, value),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

/// A `blut plan run` on its own thread and runtime.
struct Run {
    before: BTreeSet<PathBuf>,
    thread: Option<std::thread::JoinHandle<anyhow::Result<()>>>,
}

impl Run {
    fn join(&mut self) -> anyhow::Result<()> {
        let thread = self.thread.take().expect("joined once");
        let deadline = Instant::now() + PATIENCE;
        while !thread.is_finished() {
            assert!(Instant::now() < deadline, "the plan run did not end");
            std::thread::sleep(Duration::from_millis(20));
        }
        thread.join().expect("the plan run thread")
    }
}

/// Every `tracing` line of this test binary, from the first sandbox on. The
/// CLI's own subscriber is only a `try_init`, so this one wins.
fn captured_log() -> Arc<Mutex<Vec<u8>>> {
    static LOG: OnceLock<Arc<Mutex<Vec<u8>>>> = OnceLock::new();
    LOG.get_or_init(|| {
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let sink = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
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

fn status_text(job: &Path) -> String {
    std::fs::read_to_string(job.join("status.jsonl")).unwrap_or_default()
}

/// Every line of `job`'s status.jsonl.
fn status_lines(job: &Path) -> Vec<serde_json::Value> {
    status_text(job)
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

/// The status line kinds of node `idx` in `job`, in order.
fn kinds(job: &Path, idx: u64) -> Vec<String> {
    status_lines(job)
        .iter()
        .filter(|line| line["node_idx"] == idx)
        .filter_map(|line| line["kind"].as_str().map(str::to_string))
        .collect()
}

/// The first status line of `kind` for node `idx` in `job`.
fn event(job: &Path, kind: &str, idx: u64) -> Option<serde_json::Value> {
    status_lines(job)
        .into_iter()
        .find(|line| line["kind"] == kind && line["node_idx"] == idx)
}

/// How node `idx` ended in `job`: `ran`, or `skipped:<tier>`.
fn outcome(job: &Path, idx: u64) -> String {
    match (
        event(job, "stage_end", idx),
        event(job, "stage_skipped", idx),
    ) {
        (Some(_), None) => "ran".into(),
        (None, Some(skipped)) => format!("skipped:{}", skipped["tier"].as_str().unwrap_or("?")),
        other => panic!("node {idx} in {}: {other:?}", job.display()),
    }
}

/// How many times the commands appended to `runs.log`.
fn runs(sandbox: &Sandbox) -> usize {
    std::fs::read_to_string(sandbox.work().join("runs.log"))
        .map(|log| log.lines().count())
        .unwrap_or(0)
}

/// One `sh` node that copies its declared input `a.txt` to `out.txt` and
/// counts its runs in `runs.log` (not an output).
const COPY: &str = r#"
version = 1

[[node]]
id = "copy"
sh = "echo run >> runs.log && cat a.txt > out.txt"
inputs = ["a.txt"]
outputs = ["out.txt"]
"#;

/// As [`COPY`], but the command touches `started` and waits for `go`
/// before it reads `a.txt`.
const COPY_ON_GO: &str = r#"
version = 1

[[node]]
id = "copy"
sh = "echo run >> runs.log && touch started && while [ ! -f go ]; do sleep 0.02; done && cat a.txt > out.txt"
inputs = ["a.txt"]
outputs = ["out.txt"]
"#;

/// Run `spec` while the rules gate holds its node, write `a.txt` with
/// `edited` once the node is held, then release it. Returns the job.
fn run_with_edit_while_held(sandbox: &Sandbox, spec: &Path, edited: &str) -> PathBuf {
    let runs_before = runs(sandbox);
    sandbox.hold();
    let mut run = sandbox.start(spec, Registry::new);
    let job = sandbox.job_of(&run);
    sandbox.wait_for("the node to be held", || {
        event(&job, "stage_held", 0).map(|held| {
            assert_eq!(held["hold"][0]["rule"], "fix179_gate", "{held}");
        })
    });
    assert_eq!(runs(sandbox), runs_before, "a held node has not run");
    sandbox.write("a.txt", edited);
    sandbox.release();
    run.join()
        .unwrap_or_else(|e| panic!("plan run fails: {e:#}\n{}", status_text(&job)));
    job
}

#[test]
fn an_input_edited_while_held_is_cached_under_its_new_key() {
    let sandbox = Sandbox::new();
    sandbox.write("a.txt", "old\n");
    let spec = sandbox.planspec("copy.toml", COPY);

    let held = run_with_edit_while_held(&sandbox, &spec, "new\n");
    assert_eq!(outcome(&held, 0), "ran");
    assert_eq!(
        sandbox.read("out.txt"),
        "new\n",
        "the program read the edit"
    );

    // Before #179 the held run stored its result under the old content's
    // key, and this run got "new" back from the cache.
    sandbox.write("a.txt", "old\n");
    let old = sandbox.plan_run(&spec, Registry::new);
    assert_eq!(outcome(&old, 0), "ran", "{}", status_text(&old));
    assert_eq!(sandbox.read("out.txt"), "old\n");

    sandbox.write("a.txt", "new\n");
    let new = sandbox.plan_run(&spec, Registry::new);
    assert_eq!(outcome(&new, 0), "skipped:local", "{}", status_text(&new));
    assert_eq!(sandbox.read("out.txt"), "new\n");
    assert_eq!(runs(&sandbox), 2);

    let log = sandbox.log();
    assert!(
        log.lines()
            .any(|line| line.contains("input a.txt changed while it waited")),
        "the re-key is logged:\n{log}"
    );
}

#[test]
fn an_input_edited_to_cached_content_while_held_is_a_hit_that_frees_its_lease() {
    let sandbox = Sandbox::new();
    sandbox.write("a.txt", "new\n");
    let spec = sandbox.planspec("copy.toml", COPY);
    let first = sandbox.plan_run(&spec, Registry::new);
    assert_eq!(outcome(&first, 0), "ran");

    sandbox.write("a.txt", "old\n");
    std::fs::remove_file(sandbox.work().join("out.txt")).unwrap();
    let held = run_with_edit_while_held(&sandbox, &spec, "new\n");
    assert_eq!(outcome(&held, 0), "skipped:local", "{}", status_text(&held));
    assert_eq!(runs(&sandbox), 1, "the hit did not run the command");
    assert_eq!(sandbox.read("out.txt"), "new\n", "the hit restored out.txt");
    assert!(
        !held.join("logs/0-command/attempt-1").exists(),
        "a hit runs no attempt"
    );

    // Admitted, then served from the cache: the lease it was admitted with
    // went back, and nothing is left in the host ledger.
    let order: Vec<String> = kinds(&held, 0)
        .into_iter()
        .filter(|kind| matches!(kind.as_str(), "stage_admitted" | "stage_skipped"))
        .collect();
    assert_eq!(order, ["stage_admitted", "stage_skipped"]);
    let entries = blut::broker::ledger::queue_entries().expect("the ledger reads");
    assert!(entries.is_empty(), "leftover ledger entries: {entries:?}");
}

#[test]
fn an_input_edited_during_the_run_keeps_the_output_and_caches_nothing() {
    let sandbox = Sandbox::new();
    sandbox.write("a.txt", "old\n");
    let spec = sandbox.planspec("copy.toml", COPY_ON_GO);

    let mut run = sandbox.start(&spec, Registry::new);
    let job = sandbox.job_of(&run);
    sandbox.wait_for("the command to start", || {
        sandbox.work().join("started").exists().then_some(())
    });
    sandbox.write("a.txt", "new\n");
    sandbox.write("go", "");
    run.join()
        .unwrap_or_else(|e| panic!("plan run fails: {e:#}\n{}", status_text(&job)));

    assert_eq!(outcome(&job, 0), "ran");
    assert_eq!(sandbox.read("out.txt"), "new\n", "the output is kept");
    assert!(
        !job.join("stages/0-command/cache-proof.json").exists(),
        "nothing was inserted"
    );
    let log = sandbox.log();
    let lines: Vec<&str> = log
        .lines()
        .filter(|line| line.contains("a.txt") && line.contains("changed while"))
        .collect();
    assert_eq!(lines.len(), 1, "one log line names the input:\n{log}");
    assert!(
        lines[0].contains("WARN") && lines[0].contains("input a.txt changed while it ran"),
        "{}",
        lines[0]
    );

    // Before #179 the run stored "new" under the old content's key.
    sandbox.write("a.txt", "old\n");
    let old = sandbox.plan_run(&spec, Registry::new);
    assert_eq!(outcome(&old, 0), "ran", "{}", status_text(&old));
    assert_eq!(sandbox.read("out.txt"), "old\n");

    sandbox.write("a.txt", "new\n");
    let new = sandbox.plan_run(&spec, Registry::new);
    assert_eq!(outcome(&new, 0), "ran", "{}", status_text(&new));
    assert_eq!(runs(&sandbox), 3);
}

// ── digest passes ──────────────────────────────────────────────────────

/// How often each stage below resolved its cache extras.
static COUNTED_PASSES: AtomicUsize = AtomicUsize::new(0);
static PLAIN_PASSES: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "fix179-test.tag";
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
struct FileArgs {
    /// The file the stage reads and keys on.
    path: String,
}

/// The digest of the file at `args.path`, counted in `passes`.
fn file_extras(args: &FileArgs, passes: &AtomicUsize) -> NodeCacheExtras {
    passes.fetch_add(1, Ordering::SeqCst);
    let bytes = std::fs::read(&args.path).unwrap_or_default();
    NodeCacheExtras::new().with_input_digest(&args.path, ContentHash::of_bytes(&bytes).to_hex())
}

/// Reads one file, keyed on its content through cache extras.
struct Counted;
#[async_trait]
impl Stage for Counted {
    const NAME: &'static str = "fix179_counted";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const RESOLVES_CACHE_EXTRAS: bool = true;
    type Input = ();
    type Output = Tag;
    type Args = FileArgs;
    async fn run(&self, _: &StageContext, _: (), args: &FileArgs) -> Result<Tag, StageError> {
        let bytes = std::fs::read(&args.path).map_err(|e| StageError::BadInput(e.to_string()))?;
        Ok(Tag(bytes.len() as u32))
    }
    fn cache_extras(&self, args: &FileArgs) -> NodeCacheExtras {
        file_extras(args, &COUNTED_PASSES)
    }
}

/// As [`Counted`], but without `RESOLVES_CACHE_EXTRAS`: the executor never
/// asks it for extras.
struct Plain;
#[async_trait]
impl Stage for Plain {
    const NAME: &'static str = "fix179_plain";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = Tag;
    type Args = FileArgs;
    async fn run(&self, _: &StageContext, _: (), args: &FileArgs) -> Result<Tag, StageError> {
        let bytes = std::fs::read(&args.path).map_err(|e| StageError::BadInput(e.to_string()))?;
        Ok(Tag(bytes.len() as u32))
    }
    fn cache_extras(&self, args: &FileArgs) -> NodeCacheExtras {
        file_extras(args, &PLAIN_PASSES)
    }
}

struct PassCookbook;

impl Cookbook for PassCookbook {
    fn name(&self) -> &'static str {
        "fix179-passes"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("fix179_counted", || Arc::new(Counted)),
            ("fix179_plain", || Arc::new(Plain)),
        ];
        STAGES
    }
}

fn pass_registry() -> Registry {
    let mut registry = Registry::new();
    registry.register(Box::new(PassCookbook));
    registry
}

/// The `key` of node `idx`'s cache proof in `job`.
fn proof_key(job: &Path, idx: u64, stage: &str) -> serde_json::Value {
    let path = job.join(format!("stages/{idx}-{stage}/cache-proof.json"));
    let proof: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap();
    proof["key"].clone()
}

#[test]
fn unchanged_inputs_keep_their_key_and_add_only_the_two_rechecks() {
    let sandbox = Sandbox::new();
    let input = sandbox.write("in.txt", "unchanged\n");
    let args = serde_json::json!({ "path": input });
    let spec = PlanSpec {
        name: "fix179-passes".into(),
        nodes: vec![
            SpecNode::new("fix179_counted", args.clone()),
            SpecNode::new("fix179_plain", args),
        ],
        edges: Vec::new(),
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: PLAN_SPEC_VERSION,
    };
    let spec_path = sandbox.path().join("passes.json");
    std::fs::write(&spec_path, serde_json::to_vec(&spec).unwrap()).unwrap();
    let counted = |job: &Path| {
        status_lines(job)
            .into_iter()
            .find(|line| line["stage_name"] == "fix179_counted")
            .and_then(|line| line["node_idx"].as_u64())
            .expect("the counted node reported")
    };
    COUNTED_PASSES.store(0, Ordering::SeqCst);
    PLAIN_PASSES.store(0, Ordering::SeqCst);

    // A miss: the lookup's pass, one after admission, one after the run.
    let first = sandbox.plan_run(&spec_path, pass_registry);
    let idx = counted(&first);
    assert_eq!(outcome(&first, idx), "ran");
    assert_eq!(COUNTED_PASSES.swap(0, Ordering::SeqCst), 3);
    let stored = proof_key(&first, idx, "fix179_counted");

    // A hit: the lookup's pass only, under the same key.
    let second = sandbox.plan_run(&spec_path, pass_registry);
    assert_eq!(counted(&second), idx);
    assert_eq!(outcome(&second, idx), "skipped:local");
    assert_eq!(COUNTED_PASSES.swap(0, Ordering::SeqCst), 1);
    let skipped = event(&second, "stage_skipped", idx).unwrap();
    assert_eq!(skipped["invocation_key"], stored);
    assert_eq!(proof_key(&second, idx, "fix179_counted"), stored);

    assert_eq!(
        PLAIN_PASSES.load(Ordering::SeqCst),
        0,
        "a stage without extras takes no new path"
    );
    let log = sandbox.log();
    assert!(!log.contains("changed while"), "nothing changed:\n{log}");
}
