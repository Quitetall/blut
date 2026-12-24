// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! A corrupt cache entry is rejected by hash and quarantined (#143,
//! P143-cache), through the public API: one flipped byte in a stored entry
//! makes the node run again with the right result, a local entry lands in
//! `<cache_root>/quarantine/`, a remote one is deleted, and the log names the
//! entry without its payload. A hit from the remote tier reports tier
//! `remote` on `stage_skipped`.

mod support;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cache::CacheHandle;
use blut::framework::error::StageError;
use blut::framework::executor::{ExecCtx, PlanResult, SequentialExecutor};
use blut::framework::plan::CompiledPlan;
use blut::framework::resource::Resource;
use blut::framework::stage::{Stage, StageContext, StageDyn};
use blut::framework::store_backend::{LocalDirBackend, RemoteTier, StoreBackend};
use serde::{Deserialize, Serialize};

/// One test at a time: the cases share a run counter and the environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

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
        let vars: Vec<(&'static str, std::ffi::OsString)> = vec![
            ("BLUT_ADMISSION_DIR", root.join("admission").into()),
            ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
            ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
            ("HOME", root.join("home").into()),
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
        let job = self.dir.path().join("jobs").join(name);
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

fn log_text() -> String {
    String::from_utf8_lossy(&captured_log().lock().unwrap_or_else(|p| p.into_inner())).into_owned()
}

// ── A toy stage whose output carries a recognisable payload ─────────────

const PAYLOAD_MARK: &str = "cq-payload-mark";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Text(String);

impl Artifact for Text {
    const KIND: &'static str = "cache-quarantine.text";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(self.0.as_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new("")
    }
    fn recompute_content_hash(&self) -> std::io::Result<ContentHash> {
        Ok(self.content_hash())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct ProduceArgs {
    value: u32,
}

static RUNS: AtomicU32 = AtomicU32::new(0);

struct Produce;
#[async_trait]
impl Stage for Produce {
    const NAME: &'static str = "cq_produce";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = Text;
    type Args = ProduceArgs;
    async fn run(&self, _: &StageContext, _: (), args: &ProduceArgs) -> Result<Text, StageError> {
        RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(expected(args.value))
    }
}

fn expected(value: u32) -> Text {
    Text(format!("{PAYLOAD_MARK}-{value}"))
}

fn plan(value: u32) -> CompiledPlan {
    let stage: Arc<dyn StageDyn> = Arc::new(Produce);
    CompiledPlan::from_erased_graph(
        "cache-quarantine",
        serde_json::Value::Null,
        vec![(stage, serde_json::json!({ "value": value }))],
        vec![],
    )
    .unwrap()
}

async fn run(job: PathBuf, cache: CacheHandle, value: u32) -> PlanResult {
    let mut ctx = ExecCtx::new(job);
    ctx.cache = Arc::new(cache);
    let result = SequentialExecutor::execute(plan(value), ctx)
        .await
        .expect("the plan runs");
    let output: Text = result
        .final_output
        .clone()
        .expect("a final output")
        .into_typed()
        .unwrap();
    assert_eq!(output, expected(value), "the result is correct");
    result
}

/// The status lines of `job` with `kind`.
fn events(job: &Path, kind: &str) -> Vec<serde_json::Value> {
    std::fs::read_to_string(job.join("status.jsonl"))
        .expect("status.jsonl exists")
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|line| line["kind"] == kind)
        .collect()
}

/// The `tier` of the job's single `stage_skipped`, or `None` when the node ran.
fn skipped_tier(job: &Path) -> Option<String> {
    let skipped = events(job, "stage_skipped");
    match skipped.as_slice() {
        [] => {
            assert_eq!(events(job, "stage_begin").len(), 1, "the node ran once");
            None
        }
        [one] => Some(one["tier"].as_str().expect("a tier").to_string()),
        many => panic!("{} skips for one node", many.len()),
    }
}

/// The one stored file under `<root>/v1/<namespace>/`.
fn stored(root: &Path, namespace: &str) -> PathBuf {
    let files: Vec<PathBuf> = std::fs::read_dir(root.join("v1").join(namespace))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            !path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".object-")
        })
        .collect();
    assert_eq!(files.len(), 1, "{files:?}");
    files.into_iter().next().unwrap()
}

fn flip_last_byte(path: &Path) {
    let mut raw = std::fs::read(path).unwrap();
    *raw.last_mut().unwrap() ^= 0xFF;
    std::fs::write(path, raw).unwrap();
}

fn file_name(path: &Path) -> String {
    path.file_name().unwrap().to_string_lossy().into_owned()
}

/// The names under `<root>/quarantine`, each `<id>-<unix_ms>`.
fn quarantined(root: &Path) -> Vec<String> {
    let names: Vec<String> = std::fs::read_dir(root.join("quarantine"))
        .map(|entries| {
            entries
                .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    names
}

fn assert_quarantined_as(root: &Path, id: &str) {
    let names = quarantined(root);
    assert_eq!(names.len(), 1, "{names:?}");
    let stamp = names[0]
        .strip_prefix(id)
        .and_then(|rest| rest.strip_prefix('-'))
        .unwrap_or_else(|| panic!("{} is not {id}-<unix_ms>", names[0]));
    assert!(
        !stamp.is_empty() && stamp.bytes().all(|b| b.is_ascii_digit()),
        "{}",
        names[0]
    );
}

/// The log names the quarantined entry, and no quarantine line carries the
/// payload.
fn assert_logged_without_payload(id: &str) {
    let log = log_text();
    let lines: Vec<&str> = log
        .lines()
        .filter(|line| line.contains("quarantined corrupt cache entry"))
        .collect();
    assert!(
        lines
            .iter()
            .any(|line| line.contains(&format!("quarantined corrupt cache entry {id}"))),
        "no quarantine line for {id}: {lines:?}"
    );
    for line in lines {
        assert!(!line.contains(PAYLOAD_MARK), "{line}");
    }
}

#[tokio::test]
async fn a_flipped_byte_in_a_local_object_is_quarantined_and_the_node_reruns() {
    let sandbox = Sandbox::new();
    let cache = sandbox.path().join("cache");
    let local = || CacheHandle::job_local(cache.clone());
    RUNS.store(0, Ordering::SeqCst);

    run(sandbox.job("first"), local(), 3).await;
    let object = stored(&cache, "artifacts");
    let id = file_name(&object);
    flip_last_byte(&object);

    let rerun = sandbox.job("after-corruption");
    run(rerun.clone(), local(), 3).await;
    assert_eq!(RUNS.load(Ordering::SeqCst), 2, "the node ran again");
    assert_eq!(skipped_tier(&rerun), None);
    assert_quarantined_as(&cache, &id);
    assert_logged_without_payload(&id);

    let again = sandbox.job("repaired");
    run(again.clone(), local(), 3).await;
    assert_eq!(RUNS.load(Ordering::SeqCst), 2, "the republished entry hits");
    assert_eq!(skipped_tier(&again).as_deref(), Some("local"));
}

#[tokio::test]
async fn a_flipped_byte_in_a_local_record_is_quarantined_and_the_node_reruns() {
    let sandbox = Sandbox::new();
    let cache = sandbox.path().join("cache");
    let local = || CacheHandle::job_local(cache.clone());
    RUNS.store(0, Ordering::SeqCst);

    run(sandbox.job("first"), local(), 4).await;
    let record = stored(&cache, "cache-invocations");
    let id = file_name(&record);
    flip_last_byte(&record);

    let rerun = sandbox.job("after-corruption");
    run(rerun.clone(), local(), 4).await;
    assert_eq!(RUNS.load(Ordering::SeqCst), 2, "the node ran again");
    assert_eq!(skipped_tier(&rerun), None);
    assert_quarantined_as(&cache, &id);
    assert_logged_without_payload(&id);

    let again = sandbox.job("repaired");
    run(again.clone(), local(), 4).await;
    assert_eq!(RUNS.load(Ordering::SeqCst), 2);
    assert_eq!(skipped_tier(&again).as_deref(), Some("local"));
}

#[tokio::test]
async fn the_remote_local_dir_tier_reports_remote_hits_and_deletes_a_corrupt_entry() {
    let sandbox = Sandbox::new();
    let remote_dir = sandbox.path().join("remote");
    let tier: Arc<dyn RemoteTier> = LocalDirBackend::new()
        .open(remote_dir.to_str().unwrap(), "cache")
        .unwrap();
    let remote_root = remote_dir.join("cache");
    // A fresh job-local cache per run, so only the remote tier can hit.
    // Each run records an Open custody: only that uses the remote tier
    // (docs/EXPORT_BOUNDARY.md §10).
    let cold = |job: &Path| {
        CacheHandle::job_local(job.join("_cache"))
            .with_remote_tier(tier.clone())
            .with_custody(support::custody::open_custody(job))
    };
    RUNS.store(0, Ordering::SeqCst);

    let first = sandbox.job("first");
    run(first.clone(), cold(&first), 5).await;
    assert_eq!(skipped_tier(&first), None);

    let second = sandbox.job("second");
    run(second.clone(), cold(&second), 5).await;
    assert_eq!(RUNS.load(Ordering::SeqCst), 1);
    assert_eq!(
        skipped_tier(&second).as_deref(),
        Some("remote"),
        "a hit from the remote tier says so"
    );

    let object = stored(&remote_root, "artifacts");
    let id = file_name(&object);
    let good = std::fs::read(&object).unwrap();
    flip_last_byte(&object);

    let third = sandbox.job("after-corruption");
    run(third.clone(), cold(&third), 5).await;
    assert_eq!(RUNS.load(Ordering::SeqCst), 2, "the node ran again");
    assert_eq!(skipped_tier(&third), None);
    assert!(
        quarantined(&remote_root).is_empty(),
        "a remote entry is deleted, not kept"
    );
    assert_eq!(
        std::fs::read(&object).unwrap(),
        good,
        "the rerun wrote the sound object back through"
    );
    assert_logged_without_payload(&id);

    let fourth = sandbox.job("repaired");
    run(fourth.clone(), cold(&fourth), 5).await;
    assert_eq!(RUNS.load(Ordering::SeqCst), 2);
    assert_eq!(skipped_tier(&fourth).as_deref(), Some("remote"));
}
