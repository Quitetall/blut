// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: a library stage gives its GPU back (docs/PARTICIPATION.md
//! P12, CONTRACT.md §13).
//!
//! A compiled-in stage that declares `preemptible`, `drains` and a
//! checkpoint slot files a ticket marked preemptible and drain (so the PT-GPU
//! refusal passes it), sees its handoff files in its context, stops at its
//! next checkpoint when the drain file appears and is requeued without
//! spending a retry. A `Preempted` nothing asked for is a failure.

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use crate::broker::preempt;
use blut_types::admission::HoldReason;
use blut_types::sched::ReleaseMode;
use std::ffi::OsString;
use std::time::Duration;

/// Holds both test locks with `BLUT_ADMISSION_DIR` at a fresh directory and
/// `BLUT_BROKER_CONFIG` at a missing file, restoring both on drop.
struct Hermetic {
    admission: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _env: std::sync::MutexGuard<'static, ()>,
}

impl Hermetic {
    fn new() -> Self {
        let env = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let admission = tempfile::tempdir().unwrap();
        let saved = ["BLUT_ADMISSION_DIR", "BLUT_BROKER_CONFIG"]
            .into_iter()
            .map(|name| (name, std::env::var_os(name)))
            .collect();
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
        unsafe {
            std::env::set_var("BLUT_ADMISSION_DIR", admission.path());
            std::env::set_var(
                "BLUT_BROKER_CONFIG",
                admission.path().join("absent-broker.toml"),
            );
        }
        Self {
            admission,
            saved,
            _env: env,
        }
    }

    fn dir(&self) -> &Path {
        self.admission.path()
    }
}

impl Drop for Hermetic {
    fn drop(&mut self) {
        for (name, value) in &self.saved {
            // SAFETY: TEST_ENV_LOCK is still held (dropped after this).
            unsafe {
                match value {
                    Some(value) => std::env::set_var(name, value),
                    None => std::env::remove_var(name),
                }
            }
        }
    }
}

/// Admits everything and keeps each ticket's `(preemptible, drain)`.
#[derive(Debug, Default)]
struct Recording(std::sync::Mutex<Vec<(bool, bool)>>);

impl HostAdmission for Recording {
    fn name(&self) -> &str {
        "recording"
    }
    fn try_admit(&self, q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        self.0
            .lock()
            .unwrap()
            .push((q.meta.preemptible, q.meta.drain));
        HostVerdict::Admit(HostLease::new("recording"))
    }
}

static TRAIN_ATTEMPTS: AtomicU32 = AtomicU32::new(0);
/// What the first attempt does: 0 waits for its drain file and stops at a
/// checkpoint; 1 stops at a checkpoint at once, unasked.
static TRAIN_MODE: AtomicU32 = AtomicU32::new(0);
static TRAIN_STARTED: std::sync::Mutex<Option<Arc<tokio::sync::Notify>>> =
    std::sync::Mutex::new(None);
static TRAIN_SAW: std::sync::Mutex<Vec<Option<PathBuf>>> = std::sync::Mutex::new(Vec::new());

/// A trainer stage as a cookbook writes one: preemptible, drains, with a
/// checkpoint slot. Its first attempt stops at a checkpoint; its second
/// finishes.
struct Train;
#[async_trait]
impl Stage for Train {
    const NAME: &'static str = "gpu_release_train";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    fn checkpoint_slot(&self, _: &EmptyArgs) -> bool {
        true
    }
    fn preemptible(&self, _: &EmptyArgs) -> bool {
        true
    }
    fn drains(&self, _: &EmptyArgs) -> bool {
        true
    }
    async fn run(&self, ctx: &StageContext, _: (), _: &EmptyArgs) -> Result<Counter, StageError> {
        let n = TRAIN_ATTEMPTS.fetch_add(1, Ordering::SeqCst) + 1;
        TRAIN_SAW
            .lock()
            .unwrap()
            .push(ctx.handoff.as_ref().map(|h| h.drain_file().to_path_buf()));
        if n > 1 {
            return Ok(Counter { n });
        }
        if TRAIN_MODE.load(Ordering::SeqCst) == 0 {
            let handoff = ctx
                .handoff
                .as_ref()
                .expect("a stage that drains gets its files");
            if let Some(started) = TRAIN_STARTED.lock().unwrap().as_ref() {
                started.notify_one();
            }
            let deadline = Instant::now() + crate::TEST_HANG_GUARD;
            while !handoff.drain_file().exists() {
                assert!(Instant::now() < deadline, "the drain file never appeared");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
        Err(StageError::Preempted {
            detail: "it stopped at a checkpoint and exited 75".into(),
        })
    }
}
impl Compatible<LamuTrainerBackend> for Train {}

fn plan() -> CompiledPlan {
    Plan::<(), LamuTrainerBackend>::new("gpu_release", serde_json::json!({}))
        .start(Train, EmptyArgs)
        .finish()
        .into_compiled()
}

fn release_steps(admission: &Path) -> Vec<String> {
    std::fs::read_to_string(admission.join("events.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["event"] == preempt::EVENT_PRESENCE_RELEASE)
        .map(|v| v["step"].as_str().unwrap_or_default().to_string())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_library_stage_drains_at_its_checkpoint_and_resumes_without_a_retry() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let env = Hermetic::new();
    TRAIN_ATTEMPTS.store(0, Ordering::SeqCst);
    TRAIN_MODE.store(0, Ordering::SeqCst);
    TRAIN_SAW.lock().unwrap().clear();
    let started = Arc::new(tokio::sync::Notify::new());
    *TRAIN_STARTED.lock().unwrap() = Some(started.clone());
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().join("job-gpu-release");
    std::fs::create_dir_all(&job_dir).unwrap();
    let host = Arc::new(Recording::default());
    let ctx = ExecCtx::new(job_dir.clone())
        .with_checkpoint_root(td.path().join("checkpoints"))
        .with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));

    // The presence tick's part: once the stage runs, ask its node to stop at
    // its next checkpoint.
    let admission = env.dir().to_path_buf();
    let asker = tokio::spawn(async move {
        started.notified().await;
        preempt::write_request(
            &admission,
            &preempt::PreemptRequest {
                schema: preempt::REQUEST_SCHEMA.into(),
                job_id: "job-gpu-release".into(),
                node_idx: 0,
                lease_id: None,
                requested_unix_ms: 1,
                grace_ms: 60_000,
                profile: "game".into(),
                reason: "the game profile takes the GPU".into(),
                release: ReleaseMode::NextCheckpoint,
                asked: None,
                fallback: None,
                source: "request".into(),
                release_since_unix_ms: 1,
            },
        )
        .unwrap();
    });
    let result = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        ParallelExecutor::execute(plan(), ctx),
    )
    .await
    .expect("the plan finishes");
    // A stage that never started its trainer never woke the asker.
    asker.abort();
    let _ = asker.await;
    *TRAIN_STARTED.lock().unwrap() = None;
    let result = result.expect("the preempted node resumes and finishes");
    let counter: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(counter.n, 2, "two attempts, though the stage allows one");

    let drain = job_dir.join("gpu-handoff/0/drain.json");
    assert_eq!(
        *TRAIN_SAW.lock().unwrap(),
        vec![Some(drain.clone()), Some(drain.clone())],
        "both attempts got the handoff files"
    );
    assert!(!drain.exists(), "the drain file went with the attempt");
    assert_eq!(release_steps(env.dir()), ["drain", "stopped"]);
    let tickets = host.0.lock().unwrap().clone();
    assert_eq!(
        tickets,
        [(true, true), (true, true)],
        "each attempt files a ticket marked preemptible and drain"
    );
    // So the PT-GPU refusal passes it, where a profile can take the GPU.
    let mut waiting = crate::broker::queue_policy::Waiting::new(
        "t",
        blut_types::admission::QueueClass::Batch,
        "gpu=1".parse().unwrap(),
        0,
    );
    waiting.meta = blut_types::sched::TicketMeta::new()
        .with_preemptible(tickets[0].0)
        .with_drain(tickets[0].1);
    let broker = crate::config::broker::BrokerConfig {
        presence: crate::config::broker::presence::PresenceConfig::from_toml(
            "[profiles.present]\nclasses = [\"batch\"]\ngpu = 0\n",
        )
        .unwrap(),
        ..crate::config::broker::BrokerConfig::default()
    };
    assert_eq!(preempt::refusal(&broker, &waiting, 1), None);
    waiting.meta = blut_types::sched::TicketMeta::new();
    assert!(
        preempt::refusal(&broker, &waiting, 1).is_some(),
        "the same node, not preemptible, is refused"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_at_a_checkpoint_that_nothing_asked_for_is_a_failure() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let env = Hermetic::new();
    TRAIN_ATTEMPTS.store(0, Ordering::SeqCst);
    TRAIN_MODE.store(1, Ordering::SeqCst);
    TRAIN_SAW.lock().unwrap().clear();
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().join("job-unasked");
    std::fs::create_dir_all(&job_dir).unwrap();
    let ctx = ExecCtx::new(job_dir).with_checkpoint_root(td.path().join("checkpoints"));
    let result = tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        ParallelExecutor::execute(plan(), ctx),
    )
    .await
    .expect("the plan finishes");
    let err = result.expect_err("an unasked stop is a failure");
    assert!(
        format!("{err:#}").contains("nothing asked the node to give its GPU back"),
        "{err:#}"
    );
    assert_eq!(TRAIN_ATTEMPTS.load(Ordering::SeqCst), 1, "never requeued");
    assert!(release_steps(env.dir()).is_empty());
}
