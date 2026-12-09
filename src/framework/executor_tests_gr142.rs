// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests for pausing, resuming and durable recovery (#142, P142-pause).
//!
//! The pause records are written directly (`pause::record_pause`); no
//! freezer and no systemd are involved, so these run on every platform.

// The tests hold TEST_ENV_LOCK (a std Mutex) across `.await` while
// `$BLUT_ADMISSION_DIR` points at their temp dir; it is never contended by
// real async work.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use crate::framework::artifact::Artifact;
use crate::framework::retry::StageTimeout;
use crate::framework::stage::Stage;
use crate::pause::PauseRecord;
use async_trait::async_trait;
use blut_types::admission::{HoldKind, HoldReason};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Holds TEST_ENV_LOCK and points `$BLUT_ADMISSION_DIR` at a temp dir.
struct Sandbox {
    dir: tempfile::TempDir,
    prev: Option<std::ffi::OsString>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let prev = std::env::var_os("BLUT_ADMISSION_DIR");
        // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
        unsafe { std::env::set_var("BLUT_ADMISSION_DIR", dir.path().join("admission")) };
        HOLD_STARTED.store(false, Ordering::SeqCst);
        HOLD_RELEASE.store(false, Ordering::SeqCst);
        Self {
            dir,
            prev,
            _lock: lock,
        }
    }

    /// A fresh job directory; its name is the job id.
    fn job(&self, name: &str) -> PathBuf {
        let job = self.dir.path().join(name);
        std::fs::create_dir_all(&job).unwrap();
        job
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        // SAFETY: TEST_ENV_LOCK is still held.
        unsafe {
            match self.prev.take() {
                Some(v) => std::env::set_var("BLUT_ADMISSION_DIR", v),
                None => std::env::remove_var("BLUT_ADMISSION_DIR"),
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "gr142-test.tag";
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
struct NoArgs {}

static HOLD_STARTED: AtomicBool = AtomicBool::new(false);
static HOLD_RELEASE: AtomicBool = AtomicBool::new(false);

/// Runs until the test releases it (or its cancel token fires).
async fn hold(ctx: &StageContext) -> Result<Tag, StageError> {
    HOLD_STARTED.store(true, Ordering::SeqCst);
    while !HOLD_RELEASE.load(Ordering::SeqCst) {
        tokio::select! {
            _ = ctx.cancel.cancelled() => return Err(StageError::Cancelled),
            _ = tokio::time::sleep(Duration::from_millis(20)) => {}
        }
    }
    Ok(Tag(ctx.node_idx))
}

struct Hold;
#[async_trait]
impl Stage for Hold {
    const NAME: &'static str = "gr142_hold";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, ctx: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
        hold(ctx).await
    }
}

/// [`Hold`] with a 2 s hard timeout.
struct HoldTwoSeconds;
#[async_trait]
impl Stage for HoldTwoSeconds {
    const NAME: &'static str = "gr142_hold_2s";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    const TIMEOUT: StageTimeout = StageTimeout {
        soft: None,
        hard: Some(Duration::from_secs(2)),
    };
    type Input = ();
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, ctx: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
        hold(ctx).await
    }
}

/// Records each layer call in order; admits at once with a lease whose guard
/// marks `released` when it drops.
#[derive(Debug, Default)]
struct Recorder {
    calls: std::sync::Mutex<Vec<&'static str>>,
    released: Arc<AtomicBool>,
}

#[derive(Debug)]
struct ReleaseFlag(Arc<AtomicBool>);

impl Drop for ReleaseFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

impl Recorder {
    fn calls(&self) -> Vec<&'static str> {
        self.calls.lock().unwrap().clone()
    }
}

impl HostAdmission for Recorder {
    fn name(&self) -> &str {
        "recorder"
    }
    fn enqueue(&self, _q: &AdmissionQuery) {
        self.calls.lock().unwrap().push("enqueue");
    }
    fn try_admit(&self, _q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        self.calls.lock().unwrap().push("try_admit");
        HostVerdict::Admit(
            HostLease::new("recorder").with_guard(ReleaseFlag(self.released.clone())),
        )
    }
    fn withdraw(&self, _q: &AdmissionQuery) {
        self.calls.lock().unwrap().push("withdraw");
    }
}

fn one_node(stage: Arc<dyn StageDyn>) -> CompiledPlan {
    CompiledPlan::from_erased_graph(
        "gr142",
        serde_json::Value::Null,
        vec![(stage, serde_json::json!({}))],
        vec![],
    )
    .unwrap()
}

/// Wait (at most `within`) for the first event `want` accepts.
async fn next_event(
    rx: &mut broadcast::Receiver<StageEvent>,
    within: Duration,
    want: impl Fn(&StageEvent) -> bool,
) -> StageEvent {
    tokio::time::timeout(within, async {
        loop {
            match rx.recv().await {
                Ok(event) if want(&event) => return event,
                Ok(_) | Err(broadcast::error::RecvError::Lagged(_)) => {}
                Err(broadcast::error::RecvError::Closed) => panic!("status hub closed"),
            }
        }
    })
    .await
    .expect("event within the wait")
}

async fn until(within: Duration, what: &str, cond: impl Fn() -> bool) {
    let deadline = tokio::time::Instant::now() + within;
    while !cond() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {what}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn job_id(job_dir: &Path) -> String {
    job_dir.file_name().unwrap().to_string_lossy().into_owned()
}

#[tokio::test]
async fn a_queued_paused_node_waits_with_its_ticket_filed() {
    let sandbox = Sandbox::new();
    let job_dir = sandbox.job("job-gr142-queued");
    let job = job_id(&job_dir);
    crate::pause::record_pause(&job, 0, &PauseRecord::new(Some("maintenance".into()))).unwrap();
    let host = Arc::new(Recorder::default());
    let mut ctx =
        ExecCtx::new(job_dir).with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    ctx.dag_optimizer = None;
    let mut rx = ctx.status.subscribe();
    HOLD_RELEASE.store(true, Ordering::SeqCst);

    let control = async {
        let held = next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StageHeld { .. })
        })
        .await;
        let StageEvent::StageHeld { node_idx, hold, .. } = held else {
            unreachable!()
        };
        assert_eq!(node_idx, 0);
        assert_eq!(hold.len(), 1);
        assert_eq!(hold[0].rule, "paused");
        assert_eq!(hold[0].kind, HoldKind::Paused);
        assert_eq!(hold[0].reason.as_deref(), Some("maintenance"));
        assert_eq!(
            host.calls(),
            vec!["enqueue"],
            "the ticket is filed before the wait, and nothing is admitted"
        );
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert!(
            !HOLD_STARTED.load(Ordering::SeqCst),
            "a paused node is not run"
        );
        assert_eq!(host.calls(), vec!["enqueue"], "still not admitted");
        crate::pause::clear_pause(&job, Some(0)).unwrap();
    };
    let (result, ()) = tokio::join!(
        SequentialExecutor::execute(one_node(Arc::new(Hold)), ctx),
        control
    );
    result.expect("the node runs once unpaused");
    assert!(HOLD_STARTED.load(Ordering::SeqCst));
    let calls = host.calls();
    assert_eq!(calls.first(), Some(&"enqueue"));
    let admitted = calls.iter().position(|c| *c == "try_admit");
    assert!(admitted.is_some(), "admitted after the pause: {calls:?}");
    assert!(!calls.contains(&"withdraw"), "{calls:?}");
}

#[tokio::test]
async fn a_queued_paused_node_without_host_admission_reports_its_admission() {
    let sandbox = Sandbox::new();
    let job_dir = sandbox.job("job-gr142-plain");
    let job = job_id(&job_dir);
    crate::pause::record_pause(&job, 0, &PauseRecord::new(None)).unwrap();
    let mut ctx = ExecCtx::new(job_dir);
    ctx.dag_optimizer = None;
    let mut rx = ctx.status.subscribe();
    HOLD_RELEASE.store(true, Ordering::SeqCst);
    let control = async {
        next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StageHeld { .. })
        })
        .await;
        crate::pause::clear_pause(&job, None).unwrap();
        // The paused hold is replaced, so the node does not read as held.
        next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StageAdmitted { grant: None, .. })
        })
        .await;
    };
    let (result, ()) = tokio::join!(
        SequentialExecutor::execute(one_node(Arc::new(Hold)), ctx),
        control
    );
    result.unwrap();
}

#[tokio::test]
async fn a_cancelled_plan_stops_a_paused_queued_node_and_withdraws_it() {
    let sandbox = Sandbox::new();
    let job_dir = sandbox.job("job-gr142-cancel");
    let job = job_id(&job_dir);
    crate::pause::record_pause(&job, 0, &PauseRecord::new(None)).unwrap();
    let host = Arc::new(Recorder::default());
    let mut ctx =
        ExecCtx::new(job_dir).with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    ctx.dag_optimizer = None;
    let cancel = ctx.cancel.clone();
    let mut rx = ctx.status.subscribe();
    let control = async {
        next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StageHeld { .. })
        })
        .await;
        cancel.cancel();
    };
    let (result, ()) = tokio::join!(
        SequentialExecutor::execute(one_node(Arc::new(Hold)), ctx),
        control
    );
    assert!(result.is_err(), "a cancelled plan fails");
    assert!(!HOLD_STARTED.load(Ordering::SeqCst));
    assert_eq!(host.calls(), vec!["enqueue", "withdraw"]);
}

#[tokio::test]
async fn a_running_node_reports_one_pause_and_one_resume() {
    let sandbox = Sandbox::new();
    let job_dir = sandbox.job("job-gr142-running");
    let job = job_id(&job_dir);
    let mut ctx = ExecCtx::new(job_dir);
    ctx.dag_optimizer = None;
    let mut rx = ctx.status.subscribe();
    let control = async {
        until(Duration::from_secs(10), "the stage to start", || {
            HOLD_STARTED.load(Ordering::SeqCst)
        })
        .await;
        crate::pause::record_pause(&job, 0, &PauseRecord::new(Some("lunch".into()))).unwrap();
        let mut paused = 0;
        let mut resumed = Vec::new();
        let mut cleared = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        while resumed.is_empty() {
            let event = tokio::time::timeout_at(deadline, rx.recv())
                .await
                .expect("pause and resume within the wait")
                .expect("status hub open");
            match event {
                StageEvent::StagePaused {
                    node_idx, reason, ..
                } => {
                    assert_eq!(node_idx, 0);
                    assert_eq!(reason.as_deref(), Some("lunch"));
                    paused += 1;
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    crate::pause::clear_pause(&job, None).unwrap();
                    cleared = true;
                }
                StageEvent::StageResumed { paused_ms, .. } => resumed.push(paused_ms),
                _ => {}
            }
        }
        assert!(cleared);
        assert_eq!(paused, 1);
        assert!(resumed[0] >= 300, "paused_ms {resumed:?}");
        // Hold on a little longer: neither event repeats.
        tokio::time::sleep(Duration::from_millis(1500)).await;
        HOLD_RELEASE.store(true, Ordering::SeqCst);
    };
    let (result, ()) = tokio::join!(
        SequentialExecutor::execute(one_node(Arc::new(Hold)), ctx),
        control
    );
    result.unwrap();
    let mut more = Vec::new();
    while let Ok(event) = rx.try_recv() {
        more.push(event);
    }
    assert!(
        !more.iter().any(|e| matches!(
            e,
            StageEvent::StagePaused { .. } | StageEvent::StageResumed { .. }
        )),
        "StagePaused and StageResumed are emitted once each: {more:?}"
    );
}

#[tokio::test]
async fn the_hard_timeout_fires_when_nothing_is_paused() {
    // The falsifying twin of the next test: the same stage, unpaused, times
    // out at 2 s.
    let sandbox = Sandbox::new();
    let mut ctx = ExecCtx::new(sandbox.job("job-gr142-timeout"));
    ctx.dag_optimizer = None;
    let started = Instant::now();
    let result = SequentialExecutor::execute(one_node(Arc::new(HoldTwoSeconds)), ctx).await;
    match result {
        Err(PlanError::StageFailed { source, .. }) => {
            assert!(matches!(source, StageError::Timeout { .. }), "{source:?}")
        }
        other => panic!("expected a timeout, got {other:?}"),
    }
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[tokio::test]
async fn a_node_paused_past_its_timeout_does_not_time_out() {
    let sandbox = Sandbox::new();
    let job_dir = sandbox.job("job-gr142-paused-timeout");
    let job = job_id(&job_dir);
    let mut ctx = ExecCtx::new(job_dir);
    ctx.dag_optimizer = None;
    let mut rx = ctx.status.subscribe();
    let control = async {
        until(Duration::from_secs(10), "the stage to start", || {
            HOLD_STARTED.load(Ordering::SeqCst)
        })
        .await;
        crate::pause::record_pause(&job, 0, &PauseRecord::new(None)).unwrap();
        next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StagePaused { .. })
        })
        .await;
        // Paused for 3 s, longer than the 2 s hard timeout.
        tokio::time::sleep(Duration::from_secs(3)).await;
        crate::pause::clear_pause(&job, None).unwrap();
        next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StageResumed { .. })
        })
        .await;
        HOLD_RELEASE.store(true, Ordering::SeqCst);
    };
    let (result, ()) = tokio::join!(
        SequentialExecutor::execute(one_node(Arc::new(HoldTwoSeconds)), ctx),
        control
    );
    result.expect("paused time does not count against the timeout");
}

#[tokio::test]
async fn a_paused_node_keeps_its_admission_lease() {
    let sandbox = Sandbox::new();
    let job_dir = sandbox.job("job-gr142-lease");
    let job = job_id(&job_dir);
    let host = Arc::new(Recorder::default());
    let mut ctx =
        ExecCtx::new(job_dir).with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    ctx.dag_optimizer = None;
    let mut rx = ctx.status.subscribe();
    let control = async {
        until(Duration::from_secs(10), "the stage to start", || {
            HOLD_STARTED.load(Ordering::SeqCst)
        })
        .await;
        assert!(!host.released.load(Ordering::SeqCst), "admitted and held");
        crate::pause::record_pause(&job, 0, &PauseRecord::new(None)).unwrap();
        next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StagePaused { .. })
        })
        .await;
        tokio::time::sleep(Duration::from_millis(1200)).await;
        assert!(
            !host.released.load(Ordering::SeqCst),
            "the lease is held while the node is paused"
        );
        assert_eq!(
            host.calls(),
            vec!["enqueue", "try_admit"],
            "never re-admitted"
        );
        crate::pause::clear_pause(&job, None).unwrap();
        next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StageResumed { .. })
        })
        .await;
        assert!(!host.released.load(Ordering::SeqCst));
        HOLD_RELEASE.store(true, Ordering::SeqCst);
    };
    let (result, ()) = tokio::join!(
        SequentialExecutor::execute(one_node(Arc::new(Hold)), ctx),
        control
    );
    result.unwrap();
    assert!(
        host.released.load(Ordering::SeqCst),
        "the lease is released when the node ends"
    );
}
