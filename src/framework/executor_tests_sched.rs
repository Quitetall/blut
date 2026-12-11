// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests of the 0.4 scheduling track (docs/HOST_SCHEDULING.md).
//!
//! A presence pause (`pause::pause_node_with` with origin `Presence`) takes
//! the same path as a manual one: the running node reports `StagePaused`
//! (its reason names presence) and `StageResumed`, and the paused time stays
//! out of its hard timeout. No unit is recorded for the node, so no
//! `systemctl` runs and these pass on every platform.

// The tests hold TEST_ENV_LOCK (a std Mutex) across `.await` while
// `$BLUT_ADMISSION_DIR` points at their temp dir; it is never contended by
// real async work.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::framework::artifact::Artifact;
use crate::framework::retry::StageTimeout;
use crate::framework::stage::Stage;
use crate::pause::{PauseOrigin, PauseRequest};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Holds TEST_ENV_LOCK and points the admission and jobs directories at a
/// temp dir.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut saved = Vec::new();
        for (key, value) in [
            ("BLUT_ADMISSION_DIR", dir.path().join("admission")),
            ("LAMU_TRAIN_JOBS_DIR", dir.path().to_path_buf()),
        ] {
            saved.push((key, std::env::var_os(key)));
            // SAFETY: TEST_ENV_LOCK serializes env mutation; restored on drop.
            unsafe { std::env::set_var(key, value) };
        }
        HOLD_STARTED.store(false, Ordering::SeqCst);
        HOLD_RELEASE.store(false, Ordering::SeqCst);
        Self {
            dir,
            saved,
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
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "sched-test.tag";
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

/// Runs until the test releases it (or its cancel token fires), with a 2 s
/// hard timeout.
struct HoldTwoSeconds;
#[async_trait]
impl Stage for HoldTwoSeconds {
    const NAME: &'static str = "sched_hold_2s";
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
        HOLD_STARTED.store(true, Ordering::SeqCst);
        while !HOLD_RELEASE.load(Ordering::SeqCst) {
            tokio::select! {
                _ = ctx.cancel.cancelled() => return Err(StageError::Cancelled),
                _ = tokio::time::sleep(Duration::from_millis(20)) => {}
            }
        }
        Ok(Tag(ctx.node_idx))
    }
}

fn one_node(stage: Arc<dyn StageDyn>) -> CompiledPlan {
    CompiledPlan::from_erased_graph(
        "sched",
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

#[tokio::test]
async fn a_presence_pause_takes_the_manual_pause_path() {
    let sandbox = Sandbox::new();
    let job_dir = sandbox.job("job-sched-presence");
    let job = job_dir.file_name().unwrap().to_string_lossy().into_owned();
    let mut ctx = ExecCtx::new(job_dir);
    ctx.dag_optimizer = None;
    let mut rx = ctx.status.subscribe();
    let presence = PauseOrigin::presence("cpu", "psi:/:cpu:some:avg10");
    let control = async {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while !HOLD_STARTED.load(Ordering::SeqCst) {
            assert!(tokio::time::Instant::now() < deadline, "the stage starts");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let (paused_job, origin) = (job.clone(), presence.clone());
        let report = tokio::task::spawn_blocking(move || {
            crate::pause::pause_node_with(&paused_job, 0, &PauseRequest::new(origin))
        })
        .await
        .unwrap()
        .expect("a presence pause of a node with no units");
        assert_eq!(report.paused, vec![0]);
        let paused = next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StagePaused { .. })
        })
        .await;
        let frozen_at = Instant::now();
        let StageEvent::StagePaused {
            node_idx, reason, ..
        } = paused
        else {
            unreachable!()
        };
        assert_eq!(node_idx, 0);
        let reason = reason.unwrap_or_default();
        assert!(reason.contains("presence"), "{reason}");
        // Frozen for 3 s, longer than the 2 s hard timeout.
        tokio::time::sleep(Duration::from_secs(3)).await;
        let (resumed_job, origin) = (job.clone(), presence.clone());
        let frozen_for = frozen_at.elapsed();
        let resumed = tokio::task::spawn_blocking(move || {
            crate::pause::unpause_origin(&resumed_job, 0, &origin)
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(resumed.nodes, vec![0]);
        let resumed = next_event(&mut rx, Duration::from_secs(10), |e| {
            matches!(e, StageEvent::StageResumed { .. })
        })
        .await;
        let StageEvent::StageResumed { paused_ms, .. } = resumed else {
            unreachable!()
        };
        assert!(
            u128::from(paused_ms) >= frozen_for.as_millis(),
            "paused_ms {paused_ms} covers the {frozen_for:?} frozen"
        );
        HOLD_RELEASE.store(true, Ordering::SeqCst);
    };
    let (result, ()) = tokio::join!(
        SequentialExecutor::execute(one_node(Arc::new(HoldTwoSeconds)), ctx),
        control
    );
    result.expect("the frozen time does not count against the 2 s hard timeout");
    assert!(!crate::pause::is_paused(&job, 0));
}
