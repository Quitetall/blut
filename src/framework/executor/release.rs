// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! The executor's side of a GPU release (docs/PARTICIPATION.md P7, P12;
//! CONTRACT.md §13), for every preemptible stage: command nodes and library
//! stages alike.
//!
//! While a preemptible stage runs, [`guard`] watches the node's release
//! request (`preempt/<job>/<node>.json`, written by the presence tick) every
//! [`preempt::POLL`] and acts on its mode, once per mode and never weaker:
//! it creates the drain file (`next-checkpoint`), removes it when the
//! request is withdrawn before any signal, calls the stage's
//! [`StageRelease`](crate::framework::StageRelease) handle (`graceful`:
//! terminate, then kill after the grace; `now`: kill), and logs each step as
//! a `presence_release` event. A stage with no handle is stopped through its
//! cancel token. Then [`judge`] decides how the attempt ended.

use std::future::Future;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use blut_types::sched::ReleaseMode;
use tokio_util::sync::CancellationToken;

use crate::broker::preempt::{self, Handoff, PreemptRequest};
use crate::framework::error::StageError;
use crate::framework::stage_release::{ReleaseSlot, StageHandoff};

/// How long a stage may take to end after SIGKILL before its cancel token
/// fires as well.
const KILL_WAIT: Duration = Duration::from_secs(15);

/// What the executor watches for one attempt of a preemptible stage.
pub(super) struct ReleaseWatch {
    dir: PathBuf,
    job: String,
    node: u32,
    lease_id: Option<String>,
    handoff: Option<Handoff>,
    slot: ReleaseSlot,
    cancel: CancellationToken,
}

impl ReleaseWatch {
    /// The watch of node `node` of `job` (its directory `job_dir`): the
    /// admission state directory, the lease it runs under, and its handoff
    /// files when it `drains` and has a checkpoint slot (`resume`: whether
    /// the slot resumes; `None` without a slot). `None` when there is no
    /// admission state directory.
    pub(super) fn new(
        job: &str,
        job_dir: &std::path::Path,
        node: u32,
        drains: bool,
        resume: Option<bool>,
        slot: ReleaseSlot,
        cancel: CancellationToken,
    ) -> Option<Self> {
        let dir = match crate::paths::locate_admission_state_dir() {
            Ok(dir) => dir,
            Err(e) => {
                tracing::warn!(
                    "node {node} of {job}: no admission state directory, so it cannot be \
                     preempted: {e}"
                );
                return None;
            }
        };
        let handoff = match resume {
            Some(resume) if drains => {
                let handoff = Handoff::of(job_dir, node);
                match handoff.prepare(resume) {
                    Ok(()) => Some(handoff),
                    Err(e) => {
                        tracing::warn!(
                            "node {node} of {job}: {}: {e}; it will be asked to stop with \
                             SIGTERM instead",
                            handoff.dir.display()
                        );
                        None
                    }
                }
            }
            _ => None,
        };
        Some(Self {
            lease_id: crate::broker::nested::live_lease_id(&dir, job, node),
            dir,
            job: job.to_string(),
            node,
            handoff,
            slot,
            cancel,
        })
    }

    /// The handoff files as the stage sees them, when it drains.
    pub(super) fn stage_handoff(&self) -> Option<StageHandoff> {
        self.handoff
            .as_ref()
            .map(|h| StageHandoff::new(h.drain_file.clone(), h.status_file.clone()))
    }

    fn key(&self) -> String {
        format!("{}/{}", self.job, self.node)
    }

    fn event(&self, mut body: serde_json::Value) {
        body["job_id"] = serde_json::json!(self.job);
        body["node_idx"] = serde_json::json!(self.node);
        preempt::event(
            &self.dir,
            preempt::EVENT_PRESENCE_RELEASE,
            crate::broker::presence::now_unix_ms(),
            body,
        );
    }

    fn request(&self) -> Option<PreemptRequest> {
        preempt::request_for_lease(&self.dir, &self.job, self.node, self.lease_id.as_deref())
    }
}

/// What a stage was asked to do while it ran, and what it was sent.
#[derive(Debug, Default)]
pub(super) struct Released {
    /// A release was asked of it, even one withdrawn since.
    asked: bool,
    /// Its drain file is there.
    drained: bool,
    /// The strongest signal it was sent: `graceful` (terminate) or `now`
    /// (kill).
    signalled: Option<ReleaseMode>,
    /// It had no handle, so its cancel token fired instead of a signal.
    cancelled: bool,
    /// When `graceful`'s grace ends.
    kill_at: Option<Instant>,
    /// After a kill: when to fire the cancel token as well.
    give_up_at: Option<Instant>,
    /// What took the GPU, for the attempt's error.
    detail: String,
}

/// Send `mode`'s signal through the stage's handle, or fire its cancel
/// token when it has none or the handle had nothing to signal.
async fn signal(watch: &ReleaseWatch, mode: ReleaseMode, state: &mut Released) {
    let sent = match watch.slot.get() {
        Some(handle) if mode == ReleaseMode::Now => handle.kill().await,
        Some(handle) => handle.terminate().await,
        None => false,
    };
    if !sent {
        tracing::warn!(
            "{}: no release handle to signal; stopping it through its cancel token",
            watch.key()
        );
        watch.cancel.cancel();
        state.cancelled = true;
    }
}

/// One look at the release request: act on its mode, once per mode, never
/// weaker than before. Returns the event to log, when it acted.
async fn act(watch: &ReleaseWatch, state: &mut Released) -> Option<serde_json::Value> {
    let key = watch.key();
    let Some(req) = watch.request() else {
        // Withdrawn: a drain that has not become a signal is cancelled, and
        // the stage runs on. A signal cannot be taken back.
        if state.drained && state.signalled.is_none() {
            let handoff = watch.handoff.as_ref()?;
            if let Err(e) = handoff.undrain() {
                tracing::warn!("{key}: remove {}: {e}", handoff.drain_file.display());
                return None;
            }
            state.drained = false;
            tracing::info!("{key}: the GPU is offered again; the drain is withdrawn");
            return Some(serde_json::json!({ "step": "drain_withdrawn" }));
        }
        return None;
    };
    state.asked = true;
    state.detail = format!("{} (profile {})", req.reason, req.profile);
    let (mode, fallback) = preempt::can_do(req.release, watch.handoff.is_some());
    match mode {
        ReleaseMode::NextCheckpoint if !state.drained && state.signalled.is_none() => {
            let handoff = watch.handoff.as_ref()?;
            if let Err(e) = handoff.drain(&req) {
                tracing::warn!("{key}: create {}: {e}", handoff.drain_file.display());
                return None;
            }
            state.drained = true;
            tracing::info!(
                "{key}: {}; asked to stop at its next checkpoint",
                req.reason
            );
            Some(serde_json::json!({ "step": "drain", "drain_file": handoff.drain_file }))
        }
        ReleaseMode::Graceful if state.signalled.is_none() => {
            let grace = Duration::from_millis(req.grace_ms);
            tracing::info!(
                "{key}: {}; SIGTERM, {grace:?} to checkpoint and exit",
                req.reason
            );
            state.signalled = Some(ReleaseMode::Graceful);
            state.kill_at = Some(Instant::now() + grace);
            signal(watch, ReleaseMode::Graceful, state).await;
            Some(serde_json::json!({
                "step": "sigterm",
                "grace_ms": req.grace_ms,
                "fallback": fallback,
            }))
        }
        ReleaseMode::Now if state.signalled != Some(ReleaseMode::Now) => {
            tracing::warn!("{key}: {}; SIGKILL now", req.reason);
            state.signalled = Some(ReleaseMode::Now);
            state.give_up_at = Some(Instant::now() + KILL_WAIT);
            signal(watch, ReleaseMode::Now, state).await;
            Some(serde_json::json!({ "step": "sigkill" }))
        }
        _ => None,
    }
}

/// Run `run`, one attempt of a stage, under the release `watch` of a
/// preemptible stage, and judge how it ended ([`judge`]). Without a watch
/// it only judges: a `Preempted` nothing asked for is a failure.
pub(super) async fn guard<T>(
    run: impl Future<Output = Result<T, StageError>>,
    watch: Option<&ReleaseWatch>,
) -> Result<T, StageError> {
    let Some(watch) = watch else {
        return judge(run.await, &Released::default());
    };
    let mut state = Released::default();
    let result = {
        tokio::pin!(run);
        let mut poll = tokio::time::interval(preempt::POLL);
        poll.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            tokio::select! {
                result = &mut run => break result,
                _ = poll.tick() => {}
            }
            let now = Instant::now();
            if state.give_up_at.is_some_and(|at| now >= at) {
                tracing::warn!(
                    "{} outlived SIGKILL for {KILL_WAIT:?}; cancelling it",
                    watch.key()
                );
                watch.cancel.cancel();
                state.cancelled = true;
                state.give_up_at = None;
                continue;
            }
            if state.signalled == Some(ReleaseMode::Graceful)
                && state.kill_at.is_some_and(|at| now >= at)
            {
                tracing::warn!(
                    "{} did not exit within its grace of SIGTERM; killing it",
                    watch.key()
                );
                state.signalled = Some(ReleaseMode::Now);
                state.give_up_at = Some(now + KILL_WAIT);
                signal(watch, ReleaseMode::Now, &mut state).await;
                watch.event(serde_json::json!({ "step": "sigkill", "why": "the grace ended" }));
                continue;
            }
            if let Some(step) = act(watch, &mut state).await {
                watch.event(step);
            }
        }
    };
    if let Some(handoff) = &watch.handoff
        && let Err(e) = handoff.undrain()
    {
        tracing::warn!("remove {}: {e}", handoff.drain_file.display());
    }
    // A request written for this lease stays until the tick sees the lease
    // gone, so the tick cannot ask the same lease again in the moment
    // between this attempt's end and the lease's release; the next attempt
    // runs under a new lease and does not take it for its own. A node that
    // does not know its lease would, so it removes the request now.
    if watch.lease_id.is_none() {
        preempt::remove_request(&watch.dir, &watch.job, watch.node);
    }
    let judged = judge(result, &state);
    if let Err(StageError::Preempted { detail }) = &judged {
        watch.event(serde_json::json!({ "step": "stopped", "how": detail }));
    }
    judged
}

/// How an attempt ended, given what it was asked and sent:
///
/// - a success is done, even after a request; unless the cancel token fired
///   for want of a handle, when the stage's output cannot be trusted and it
///   is preempted;
/// - [`StageError::Preempted`] after a request is preempted, and without
///   one a failure: nothing asked it to stop, and taking it as preempted
///   would requeue it forever;
/// - any other error after a signal is preempted;
/// - anything else is unchanged.
pub(super) fn judge<T>(result: Result<T, StageError>, state: &Released) -> Result<T, StageError> {
    let how = match state.signalled {
        _ if state.cancelled => "it was stopped through its cancel token",
        Some(ReleaseMode::Now) => "it was killed",
        _ => "it stopped after SIGTERM",
    };
    match result {
        Ok(_) if state.cancelled => Err(StageError::Preempted {
            detail: format!("{}; {how}", state.detail),
        }),
        Ok(output) => Ok(output),
        Err(StageError::Preempted { detail }) if state.asked => Err(StageError::Preempted {
            detail: format!("{}; {detail}", state.detail),
        }),
        Err(StageError::Preempted { detail }) => Err(StageError::Backend(anyhow::anyhow!(
            "{detail}, but nothing asked the node to give its GPU back, so that is a failure"
        ))),
        Err(e) if state.signalled.is_some() || state.cancelled => Err(StageError::Preempted {
            detail: format!("{}; {how} ({e})", state.detail),
        }),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    fn preempted(r: &Result<(), StageError>) -> bool {
        matches!(r, Err(StageError::Preempted { .. }))
    }

    #[test]
    fn an_attempt_is_judged_by_what_was_asked_and_sent() {
        let quiet = Released::default();
        let asked = Released {
            asked: true,
            detail: "the game profile".into(),
            ..Released::default()
        };
        let termed = Released {
            asked: true,
            signalled: Some(ReleaseMode::Graceful),
            ..Released::default()
        };
        let killed = Released {
            asked: true,
            signalled: Some(ReleaseMode::Now),
            ..Released::default()
        };
        let cancelled = Released {
            asked: true,
            cancelled: true,
            signalled: Some(ReleaseMode::Graceful),
            ..Released::default()
        };
        let stop = || {
            Err(StageError::Preempted {
                detail: "exited 75".into(),
            })
        };
        let fail = || Err(StageError::BadInput("x".into()));
        assert!(judge(Ok(()), &asked).is_ok(), "done, even after a request");
        assert!(judge(Ok(()), &termed).is_ok());
        assert!(
            preempted(&judge(Ok(()), &cancelled)),
            "no handle: untrusted"
        );
        assert!(preempted(&judge(stop(), &asked)));
        let unasked = judge(stop(), &quiet);
        assert!(
            matches!(&unasked, Err(StageError::Backend(e)) if e.to_string().contains("nothing asked")),
            "{unasked:?}"
        );
        assert!(matches!(
            judge(fail(), &quiet),
            Err(StageError::BadInput(_))
        ));
        assert!(
            matches!(judge(fail(), &asked), Err(StageError::BadInput(_))),
            "a drain alone signals nothing"
        );
        for state in [&termed, &killed, &cancelled] {
            assert!(preempted(&judge(fail(), state)), "{state:?}");
        }
        let Err(StageError::Preempted { detail }) = judge(stop(), &asked) else {
            unreachable!()
        };
        assert!(
            detail.starts_with("the game profile; exited 75"),
            "{detail}"
        );
    }

    /// A stand-in release handle that counts its calls.
    #[derive(Clone, Default)]
    struct Counting {
        terms: Arc<AtomicUsize>,
        kills: Arc<AtomicUsize>,
        sent: bool,
    }

    #[async_trait::async_trait]
    impl crate::framework::StageRelease for Counting {
        async fn terminate(&self) -> bool {
            self.terms.fetch_add(1, Ordering::SeqCst);
            self.sent
        }
        async fn kill(&self) -> bool {
            self.kills.fetch_add(1, Ordering::SeqCst);
            self.sent
        }
    }

    struct Rig {
        _dir: tempfile::TempDir,
        watch: ReleaseWatch,
        handle: Counting,
    }

    /// A watch over a temp admission dir and job dir, for a stage that
    /// drains, with a counting handle that sends when `sent`.
    fn rig(sent: bool) -> Rig {
        let dir = tempfile::tempdir().unwrap();
        let admission = dir.path().join("admission");
        std::fs::create_dir_all(&admission).unwrap();
        let job_dir = dir.path().join("jobs/j1");
        let handoff = Handoff::of(&job_dir, 0);
        handoff.prepare(false).unwrap();
        let handle = Counting {
            sent,
            ..Counting::default()
        };
        let slot = ReleaseSlot::default();
        slot.set(handle.clone());
        Rig {
            watch: ReleaseWatch {
                dir: admission,
                job: "j1".into(),
                node: 0,
                lease_id: Some("l1".into()),
                handoff: Some(handoff),
                slot,
                cancel: CancellationToken::new(),
            },
            _dir: dir,
            handle,
        }
    }

    fn ask(watch: &ReleaseWatch, release: ReleaseMode, grace_ms: u64) {
        preempt::write_request(
            &watch.dir,
            &PreemptRequest {
                schema: preempt::REQUEST_SCHEMA.into(),
                job_id: watch.job.clone(),
                node_idx: watch.node,
                lease_id: watch.lease_id.clone(),
                requested_unix_ms: 1,
                grace_ms,
                profile: "game".into(),
                reason: "the game profile takes the GPU".into(),
                release,
                asked: None,
                fallback: None,
                source: "request".into(),
                release_since_unix_ms: 1,
            },
        )
        .unwrap();
    }

    fn steps(watch: &ReleaseWatch) -> Vec<String> {
        std::fs::read_to_string(watch.dir.join("events.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .filter(|v| v["event"] == preempt::EVENT_PRESENCE_RELEASE)
            .map(|v| v["step"].as_str().unwrap_or_default().to_string())
            .collect()
    }

    /// Wait until `done`, or panic after a bound: a planted fault must fail
    /// a test, never hang it.
    async fn until(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !done() {
            assert!(Instant::now() < deadline, "never: {what}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
    }

    /// A library stage that drains: the drain file appears for
    /// `next-checkpoint`, and the stage's own `Preempted` (its trainer
    /// exited 75) ends the attempt as preempted.
    #[test]
    fn a_library_stage_drains_and_its_preempted_counts() {
        let rig = rig(true);
        let drain = rig.watch.handoff.as_ref().unwrap().drain_file.clone();
        ask(&rig.watch, ReleaseMode::NextCheckpoint, 60_000);
        let seen = Arc::new(Mutex::new(false));
        let seen2 = seen.clone();
        let stage = async move {
            until("the drain file", || drain.exists()).await;
            *seen2.lock().unwrap() = true;
            Err::<(), _>(StageError::Preempted {
                detail: "it stopped at a checkpoint and exited 75".into(),
            })
        };
        let result = rt().block_on(guard(stage, Some(&rig.watch)));
        assert!(*seen.lock().unwrap());
        assert!(preempted(&result), "{result:?}");
        assert_eq!(steps(&rig.watch), ["drain", "stopped"]);
        assert_eq!(rig.handle.terms.load(Ordering::SeqCst), 0, "no signal");
        assert!(
            !rig.watch.handoff.as_ref().unwrap().drain_file.exists(),
            "the drain file goes with the attempt"
        );
    }

    /// `graceful` calls the handle's terminate, and a raise to `now` its
    /// kill; the stage's error after them is preempted.
    #[test]
    fn graceful_then_now_go_through_the_stage_handle() {
        let rig = rig(true);
        ask(&rig.watch, ReleaseMode::Graceful, 60_000);
        let handle = rig.handle.clone();
        let watch = &rig.watch;
        let stage = async {
            until("terminate", || handle.terms.load(Ordering::SeqCst) > 0).await;
            ask(watch, ReleaseMode::Now, 60_000);
            until("kill", || handle.kills.load(Ordering::SeqCst) > 0).await;
            Err::<(), _>(StageError::Backend(anyhow::anyhow!("trainer killed")))
        };
        let result = rt().block_on(guard(stage, Some(watch)));
        assert!(preempted(&result), "{result:?}");
        assert_eq!(steps(watch), ["sigterm", "sigkill", "stopped"]);
        assert_eq!(rig.handle.terms.load(Ordering::SeqCst), 1);
        assert_eq!(rig.handle.kills.load(Ordering::SeqCst), 1);
    }

    /// A withdrawn drain removes the drain file, and the stage finishes.
    #[test]
    fn a_withdrawn_drain_lets_the_stage_finish() {
        let rig = rig(true);
        let drain = rig.watch.handoff.as_ref().unwrap().drain_file.clone();
        ask(&rig.watch, ReleaseMode::NextCheckpoint, 60_000);
        let watch = &rig.watch;
        let stage = async {
            until("the drain file", || drain.exists()).await;
            preempt::remove_request(&watch.dir, &watch.job, watch.node);
            until("the drain file removed", || !drain.exists()).await;
            Ok::<_, StageError>(7)
        };
        let result = rt().block_on(guard(stage, Some(watch)));
        assert_eq!(result.unwrap(), 7);
        assert_eq!(steps(watch), ["drain", "drain_withdrawn"]);
    }

    /// A stage with nothing to signal is stopped through its cancel token,
    /// and even an Ok after that is preempted.
    #[test]
    fn a_stage_without_a_handle_is_stopped_through_its_cancel_token() {
        let rig = rig(false);
        rig.watch.slot.clear();
        ask(&rig.watch, ReleaseMode::Now, 60_000);
        let cancel = rig.watch.cancel.clone();
        let stage = async move {
            until("the cancel token", || cancel.is_cancelled()).await;
            Ok::<_, StageError>(())
        };
        let result = rt().block_on(guard(stage, Some(&rig.watch)));
        assert!(preempted(&result), "{result:?}");
        assert_eq!(rig.handle.kills.load(Ordering::SeqCst), 0);
    }

    /// A request left for another lease is not this attempt's.
    #[test]
    fn a_request_for_another_lease_is_ignored() {
        let rig = rig(true);
        ask(&rig.watch, ReleaseMode::Now, 60_000);
        let mut other = rig.watch;
        other.lease_id = Some("l2".into());
        let stage = async {
            tokio::time::sleep(Duration::from_millis(600)).await;
            Ok::<_, StageError>(())
        };
        assert!(rt().block_on(guard(stage, Some(&other))).is_ok());
        assert_eq!(rig.handle.kills.load(Ordering::SeqCst), 0);
        assert!(steps(&other).is_empty());
    }
}
