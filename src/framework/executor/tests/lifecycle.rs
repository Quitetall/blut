// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests: A08 local lifecycle and wall-clock deadline.

// See tests.rs: the suite serializes on `TEST_LOCK` held across `.await`.
#![allow(clippy::await_holding_lock)]

use super::*;

// ── A08 local lifecycle and wall-clock deadline ─────────────────────

pub(super) struct DeadlineHang;

#[async_trait]
impl Stage for DeadlineHang {
    const NAME: &'static str = "deadline_hang";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        std::future::pending().await
    }
}

impl Compatible<LamuTrainerBackend> for DeadlineHang {}

pub(super) static DEADLINE_QUEUED_RUNS: AtomicU32 = AtomicU32::new(0);

pub(super) struct DeadlineQueued;

#[async_trait]
impl Stage for DeadlineQueued {
    const NAME: &'static str = "deadline_queued";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;

    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        DEADLINE_QUEUED_RUNS.fetch_add(1, Ordering::SeqCst);
        Ok(Counter { n: 1 })
    }
}

impl Compatible<LamuTrainerBackend> for DeadlineQueued {}

#[tokio::test]
async fn plan_deadline_interrupts_in_flight_local_stage_in_both_executors() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for parallel in [false, true] {
        let (_td, base) = fresh_ctx();
        let ctx = base.with_deadline(std::time::Duration::from_millis(20));
        let plan = Plan::<(), LamuTrainerBackend>::new("deadline", serde_json::json!({}))
            .start(DeadlineHang, EmptyArgs)
            .finish()
            .into_compiled();
        let result = tokio::time::timeout(std::time::Duration::from_secs(1), async {
            if parallel {
                ParallelExecutor::execute(plan, ctx).await
            } else {
                SequentialExecutor::execute(plan, ctx).await
            }
        })
        .await
        .expect("plan deadline must bound a non-cooperative local stage");
        assert!(
            matches!(result, Err(PlanError::DeadlineExceeded { .. })),
            "parallel={parallel}: {result:?}"
        );
    }
}

#[tokio::test]
async fn plan_deadline_interrupts_local_resource_queue_before_stage_runs() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    DEADLINE_QUEUED_RUNS.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let base = base.with_resource_limit(Resource::Cpu, 1);
    let cpu = base.resources.get(&Resource::Cpu).unwrap().clone();
    let held = cpu.acquire_owned().await.unwrap();
    let ctx = base.with_deadline(std::time::Duration::from_millis(20));
    let plan = Plan::<(), LamuTrainerBackend>::new("deadline_queue", serde_json::json!({}))
        .start(DeadlineQueued, EmptyArgs)
        .finish()
        .into_compiled();

    let result = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        ParallelExecutor::execute(plan, ctx),
    )
    .await
    .expect("resource queue must observe the plan deadline");
    drop(held);
    assert!(matches!(result, Err(PlanError::DeadlineExceeded { .. })));
    assert_eq!(DEADLINE_QUEUED_RUNS.load(Ordering::SeqCst), 0);
}

#[test]
fn local_adapter_drop_latches_one_fail_closed_terminal() {
    let cancellation = CancellationToken::new();
    let attempt = LocalExecutionAdapter::queued(1, cancellation.clone()).unwrap();
    let lifecycle = attempt.lifecycle();
    drop(attempt);
    assert!(cancellation.is_cancelled());
    let snapshot = lifecycle.snapshot();
    assert!(matches!(
        snapshot.terminal,
        Some(crate::framework::execution::ExecutionTerminal::Failed { .. })
    ));
    assert!(matches!(
        lifecycle.finish(
            snapshot.assignment.as_ref(),
            crate::framework::execution::ExecutionTerminal::Cancelled {
                reason: "late".into()
            }
        ),
        Err(crate::framework::execution::LifecycleError::AlreadyTerminal)
    ));
}

#[cfg(feature = "p2p")]
pub(super) struct MockDispatchPolicy {
    pub(super) dispatchable: &'static str,
}
#[cfg(feature = "p2p")]
impl crate::p2p::dispatch::DispatchPolicy for MockDispatchPolicy {
    // The executor asks `remote_class` (default: the stage's own declaration),
    // never this name list: `a_stage_declared_local_stays_here_whatever_the_name_list_says`
    // names a local-only stage here and checks that it does not move.
    fn is_dispatchable(&self, stage_name: &str) -> bool {
        stage_name == self.dispatchable
    }
    fn classify_stage(
        &self,
        _stage_name: &str,
        _args: &serde_json::Value,
    ) -> crate::p2p::trust::DataClass {
        crate::p2p::trust::DataClass::Public
    }
    fn select_peer(
        &self,
        _stage_name: &str,
        _resources: &crate::p2p::task::ResourceRequest,
        _data_class: crate::p2p::trust::DataClass,
        _peers: &[crate::p2p::peer::PeerInfo],
    ) -> Option<crate::p2p::peer::PeerId> {
        // Peer selection is the coordinator's async dispatch loop (p2p/
        // coordinator.rs), never called on the executor's `submit` path
        // these tests exercise.
        unimplemented!("not exercised by the executor dispatch path")
    }
    fn verify_result(
        &self,
        _result: &crate::p2p::task::TaskResult,
        _expected: Option<crate::framework::ArtifactContentId>,
        _peer_pubkey: &ed25519_dalek::VerifyingKey,
    ) -> crate::p2p::dispatch::DispatchVerdict {
        unimplemented!("not exercised by the executor dispatch path")
    }
}

#[cfg(feature = "p2p")]
pub(super) static DISPATCHABLE_LOCAL_RUNS: AtomicU32 = AtomicU32::new(0);

#[cfg(feature = "p2p")]
pub(super) struct DispatchableStage;
#[cfg(feature = "p2p")]
#[async_trait]
impl Stage for DispatchableStage {
    const NAME: &'static str = "dispatchable_thing";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Cpu];
    type Input = ();
    type Output = Counter;
    type Args = EmptyArgs;
    async fn run(
        &self,
        _ctx: &StageContext,
        _input: (),
        _args: &EmptyArgs,
    ) -> Result<Counter, StageError> {
        DISPATCHABLE_LOCAL_RUNS.fetch_add(1, Ordering::SeqCst);
        // Distinct from `succeed_with` below: if the executor ever fell
        // through to running this LOCALLY instead of honouring the
        // dispatch, this value makes that wiring bug obvious.
        Ok(Counter { n: 999 })
    }
    fn placement(&self, _args: &EmptyArgs) -> crate::framework::stage::StagePlacement {
        crate::framework::stage::StagePlacement::remote(
            crate::framework::execution::DataClassification::Public,
        )
    }
}
#[cfg(feature = "p2p")]
impl Compatible<LamuTrainerBackend> for DispatchableStage {}

#[cfg(feature = "p2p")]
pub(super) enum CanonicalAdapterOutcome {
    Succeeded(Counter),
    Unavailable,
    Failed,
}

#[cfg(feature = "p2p")]
pub(super) struct MockExecutionAdapter {
    pub(super) outcome: CanonicalAdapterOutcome,
    pub(super) submit_count: Arc<AtomicU32>,
}

#[cfg(feature = "p2p")]
pub(super) struct MockExecutionHandle {
    pub(super) snapshot: crate::framework::execution::ExecutionSnapshot,
}

/// Where [`MockExecutionAdapter`] says it ran a stage: a mesh peer whose
/// advert names its host and node identity.
#[cfg(feature = "p2p")]
pub(super) fn mock_placement() -> crate::framework::execution::ExecutionPlacement {
    crate::framework::execution::ExecutionPlacement::new("p2p")
        .with_host("desk")
        .with_node("node-desk")
}

#[cfg(feature = "p2p")]
#[async_trait]
impl crate::framework::execution::ExecutionHandle for MockExecutionHandle {
    async fn snapshot(
        &self,
    ) -> Result<
        crate::framework::execution::ExecutionSnapshot,
        crate::framework::execution::ExecutionFailure,
    > {
        Ok(self.snapshot.clone())
    }

    async fn cancel(&self) -> Result<(), crate::framework::execution::ExecutionFailure> {
        Ok(())
    }

    fn placement(&self) -> Option<crate::framework::execution::ExecutionPlacement> {
        Some(mock_placement())
    }
}

#[cfg(feature = "p2p")]
#[async_trait]
impl crate::framework::execution::ExecutionAdapter for MockExecutionAdapter {
    fn mode(&self) -> crate::framework::execution::ExecutionMode {
        crate::framework::execution::ExecutionMode::P2p
    }

    async fn submit(
        &self,
        request: crate::framework::execution::ExecutionRequest,
    ) -> Result<
        Box<dyn crate::framework::execution::ExecutionHandle>,
        crate::framework::execution::ExecutionFailure,
    > {
        self.submit_count.fetch_add(1, Ordering::SeqCst);
        let counter = match &self.outcome {
            CanonicalAdapterOutcome::Succeeded(counter) => counter,
            CanonicalAdapterOutcome::Unavailable => {
                return Err(crate::framework::execution::ExecutionFailure::unavailable(
                    "no mock peer",
                ));
            }
            CanonicalAdapterOutcome::Failed => {
                return Err(crate::framework::execution::ExecutionFailure::new(
                    crate::framework::execution::ExecutionFailureKind::Stage,
                    "REMOTE_TEST_FAILURE",
                    "remote execution adapter failed",
                ));
            }
        };
        let output = ErasedArtifact::from_typed(counter).unwrap();
        let stored = capture(
            &DispatchableStage,
            output,
            std::path::Path::new("."),
            ArtifactRole::Output,
            request.expected_content_id,
        )
        .unwrap();
        let lifecycle = crate::framework::execution::ExecutionLifecycle::new(
            crate::framework::execution::ExecutionMode::P2p,
        );
        let assignment = crate::framework::execution::Assignment::new("mock-peer", 1);
        lifecycle
            .transition(
                crate::framework::execution::ExecutionPhase::Assigned,
                Some(assignment.clone()),
            )
            .unwrap();
        lifecycle
            .transition(crate::framework::execution::ExecutionPhase::Running, None)
            .unwrap();
        lifecycle
            .finish(
                Some(&assignment),
                crate::framework::execution::ExecutionTerminal::Succeeded {
                    artifact: crate::framework::execution::ExecutionArtifact {
                        content_id: stored.manifest.content_id,
                        stored: Some(stored),
                    },
                    wall_time_ms: 1,
                },
            )
            .unwrap();
        Ok(Box::new(MockExecutionHandle {
            snapshot: lifecycle.snapshot(),
        }))
    }
}

#[cfg(feature = "p2p")]
#[tokio::test]
async fn canonical_execution_adapter_returns_validated_artifact_through_run_node() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (td, base) = fresh_ctx();
    let base = base.with_resource_limit(Resource::Cpu, 1);
    let held_local_cpu = base
        .resources
        .get(&Resource::Cpu)
        .expect("CPU admission semaphore")
        .clone()
        .acquire_owned()
        .await
        .unwrap();
    let submit_count = Arc::new(AtomicU32::new(0));
    let adapter = Arc::new(MockExecutionAdapter {
        outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
        submit_count: submit_count.clone(),
    });
    let policy = Arc::new(MockDispatchPolicy {
        dispatchable: "dispatchable_thing",
    });
    let ctx = base.with_execution_adapter(policy, adapter);
    let plan = Plan::<(), LamuTrainerBackend>::new("a08_success", serde_json::json!({}))
        .start(DispatchableStage, EmptyArgs)
        .finish()
        .into_compiled();

    let result = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        ParallelExecutor::execute(plan, ctx),
    )
    .await
    .expect("remote execution must not wait for local CPU admission")
    .unwrap();
    drop(held_local_cpu);
    let output: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(
        output.n, 42,
        "remote artifact must survive common promotion"
    );
    assert_eq!(submit_count.load(Ordering::SeqCst), 1);
    // Where the adapter placed it reaches the status log with the peer's
    // node identity, so the history attributes the run to it (PT-EST).
    let body = std::fs::read_to_string(td.path().join("status.jsonl")).unwrap();
    let placed: Vec<serde_json::Value> = body
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["kind"] == "stage_placed")
        .collect();
    assert_eq!(placed.len(), 1, "{body}");
    assert_eq!(placed[0]["target"], "p2p", "{body}");
    assert_eq!(placed[0]["host"], "desk", "{body}");
    assert_eq!(placed[0]["node"], "node-desk", "{body}");
}

#[cfg(feature = "p2p")]
#[tokio::test]
async fn unavailable_canonical_adapter_falls_back_before_local_work_starts() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, base) = fresh_ctx();
    let submit_count = Arc::new(AtomicU32::new(0));
    let adapter = Arc::new(MockExecutionAdapter {
        outcome: CanonicalAdapterOutcome::Unavailable,
        submit_count: submit_count.clone(),
    });
    let policy = Arc::new(MockDispatchPolicy {
        dispatchable: "dispatchable_thing",
    });
    let ctx = base.with_execution_adapter(policy, adapter);
    let plan = Plan::<(), LamuTrainerBackend>::new("a08_fallback", serde_json::json!({}))
        .start(DispatchableStage, EmptyArgs)
        .finish()
        .into_compiled();

    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    let output: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(output.n, 999, "unassigned work must retain local fallback");
    assert_eq!(submit_count.load(Ordering::SeqCst), 1);
}

#[cfg(feature = "p2p")]
#[tokio::test]
async fn canonical_adapter_failure_fails_the_plan() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let (_td, base) = fresh_ctx();
    let submit_count = Arc::new(AtomicU32::new(0));
    let adapter = Arc::new(MockExecutionAdapter {
        outcome: CanonicalAdapterOutcome::Failed,
        submit_count: submit_count.clone(),
    });
    let policy = Arc::new(MockDispatchPolicy {
        dispatchable: "dispatchable_thing",
    });
    let ctx = base.with_execution_adapter(policy, adapter);
    let plan = Plan::<(), LamuTrainerBackend>::new("a08_failure", serde_json::json!({}))
        .start(DispatchableStage, EmptyArgs)
        .finish()
        .into_compiled();

    let result = ParallelExecutor::execute(plan, ctx).await;
    match result {
        Err(PlanError::StageFailed { stage, source, .. }) => {
            assert_eq!(stage, "dispatchable_thing");
            assert!(
                source
                    .to_string()
                    .contains("remote execution adapter failed")
            );
        }
        other => panic!("remote adapter failure must fail the plan: {other:?}"),
    }
    assert_eq!(submit_count.load(Ordering::SeqCst), 1);
}

/// `--launcher p2p` and `cloud` ran every stage on this machine: no command
/// installed an execution adapter, and the executor ran the plan locally
/// anyway. k8s is a whole-plan submission and never runs in-process. Each is
/// refused before any stage runs, by both executors.
#[tokio::test]
async fn a_placement_with_no_way_to_run_there_runs_nothing_here() {
    use crate::config::launcher::LaunchTarget;
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for (target, expected) in [
        (
            LaunchTarget::P2P,
            "--launcher p2p cannot place a plan executed without an execution adapter",
        ),
        (
            LaunchTarget::Cloud,
            "--launcher cloud cannot place a plan executed without an execution adapter",
        ),
        (LaunchTarget::K8s, "kubectl apply"),
    ] {
        for parallel in [false, true] {
            MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
            let (_td, ctx) = fresh_ctx();
            let ctx = ctx.with_launch_target(target);
            let plan = Plan::<(), LamuTrainerBackend>::new("unplaced", serde_json::json!({}))
                .start(MakeOne, EmptyArgs)
                .finish()
                .into_compiled();
            let result = if parallel {
                ParallelExecutor::execute(plan, ctx).await
            } else {
                SequentialExecutor::execute(plan, ctx).await
            };
            let err = match result {
                Err(PlanError::Other(message)) => message,
                other => panic!("{target:?} (parallel={parallel}) must be refused: {other:?}"),
            };
            assert!(
                err.contains(expected),
                "{target:?} (parallel={parallel}): {err}"
            );
            assert_eq!(
                MAKE_RUN_COUNT.load(Ordering::SeqCst),
                0,
                "{target:?} (parallel={parallel}): the stage ran on this machine"
            );
        }
    }
}

/// With an execution adapter installed, a p2p or cloud placement is the
/// library path the refusal points at, and is not refused.
#[cfg(feature = "p2p")]
#[tokio::test]
async fn a_remote_placement_with_an_execution_adapter_runs_through_it() {
    use crate::config::launcher::LaunchTarget;
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for target in [LaunchTarget::P2P, LaunchTarget::Cloud] {
        let (_td, base) = fresh_ctx();
        let submit_count = Arc::new(AtomicU32::new(0));
        let adapter = Arc::new(MockExecutionAdapter {
            outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
            submit_count: submit_count.clone(),
        });
        let policy = Arc::new(MockDispatchPolicy {
            dispatchable: "dispatchable_thing",
        });
        let ctx = base
            .with_launch_target(target)
            .with_execution_adapter(policy, adapter);
        let plan = Plan::<(), LamuTrainerBackend>::new("adapter_placed", serde_json::json!({}))
            .start(DispatchableStage, EmptyArgs)
            .finish()
            .into_compiled();
        let result = ParallelExecutor::execute(plan, ctx)
            .await
            .unwrap_or_else(|e| panic!("{target:?} with an adapter: {e}"));
        let output: Counter = result.final_output.unwrap().into_typed().unwrap();
        assert_eq!(output.n, 42, "{target:?}: the adapter's output");
        assert_eq!(submit_count.load(Ordering::SeqCst), 1, "{target:?}");
    }
}

/// `--launcher p2p` with no peer able to take an eligible stage fails that
/// stage. It used to run it here with a warning: the silent local run the
/// placement exists to prevent. The local fallback stays for library callers
/// that installed an adapter without asking for a remote placement
/// (`unavailable_canonical_adapter_falls_back_before_local_work_starts`).
#[cfg(feature = "p2p")]
#[tokio::test]
async fn no_peer_under_launcher_p2p_fails_the_stage_and_runs_nothing_here() {
    use crate::config::launcher::LaunchTarget;
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    for parallel in [false, true] {
        DISPATCHABLE_LOCAL_RUNS.store(0, Ordering::SeqCst);
        let (_td, base) = fresh_ctx();
        let submit_count = Arc::new(AtomicU32::new(0));
        let adapter = Arc::new(MockExecutionAdapter {
            outcome: CanonicalAdapterOutcome::Unavailable,
            submit_count: submit_count.clone(),
        });
        let policy = Arc::new(MockDispatchPolicy {
            dispatchable: "dispatchable_thing",
        });
        let ctx = base
            .with_launch_target(LaunchTarget::P2P)
            .with_execution_adapter(policy, adapter);
        let plan = Plan::<(), LamuTrainerBackend>::new("no_peer", serde_json::json!({}))
            .start(DispatchableStage, EmptyArgs)
            .finish()
            .into_compiled();
        let result = if parallel {
            ParallelExecutor::execute(plan, ctx).await
        } else {
            SequentialExecutor::execute(plan, ctx).await
        };
        match result {
            Err(PlanError::StageFailed { stage, source, .. }) => {
                assert_eq!(stage, "dispatchable_thing");
                assert!(source.to_string().contains("no mock peer"), "{source}");
            }
            other => panic!("parallel={parallel}: no peer must fail the run: {other:?}"),
        }
        assert_eq!(
            submit_count.load(Ordering::SeqCst),
            1,
            "parallel={parallel}"
        );
        assert_eq!(
            DISPATCHABLE_LOCAL_RUNS.load(Ordering::SeqCst),
            0,
            "parallel={parallel}: the eligible stage ran on this machine"
        );
    }
}

/// Eligibility is the stage's declaration, not a name list: a stage that does
/// not declare it may leave runs here under `--launcher p2p`, even when the
/// policy's name list names it, and the adapter never sees it.
#[cfg(feature = "p2p")]
#[tokio::test]
async fn a_stage_declared_local_stays_here_whatever_the_name_list_says() {
    use crate::config::launcher::LaunchTarget;
    let _g = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    MAKE_RUN_COUNT.store(0, Ordering::SeqCst);
    let (_td, base) = fresh_ctx();
    let submit_count = Arc::new(AtomicU32::new(0));
    let adapter = Arc::new(MockExecutionAdapter {
        outcome: CanonicalAdapterOutcome::Succeeded(Counter { n: 42 }),
        submit_count: submit_count.clone(),
    });
    let policy = Arc::new(MockDispatchPolicy {
        dispatchable: "make_one",
    });
    let ctx = base
        .with_launch_target(LaunchTarget::P2P)
        .with_execution_adapter(policy, adapter);
    let plan = Plan::<(), LamuTrainerBackend>::new("declared_local", serde_json::json!({}))
        .start(MakeOne, EmptyArgs)
        .finish()
        .into_compiled();
    let result = ParallelExecutor::execute(plan, ctx).await.unwrap();
    let output: Counter = result.final_output.unwrap().into_typed().unwrap();
    assert_eq!(output.n, 1, "the local stage's own output");
    assert_eq!(MAKE_RUN_COUNT.load(Ordering::SeqCst), 1, "ran here, once");
    assert_eq!(
        submit_count.load(Ordering::SeqCst),
        0,
        "a local-only stage never reaches the adapter"
    );
}
