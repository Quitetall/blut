// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Executor tests for the general-runner foundation (FND): the host-admission
//! hook, the node scope and StageContext fields it fills, the host GPU grant,
//! the speculative pre-acquire decline and the cache-extras key folding.

// The tests serialize on one std Mutex held across `.await`, as
// executor_tests.rs does; it is never contended by real async work.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostLease, HostVerdict};
use crate::framework::artifact::Artifact;
use crate::framework::stage::Stage;
use async_trait::async_trait;
use blut_types::admission::{HoldReason, NodeResources, QueueClass, ResourceNeeds};
use serde::{Deserialize, Serialize};
use std::path::Path;

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "fnd-test.tag";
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
struct NoArgs {
    /// Distinguishes otherwise identical nodes, so neither is a cache hit of
    /// the other.
    #[serde(default)]
    id: u32,
}

/// What a probe stage saw in its context.
#[derive(Clone, Debug, PartialEq)]
struct Seen {
    node_idx: u32,
    needs: Option<ResourceNeeds>,
    class: QueueClass,
    scope_node: Option<u32>,
    scope_class: Option<QueueClass>,
    job_id: Option<String>,
    gpu_devices: Vec<usize>,
    device_index: Option<usize>,
    stage_dir: PathBuf,
}

static SEEN: std::sync::Mutex<Vec<Seen>> = std::sync::Mutex::new(Vec::new());

fn record(ctx: &StageContext) {
    let scope = crate::jobs::current_node_scope();
    SEEN.lock().unwrap().push(Seen {
        node_idx: ctx.node_idx,
        needs: ctx.needs.clone(),
        class: ctx.class,
        scope_node: scope.as_ref().map(|s| s.node_idx),
        scope_class: scope.as_ref().map(|s| s.class),
        job_id: crate::jobs::current_job_id(),
        gpu_devices: ctx.gpu_devices.clone(),
        device_index: ctx.device_index,
        stage_dir: ctx.stage_dir.clone(),
    });
}

fn take_seen() -> Vec<Seen> {
    std::mem::take(&mut *SEEN.lock().unwrap())
}

struct Probe;
#[async_trait]
impl Stage for Probe {
    const NAME: &'static str = "fnd_probe";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, ctx: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
        record(ctx);
        Ok(Tag(ctx.node_idx))
    }
}

struct GpuProbe;
#[async_trait]
impl Stage for GpuProbe {
    const NAME: &'static str = "fnd_gpu_probe";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[Resource::Gpu];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, ctx: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
        record(ctx);
        Ok(Tag(ctx.node_idx))
    }
}

/// A host layer that admits at once, granting `devices`, and records every
/// node it was asked about.
#[derive(Debug, Default)]
struct AdmitAll {
    devices: Vec<u32>,
    asked: std::sync::Mutex<Vec<(String, u32, ResourceNeeds, QueueClass)>>,
}

impl HostAdmission for AdmitAll {
    fn name(&self) -> &str {
        "admit-all"
    }
    fn try_admit(&self, q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        self.asked
            .lock()
            .unwrap()
            .push((q.job_id.clone(), q.node_idx, q.needs.clone(), q.class));
        let mut lease = HostLease::new("admit-all");
        if !self.devices.is_empty() {
            lease = lease.with_grant(NodeResources::new().with_gpu_devices(self.devices.clone()));
        }
        HostVerdict::Admit(lease)
    }
}

fn stage<S: Stage>(s: S) -> (Arc<dyn StageDyn>, serde_json::Value) {
    (Arc::new(s), serde_json::json!({}))
}

#[tokio::test]
async fn node_needs_class_and_scope_reach_the_stage() {
    let _g = lock();
    take_seen();
    let td = tempfile::tempdir().unwrap();
    let job_dir = td.path().join("job-fnd-1");
    std::fs::create_dir_all(&job_dir).unwrap();
    let mut plan = CompiledPlan::from_erased_graph(
        "fnd-scope",
        serde_json::Value::Null,
        vec![
            (
                Arc::new(Probe) as Arc<dyn StageDyn>,
                serde_json::json!({ "id": 0 }),
            ),
            (
                Arc::new(Probe) as Arc<dyn StageDyn>,
                serde_json::json!({ "id": 1 }),
            ),
        ],
        vec![],
    )
    .unwrap();
    let needs = ResourceNeeds::new()
        .with_cpu_millis(2000)
        .with_ram_bytes(1 << 30);
    plan.nodes[1].control.needs = Some(needs.clone());
    let host = Arc::new(AdmitAll::default());
    let mut ctx = ExecCtx::new(job_dir.clone())
        .with_class(QueueClass::Batch)
        .with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    ctx.dag_optimizer = None;
    SequentialExecutor::execute(plan, ctx).await.unwrap();

    let mut seen = take_seen();
    seen.sort_by_key(|s| s.node_idx);
    assert_eq!(seen.len(), 2);
    for s in &seen {
        assert_eq!(s.class, QueueClass::Batch);
        assert_eq!(s.scope_node, Some(s.node_idx));
        assert_eq!(s.scope_class, Some(QueueClass::Batch));
        assert_eq!(s.job_id.as_deref(), Some("job-fnd-1"));
    }
    assert_eq!(seen[0].needs, None, "a node without needs declares none");
    assert_eq!(seen[1].needs, Some(needs.clone()));

    let asked = host.asked.lock().unwrap().clone();
    assert_eq!(asked.len(), 2, "every node is asked of the host: {asked:?}");
    for (job, _, _, class) in &asked {
        assert_eq!(job, "job-fnd-1");
        assert_eq!(*class, QueueClass::Batch);
    }
    let declared = asked.iter().find(|(_, idx, _, _)| *idx == 1).unwrap();
    assert_eq!(
        declared.2, needs,
        "declared needs are what the host is asked"
    );
}

#[tokio::test]
async fn the_host_grant_picks_the_gpu_device() {
    let _g = lock();
    take_seen();
    let td = tempfile::tempdir().unwrap();
    let plan = CompiledPlan::from_erased_graph(
        "fnd-gpu",
        serde_json::Value::Null,
        vec![stage(GpuProbe)],
        vec![],
    )
    .unwrap();
    let host = Arc::new(AdmitAll {
        devices: vec![1],
        ..Default::default()
    });
    let ctx = ExecCtx::new(td.path().to_path_buf())
        .with_host_admission(Some(host as Arc<dyn HostAdmission>));
    SequentialExecutor::execute(plan, ctx).await.unwrap();
    let seen = take_seen();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].gpu_devices, vec![1]);
    assert_eq!(seen[0].device_index, Some(1));
}

// ── Speculative pre-acquire declines under host admission ─────────────

static GUARDED_STARTED: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// Holds its decision until the guarded stage has started (speculatively),
/// or for at most two seconds.
struct HeldDecision;
#[async_trait]
impl Stage for HeldDecision {
    const NAME: &'static str = "fnd_held_decision";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    type Input = ();
    type Output = BranchDecision;
    type Args = NoArgs;
    async fn run(
        &self,
        ctx: &StageContext,
        _: (),
        _: &NoArgs,
    ) -> Result<BranchDecision, StageError> {
        tokio::select! {
            _ = GUARDED_STARTED.notified() => {}
            _ = tokio::time::sleep(std::time::Duration::from_secs(2)) => {}
            _ = ctx.cancel.cancelled() => return Err(StageError::Cancelled),
        }
        Ok(BranchDecision { value: true })
    }
}

struct SpecSource;
#[async_trait]
impl Stage for SpecSource {
    const NAME: &'static str = "fnd_spec_source";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const SPECULATION_SAFE: bool = true;
    type Input = ();
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Tag, StageError> {
        Ok(Tag(41))
    }
}

struct SpecGuarded;
#[async_trait]
impl Stage for SpecGuarded {
    const NAME: &'static str = "fnd_spec_guarded";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const SPECULATION_SAFE: bool = true;
    type Input = Tag;
    type Output = Tag;
    type Args = NoArgs;
    async fn run(&self, ctx: &StageContext, input: Tag, _: &NoArgs) -> Result<Tag, StageError> {
        record(ctx);
        GUARDED_STARTED.notify_one();
        Ok(Tag(input.0 + 1))
    }
}

fn speculation_plan() -> CompiledPlan {
    let mut plan = CompiledPlan::from_erased_graph(
        "fnd-speculation",
        serde_json::Value::Null,
        vec![stage(HeldDecision), stage(SpecSource), stage(SpecGuarded)],
        vec![(1, 2)],
    )
    .unwrap();
    plan.condition_gates
        .push(crate::framework::plan::CompiledConditionGate {
            condition: 0,
            target: 2,
            when: true,
        });
    plan.nodes[2].pure = true;
    plan
}

fn speculation_ctx(job_dir: PathBuf) -> ExecCtx {
    let mut optimizer = crate::framework::dag_opt::DagOptimizer::new();
    optimizer.speculative_execution = true;
    let mut ctx = ExecCtx::new(job_dir).with_max_in_flight(2);
    ctx.dag_optimizer = Some(optimizer);
    ctx
}

fn guarded_ran_speculatively(seen: &[Seen]) -> bool {
    seen.iter()
        .any(|s| s.stage_dir.to_string_lossy().contains(".speculation"))
}

#[tokio::test]
async fn speculative_pre_acquire_declines_under_host_admission() {
    let _g = lock();

    // Without host admission the guarded target runs speculatively: this is
    // what the second case must not do.
    take_seen();
    let td = tempfile::tempdir().unwrap();
    ParallelExecutor::execute(speculation_plan(), speculation_ctx(td.path().join("plain")))
        .await
        .unwrap();
    assert!(
        guarded_ran_speculatively(&take_seen()),
        "the fixture must speculate without host admission"
    );

    let host = Arc::new(AdmitAll::default());
    let ctx = speculation_ctx(td.path().join("hosted"))
        .with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    ParallelExecutor::execute(speculation_plan(), ctx)
        .await
        .unwrap();
    let seen = take_seen();
    assert_eq!(seen.len(), 1, "the guarded target ran once: {seen:?}");
    assert!(
        !guarded_ran_speculatively(&seen),
        "no speculative lease bypasses the host: {seen:?}"
    );
    let mut asked: Vec<u32> = host
        .asked
        .lock()
        .unwrap()
        .iter()
        .map(|(_, idx, _, _)| *idx)
        .collect();
    asked.sort_unstable();
    asked.dedup();
    assert_eq!(
        asked.len(),
        3,
        "every node went through the host: {asked:?}"
    );
}

#[test]
fn empty_cache_extras_keep_the_node_cache_key() {
    let plan = CompiledPlan::from_erased_graph(
        "fnd-key",
        serde_json::Value::Null,
        vec![stage(Probe)],
        vec![],
    )
    .unwrap();
    let node = &plan.nodes[0];
    let input_hash = ContentHash::of_bytes(b"input");
    let canon = crate::framework::invocation_identity::extend_canon_args(
        &node.canon_args,
        &crate::framework::invocation_identity::NodeCacheExtras::new(),
    );
    let rekeyed = CacheHandle::key_for_canon_bytes_partitioned(
        node.stage.name(),
        node.stage.schema(),
        input_hash,
        &canon,
        &node_code_sha(node.stage.as_ref()),
        node.partition.as_ref(),
        node.seed,
    );
    assert_eq!(rekeyed, node_cache_key(node, input_hash));

    let extended = crate::framework::invocation_identity::extend_canon_args(
        &node.canon_args,
        &crate::framework::invocation_identity::NodeCacheExtras::new().with_env("CC", "digest"),
    );
    let changed = CacheHandle::key_for_canon_bytes_partitioned(
        node.stage.name(),
        node.stage.schema(),
        input_hash,
        &extended,
        &node_code_sha(node.stage.as_ref()),
        node.partition.as_ref(),
        node.seed,
    );
    assert_ne!(changed, node_cache_key(node, input_hash));
}
