// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! #233: a host layer that withdraws a node from outside
//! ([`HostVerdict::Cancel`], a superseded ticket) ends the plan cancelled,
//! not failed, and never runs the node.

use super::*;
use crate::broker::host_admission::{AdmissionQuery, HostAdmission, HostVerdict};
use crate::framework::stage::Stage;
use async_trait::async_trait;
use blut_types::admission::{HoldReason, ResourceNeeds};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU32, Ordering};

static RAN: AtomicU32 = AtomicU32::new(0);

#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
struct NoArgs {}

struct Never;
#[async_trait]
impl Stage for Never {
    const NAME: &'static str = "pol_ledger_never";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = ();
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<(), StageError> {
        RAN.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

/// Answers every ask with a supersede withdrawal; counts withdrawals.
#[derive(Debug, Default)]
struct Superseded {
    withdrawn: AtomicU32,
}

impl HostAdmission for Superseded {
    fn name(&self) -> &str {
        "superseded"
    }
    fn try_admit(&self, _q: &AdmissionQuery, _prior: &[HoldReason]) -> HostVerdict {
        HostVerdict::Cancel("host ledger: superseded: b (generation 2) replaces a".into())
    }
    fn withdraw(&self, _q: &AdmissionQuery) {
        self.withdrawn.fetch_add(1, Ordering::SeqCst);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_superseded_node_ends_the_plan_cancelled() {
    let td = tempfile::tempdir().unwrap();
    let mut plan = CompiledPlan::from_erased_graph(
        "pol-ledger-superseded",
        serde_json::Value::Null,
        vec![(Arc::new(Never) as Arc<dyn StageDyn>, serde_json::json!({}))],
        vec![],
    )
    .unwrap();
    plan.nodes[0].control.needs = Some(ResourceNeeds::new().with_cpu_millis(1000));
    let job_dir = td.path().join("job-pol-ledger");
    std::fs::create_dir_all(&job_dir).unwrap();
    let mut ctx = ExecCtx::new(job_dir).with_resource_limit(Resource::Cpu, 2);
    ctx.dag_optimizer = None;
    let host = Arc::new(Superseded::default());
    let ctx = ctx.with_host_admission(Some(host.clone() as Arc<dyn HostAdmission>));
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        ParallelExecutor::execute(plan, ctx),
    )
    .await
    .expect("the plan ends");
    assert!(
        matches!(result, Err(PlanError::Cancelled)),
        "{:?}",
        result.err()
    );
    assert_eq!(RAN.load(Ordering::SeqCst), 0, "the node never runs");
    assert_eq!(host.withdrawn.load(Ordering::SeqCst), 1);
}
