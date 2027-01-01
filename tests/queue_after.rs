// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `--after JOB` (S3-after, docs/HOST_SCHEDULING.md): a ticket waits, keeping
//! its place and reserving nothing, until the jobs it names have finished.
//!
//! The ledger cases go through `broker::ledger::admission`, with the jobs
//! they wait for written straight into the jobs dir; the launch cases go
//! through `blut::cli::run_from` (`plan run --after`). Every case points the
//! admission dir, the broker config and the XDG, job and registry dirs at a
//! temp dir and sets `[queue].capacity`, so nothing reads this host.
//!
//! Unix only: the state directories are pinned through XDG variables, which
//! Windows does not read, and job liveness is probed only on Unix.
#![cfg(unix)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use blut::broker::host_admission::{AdmissionQuery, HostAdmission, HostVerdict};
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Catalog, Cookbook};
use blut::framework::error::StageError;
use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::recipes::recipe::RecipeDef;
use blut_types::admission::{HoldKind, HoldReason, QueueClass};
use blut_types::queue::QueueEntryState;
use blut_types::sched::TicketMeta;
use serde::{Deserialize, Serialize};

/// One test at a time: the cases share the process environment.
static TEST_LOCK: Mutex<()> = Mutex::new(());

const HOST: &str = "[queue]\ncapacity = { cpu = 4, ram = \"16G\", gpu = 0 }\n";

/// Holds the test lock and points every state directory and the broker
/// config into a temp dir, restoring the environment on drop.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(String, Option<std::ffi::OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.dir.path().to_path_buf();
        for (key, sub) in [
            ("BLUT_ADMISSION_DIR", "admission"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("BLUT_EXP_STATE_DIR", "exp-state"),
            ("BLUT_EXP_DIR", "exp"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
            ("HOME", "home"),
        ] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
            sandbox.set(key, root.join(sub));
        }
        sandbox.set("BLUT_REGISTRY_DB", root.join("registry.db"));
        sandbox.set("BLUT_BROKER_CONFIG", root.join("broker.toml"));
        sandbox.set("BLUT_BOOT_ID", "boot-1");
        sandbox.set("BLUT_SYSTEMCTL", root.join("no-systemctl"));
        sandbox.set("BLUT_SYSTEMD_RUN", root.join("no-systemd-run"));
        sandbox.set("BLUT_NO_CONTAIN", "1");
        sandbox.set("CUDA_VISIBLE_DEVICES", "");
        std::fs::write(root.join("broker.toml"), with_admission(HOST)).unwrap();
        sandbox
    }

    fn set(&mut self, key: &str, value: impl AsRef<std::ffi::OsStr>) {
        if !self.saved.iter().any(|(k, _)| k == key) {
            self.saved.push((key.to_string(), std::env::var_os(key)));
        }
        // SAFETY: TEST_LOCK serializes every env mutation in this binary.
        unsafe { std::env::set_var(key, value) };
    }

    fn path(&self) -> &Path {
        self.dir.path()
    }

    /// A fresh ledger layer, as one blut process builds it.
    fn ledger(&self) -> Arc<dyn HostAdmission> {
        let cfg = blut::config::broker::load().expect("broker.toml parses");
        blut::broker::ledger::admission(&cfg).expect("a broker.toml enables the ledger")
    }

    /// Job `id` with `state` on disk and, when it was launched `--after`
    /// others, those in its `launch.json`.
    fn job(&self, id: &str, state: &str, after: &[&str]) {
        let dir = self.path().join("jobs").join(id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("state"), state).unwrap();
        if !after.is_empty() {
            let launch =
                serde_json::json!({"schema": "blut.launch/v1", "ticket": {"after": after}});
            std::fs::write(dir.join("launch.json"), launch.to_string()).unwrap();
        }
    }

    /// The jobs `plan run` created, oldest first.
    fn launched(&self) -> Vec<String> {
        let mut ids: Vec<String> = std::fs::read_dir(self.path().join("jobs"))
            .unwrap()
            .flatten()
            .filter(|e| e.path().is_dir())
            .map(|e| e.file_name().into_string().unwrap())
            .collect();
        ids.sort();
        ids
    }

    /// The `events.jsonl` records of `kind`.
    fn events(&self, kind: &str) -> Vec<serde_json::Value> {
        let path = self.path().join("admission").join("events.jsonl");
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .filter(|event| event["event"] == kind)
            .collect()
    }

    /// Write `spec` running `stage` and return its path.
    fn spec(&self, name: &str, stage: &str) -> PathBuf {
        let spec = PlanSpec {
            name: name.into(),
            nodes: vec![SpecNode::new(stage, serde_json::json!({}))],
            edges: Vec::new(),
            expansions: Vec::new(),
            condition_gates: Vec::new(),
            version: PLAN_SPEC_VERSION,
        };
        let path = self.path().join(format!("{name}.json"));
        std::fs::write(&path, serde_json::to_vec(&spec).unwrap()).unwrap();
        path
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_LOCK is still held (dropped after this body).
            unsafe {
                match value {
                    Some(v) => std::env::set_var(&key, v),
                    None => std::env::remove_var(&key),
                }
            }
        }
    }
}

fn query(job: &str, needs: &str, after: &[&str]) -> AdmissionQuery {
    AdmissionQuery::new(job, 0, "toy")
        .with_needs(needs.parse().expect("needs parse"))
        .with_class(QueueClass::Batch)
        .with_meta(TicketMeta::new().with_after(after.iter().map(|s| s.to_string()).collect()))
}

fn verdict(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> HostVerdict {
    ledger.enqueue(q);
    ledger.try_admit(q, &[])
}

/// Poll once, expecting a hold, and return the dependency holds the ticket
/// records (what `queue status` shows). A dependency hold is an external one
/// the ticket keeps its place with, and the ledger's own: the verdict (the
/// node's `stage_held`) carries the same ones.
fn holds(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> Vec<HoldReason> {
    let said: Vec<HoldReason> = match verdict(ledger, q) {
        HostVerdict::Hold(holds) => holds
            .into_iter()
            .filter(|h| h.kind == HoldKind::Dependency)
            .collect(),
        other => panic!("expected {} held, got {other:?}", q.job_id),
    };
    let entries = blut::broker::ledger::queue_entries().unwrap();
    let ticket = entries
        .iter()
        .find(|e| e.job_id == q.job_id)
        .unwrap_or_else(|| panic!("no ticket of {}: {entries:?}", q.job_id));
    let recorded: Vec<HoldReason> = ticket
        .holds
        .iter()
        .filter(|h| h.kind == HoldKind::Dependency)
        .cloned()
        .collect();
    assert_eq!(said, recorded, "the verdict says what the ticket records");
    recorded
}

fn refusal(ledger: &Arc<dyn HostAdmission>, q: &AdmissionQuery) -> String {
    match verdict(ledger, q) {
        HostVerdict::Refuse(message) => message,
        other => panic!("expected {} refused, got {other:?}", q.job_id),
    }
}

/// The waiting job ids `queue_entries` lists, in queue order.
fn waiting() -> Vec<String> {
    blut::broker::ledger::queue_entries()
        .unwrap()
        .into_iter()
        .filter(|e| e.state == QueueEntryState::Waiting)
        .map(|e| e.job_id)
        .collect()
}

// ── Ledger cases ────────────────────────────────────────────────────────

#[test]
fn held_while_the_dependency_runs_admitted_once_it_is_done_refused_when_it_failed() {
    let sb = Sandbox::new();
    let ledger = sb.ledger();
    sb.job("A", "running", &[]);
    let b = query("B", "cpu=1", &["A"]);
    let held = holds(&ledger, &b);
    assert_eq!(held.len(), 1, "{held:?}");
    assert_eq!(held[0].rule, "after:A");
    assert_eq!(held[0].kind, HoldKind::Dependency);
    // Still held at the next poll while A runs.
    assert_eq!(holds(&ledger, &b)[0].rule, "after:A");

    sb.job("A", "done", &[]);
    // The executor hands back the last verdict's holds: the stale
    // `after:A` must not keep B waiting.
    match ledger.try_admit(&b, &held) {
        HostVerdict::Admit(lease) => drop(lease),
        other => panic!("B is admitted at the next poll after A is done: {other:?}"),
    }

    sb.job("F", "running", &[]);
    let c = query("C", "cpu=1", &["F"]);
    holds(&ledger, &c);
    sb.job("F", "failed", &[]);
    let message = match ledger.try_admit(&c, &[]) {
        HostVerdict::Refuse(message) => message,
        other => panic!("C is refused once F failed: {other:?}"),
    };
    assert!(message.contains("dependency F failed"), "{message}");
    assert!(waiting().is_empty(), "the refused ticket is withdrawn");
    let events = sb.events("after_failed");
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0]["dependency"], "F");
    assert_eq!(events[0]["state"], "failed");

    sb.job("X", "cancelled", &[]);
    let message = refusal(&ledger, &query("D", "cpu=1", &["X"]));
    assert!(
        message.contains("dependency X failed (cancelled)"),
        "{message}"
    );
    assert_eq!(sb.events("after_failed").len(), 2);
}

#[test]
fn a_dependency_hold_reserves_nothing() {
    let sb = Sandbox::new();
    let ledger = sb.ledger();
    sb.job("A", "running", &[]);
    // B wants the whole host and is filed first; C fits only if B reserves
    // nothing.
    let b = query("B", "cpu=4", &["A"]);
    let c = query("C", "cpu=2", &[]);
    ledger.enqueue(&b);
    ledger.enqueue(&c);
    assert_eq!(waiting(), ["B", "C"], "B keeps its place");
    assert_eq!(holds(&ledger, &b)[0].kind, HoldKind::Dependency);
    let lease = match verdict(&ledger, &c) {
        HostVerdict::Admit(lease) => lease,
        other => panic!("the later small ticket is admitted: {other:?}"),
    };
    assert_eq!(waiting(), ["B"]);

    // Once A is done, B's next poll leaves it held only by capacity, and
    // from then on it reserves the host: a later ticket of C's size waits.
    sb.job("A", "done", &[]);
    match ledger.try_admit(&b, &[]) {
        HostVerdict::Hold(holds) => assert!(
            holds.iter().all(|h| h.kind == HoldKind::Capacity),
            "{holds:?}"
        ),
        other => panic!("C still holds half the host: {other:?}"),
    }
    let e = query("E", "cpu=2", &[]);
    match verdict(&ledger, &e) {
        HostVerdict::Hold(holds) => assert!(!holds.is_empty(), "B reserves the host"),
        other => panic!("B, unheld, goes first: {other:?}"),
    }
    drop(lease);
    match ledger.try_admit(&b, &[]) {
        HostVerdict::Admit(lease) => drop(lease),
        other => panic!("B is admitted: {other:?}"),
    }
    ledger.withdraw(&e);
}

#[test]
fn a_cycle_is_refused() {
    let sb = Sandbox::new();
    let ledger = sb.ledger();
    // A was launched after B, and B's ticket waits for A.
    sb.job("A", "running", &["B"]);
    sb.job("B", "running", &["A"]);
    let message = refusal(&ledger, &query("B", "cpu=1", &["A"]));
    assert!(
        message.contains("dependency cycle A -> B -> A"),
        "{message}"
    );
    assert!(
        sb.events("after_failed").is_empty(),
        "a cycle is no failure"
    );
}

#[test]
fn an_unknown_job_is_refused() {
    let sb = Sandbox::new();
    let ledger = sb.ledger();
    sb.job("A", "done", &[]);
    for missing in ["20261212-000000-000000000", "../A"] {
        let message = refusal(&ledger, &query("B", "cpu=1", &["A", missing]));
        assert!(
            message.contains(&format!("--after {missing}: no such job")),
            "{message}"
        );
    }
    assert!(waiting().is_empty());
}

// ── Launch cases (`plan run --after`) ──────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Done(u32);

impl Artifact for Done {
    const KIND: &'static str = "queue-after.done";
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

struct CpuToy;
#[async_trait]
impl Stage for CpuToy {
    const NAME: &'static str = "qa_cpu";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Done;
    type Args = NoArgs;
    async fn run(&self, _: &StageContext, _: (), _: &NoArgs) -> Result<Done, StageError> {
        Ok(Done(1))
    }
}

struct AfterCookbook;

impl Cookbook for AfterCookbook {
    fn name(&self) -> &'static str {
        "queue-after"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[("qa_cpu", || Arc::new(CpuToy))];
        STAGES
    }
}

async fn plan_run(spec: &Path, flags: &[&str]) -> anyhow::Result<()> {
    let mut registry = Catalog::new();
    registry.register(Box::new(AfterCookbook));
    let mut args: Vec<std::ffi::OsString> = vec!["blut".into(), "plan".into(), "run".into()];
    args.push(spec.as_os_str().to_owned());
    args.extend(flags.iter().map(|f| std::ffi::OsString::from(*f)));
    blut::cli::run_from(registry, args).await
}

#[tokio::test]
async fn a_launch_runs_after_a_finished_job_and_is_refused_after_a_failed_or_unknown_one() {
    let sb = Sandbox::new();
    let spec = sb.spec("after", "qa_cpu");
    plan_run(&spec, &["--wait", "5s"])
        .await
        .expect("the first job runs");
    let first = sb.launched();
    assert_eq!(first.len(), 1, "{first:?}");
    let a = first[0].clone();

    plan_run(&spec, &["--wait", "5s", "--after", &a])
        .await
        .expect("a launch after a finished job runs");

    let err = plan_run(&spec, &["--wait", "5s", "--after", "no-such-job"])
        .await
        .expect_err("an unknown job is refused at launch");
    assert!(
        format!("{err:#}").contains("--after no-such-job: no such job"),
        "{err:#}"
    );

    std::fs::write(sb.path().join("jobs").join(&a).join("state"), "failed").unwrap();
    let err = plan_run(&spec, &["--wait", "5s", "--after", &a])
        .await
        .expect_err("a launch after a failed job is refused");
    assert!(
        format!("{err:#}").contains(&format!("dependency {a} failed")),
        "{err:#}"
    );
    let events = sb.events("after_failed");
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0]["dependency"], a.as_str());
    assert_eq!(events[0]["state"], "failed");
}

/// `broker` with cpu and ram admission on: these tests are about capacity
/// holds, which `[queue.admission]` turns off by default since 2026-12-19.
fn with_admission(broker: &str) -> String {
    format!("{broker}\n[queue.admission]\ncpu = true\nram = true\n")
}
