// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-launch: the launch seams of trials and preflights, tested
//! beside the code because they are `pub(crate)` (`launch_trial_plan`,
//! `launch_preflight_plan`, `LaunchOptions`). The CLI-visible half is in
//! tests/exp_launch_seams.rs, the driver unit in tests/exp_unit.rs.
//!
//! Every test pins the stores, the admission ledger, the broker config and
//! the scheduler lock to a temp dir under `crate::TEST_ENV_LOCK`.

// The env lock must span the awaited launches: they read these variables.
#![allow(clippy::await_holding_lock)]

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use blut_types::admission::{QueueClass, ResourceNeeds};
use blut_types::sched::{LeaseParentRef, SupersedeTag, TicketMeta};
use serde::{Deserialize, Serialize};

use crate::backends::LamuTrainerBackend;
use crate::cli::launch_options::{LaunchOptions, UNLIMITED_WAIT};
use crate::cli::{PreflightLaunchError, launch_preflight_plan, launch_trial_plan};
use crate::framework::artifact::{Artifact, ContentHash};
use crate::framework::control::{Control, ControlPolicy, StepMetrics};
use crate::framework::error::StageError;
use crate::framework::plan::{CompiledPlan, Plan};
use crate::framework::resource::Resource;
use crate::framework::stage::{Stage, StageContext};
use crate::framework::{Compatible, PlanError, Registry, StageEvent};
use crate::run_facts::RunFacts;

// ── sandbox ─────────────────────────────────────────────────────────

struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    /// A sandbox whose `broker.toml` is `broker` (`None`: no file).
    fn new(broker: Option<&str>) -> Self {
        let lock = crate::TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let mut sandbox = Self {
            dir,
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.path().to_path_buf();
        if let Some(text) = broker {
            std::fs::write(root.join("broker.toml"), text).unwrap();
        }
        for (key, rel) in [
            ("HOME", "home"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("XDG_RUNTIME_DIR", "xdg-runtime"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp"),
            ("BLUT_EXP_DIR", "experiments"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "broker.toml"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
            ("BLUT_CHECKPOINTS_DIR", "checkpoints"),
        ] {
            std::fs::create_dir_all(root.join("xdg-runtime")).unwrap();
            sandbox.set(key, Some(root.join(rel).into_os_string()));
        }
        sandbox.set("BLUT_NO_CONTAIN", Some("1".into()));
        sandbox.set("CUDA_VISIBLE_DEVICES", Some("".into()));
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox.set("BLUT_KILL_ON_NAN", None);
        sandbox.set("BLUT_PARENT_LEASE", None);
        sandbox.set("BLUT_PARENT_JOB", None);
        sandbox
    }

    fn set(&mut self, key: &'static str, value: Option<OsString>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: TEST_ENV_LOCK serializes every env mutation in the crate's
        // tests.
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

    fn jobs(&self) -> PathBuf {
        self.path().join("jobs")
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: TEST_ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

// ── toy stages ──────────────────────────────────────────────────────

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Done(u32);

impl Artifact for Done {
    const KIND: &'static str = "ex_launch_test.done";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;
    fn content_hash(&self) -> ContentHash {
        ContentHash::of_bytes(&self.0.to_le_bytes())
    }
    fn primary_path(&self) -> &Path {
        Path::new(".")
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(default)]
struct Args {
    /// Keeps the cache keys of otherwise equal nodes apart.
    tag: u32,
}

/// What [`Probe`] saw: the run's variables and the ledger's leases.
static SEEN_ENV: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
static SEEN_LEASES: Mutex<Vec<serde_json::Value>> = Mutex::new(Vec::new());

/// Records `StageContext::track.run_env()` and the admission ledger's leases.
struct Probe;
impl Compatible<LamuTrainerBackend> for Probe {}
#[async_trait]
impl Stage for Probe {
    const NAME: &'static str = "ex_launch_probe";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Done;
    type Args = Args;
    async fn run(&self, ctx: &StageContext, _: (), args: &Args) -> Result<Done, StageError> {
        *SEEN_ENV.lock().unwrap() = ctx.track.run_env().to_vec();
        let leases = std::env::var_os("BLUT_ADMISSION_DIR")
            .map(|dir| PathBuf::from(dir).join("leases"))
            .and_then(|dir| std::fs::read_dir(dir).ok())
            .into_iter()
            .flatten()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .filter_map(|path| std::fs::read(path).ok())
            .filter_map(|bytes| serde_json::from_slice(&bytes).ok())
            .collect();
        *SEEN_LEASES.lock().unwrap() = leases;
        Ok(Done(args.tag))
    }
}

/// Reports a step that asks to be killed, then waits to be cancelled.
struct AskToBeKilled;
impl Compatible<LamuTrainerBackend> for AskToBeKilled {}
#[async_trait]
impl Stage for AskToBeKilled {
    const NAME: &'static str = "ex_launch_ask_kill";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Done;
    type Args = Args;
    async fn run(&self, ctx: &StageContext, _: (), _: &Args) -> Result<Done, StageError> {
        let _ = ctx.status_tx.send(StageEvent::StageStep {
            node_idx: ctx.node_idx,
            stage_name: Self::NAME.to_string(),
            update: serde_json::json!({ "step": 3, "kill_me": true }),
        });
        ctx.cancel.cancelled().await;
        KILLED.fetch_add(1, Ordering::SeqCst);
        Err(StageError::Cancelled)
    }
}

/// How many times [`AskToBeKilled`] saw its cancel fire.
static KILLED: AtomicU32 = AtomicU32::new(0);

/// Waits until cancelled.
struct Park;
impl Compatible<LamuTrainerBackend> for Park {}
#[async_trait]
impl Stage for Park {
    const NAME: &'static str = "ex_launch_park";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Done;
    type Args = Args;
    async fn run(&self, ctx: &StageContext, _: (), _: &Args) -> Result<Done, StageError> {
        ctx.cancel.cancelled().await;
        Err(StageError::Cancelled)
    }
}

/// Kills the branch of a step that says `kill_me`, and counts what it saw.
#[derive(Default)]
struct KillWhenAsked {
    seen: AtomicU32,
}

impl ControlPolicy for KillWhenAsked {
    fn on_step(&self, step: &StepMetrics) -> Control {
        self.seen.fetch_add(1, Ordering::SeqCst);
        if step.update.get("kill_me") == Some(&serde_json::json!(true)) {
            Control::KillBranch
        } else {
            Control::Continue
        }
    }
}

fn plan_of<S>(stage: S, tag: u32) -> CompiledPlan
where
    S: Stage<Input = (), Args = Args> + Compatible<LamuTrainerBackend> + 'static,
{
    Plan::<(), LamuTrainerBackend>::new("ex-launch", serde_json::json!({}))
        .start(stage, Args { tag })
        .finish()
        .into_compiled()
}

async fn trial(plan: CompiledPlan, launch: LaunchOptions) -> anyhow::Result<String> {
    tokio::time::timeout(
        crate::TEST_HANG_GUARD,
        launch_trial_plan(
            &Registry::new(),
            "ex-launch",
            plan,
            crate::tenant::Tenant::default(),
            None,
            launch,
        ),
    )
    .await
    .expect("the launch ends")
}

fn env_of(name: &str) -> Option<String> {
    SEEN_ENV
        .lock()
        .unwrap()
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.clone())
}

// ── preset job id, control, deadline, run env ──────────────────────

#[tokio::test]
async fn a_preset_job_id_is_used_verbatim_and_an_existing_one_is_refused() {
    let sandbox = Sandbox::new(None);
    let id = "20261212-101010-000000001";
    let launch = || LaunchOptions::default().with_preset_job_id(id);

    let job = trial(plan_of(Probe, 1), launch()).await.unwrap();
    assert_eq!(job, id);
    assert!(sandbox.jobs().join(id).is_dir());
    assert_eq!(env_of("BLUT_JOB_ID").as_deref(), Some(id));
    assert_eq!(
        env_of("BLUT_RUN_UID").as_deref(),
        Some(id),
        "a trial launch's run uid is its job id"
    );
    assert_eq!(
        env_of("BLUT_JOB_DIR").map(PathBuf::from),
        Some(sandbox.jobs().join(id))
    );

    let again = trial(plan_of(Probe, 2), launch()).await.unwrap_err();
    assert!(format!("{again:#}").contains("already exists"), "{again:#}");

    for bad in ["20261212-101010-1", "../x", "2026121a-101010-000000001", ""] {
        let err = trial(
            plan_of(Probe, 3),
            LaunchOptions::default().with_preset_job_id(bad),
        )
        .await
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("is not a job id"),
            "{bad}: {err:#}"
        );
    }
    assert!(
        !sandbox.jobs().join("..").join("x").exists(),
        "a refused id writes nothing"
    );
}

#[tokio::test]
async fn a_fresh_launch_and_a_trial_get_the_run_variables() {
    let _sandbox = Sandbox::new(None);
    let facts = RunFacts {
        experiment: Some("digits".into()),
        arm: Some("conv".into()),
        trial_id: Some("t-0001".into()),
        seed: Some(7),
        ..RunFacts::default()
    };
    let job = trial(
        plan_of(Probe, 10),
        LaunchOptions::default().with_run_facts(facts),
    )
    .await
    .unwrap();
    assert_eq!(env_of("BLUT_RUN_UID").as_deref(), Some(job.as_str()));
    assert_eq!(env_of("BLUT_JOB_ID").as_deref(), Some(job.as_str()));
    assert_eq!(env_of("BLUT_EXPERIMENT").as_deref(), Some("digits"));
    assert_eq!(env_of("BLUT_ARM").as_deref(), Some("conv"));
    assert_eq!(env_of("BLUT_TRIAL").as_deref(), Some("t-0001"));
    assert_eq!(env_of("BLUT_SEED").as_deref(), Some("7"));

    // A launch without run facts still says which run it is, and nothing more.
    let job = trial(plan_of(Probe, 11), LaunchOptions::default())
        .await
        .unwrap();
    assert_eq!(env_of("BLUT_RUN_UID").as_deref(), Some(job.as_str()));
    assert_eq!(env_of("BLUT_JOB_ID").as_deref(), Some(job.as_str()));
    assert_eq!(env_of("BLUT_TRIAL"), None);
    assert_eq!(env_of("BLUT_EXPERIMENT"), None);
}

#[tokio::test]
async fn a_control_policy_kills_a_branch_on_a_step() {
    let _sandbox = Sandbox::new(None);
    let policy = Arc::new(KillWhenAsked::default());
    KILLED.store(0, Ordering::SeqCst);
    let started = std::time::Instant::now();
    // The node waits for its cancel, so the launch ends only if the policy's
    // kill reached it. A kill on a healthy step prunes the branch; the plan
    // itself does not fail (a non-finite step would make it a divergence).
    let result = trial(
        plan_of(AskToBeKilled, 20),
        LaunchOptions::default().with_control(policy.clone()),
    )
    .await;
    eprintln!("ended after {:?}: {result:?}", started.elapsed());
    assert_eq!(
        policy.seen.load(Ordering::SeqCst),
        1,
        "the policy saw the step"
    );
    assert_eq!(KILLED.load(Ordering::SeqCst), 1, "its branch was killed");
}

#[tokio::test]
async fn a_deadline_fails_the_plan() {
    let _sandbox = Sandbox::new(None);
    let err = trial(
        plan_of(Park, 30),
        LaunchOptions::default().with_deadline(Duration::from_millis(200)),
    )
    .await
    .expect_err("a parked node outlives the deadline");
    let deadline = err.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<PlanError>(),
            Some(PlanError::DeadlineExceeded { .. })
        )
    });
    assert!(deadline, "{err:#}");
}

// ── --wait ──────────────────────────────────────────────────────────

/// The executor's expiry rule: a node is not admitted once `wait - waited`
/// (saturating) is zero.
fn expired(wait: Option<Duration>, waited: Duration) -> bool {
    wait.is_some_and(|wait| wait.saturating_sub(waited).is_zero())
}

#[test]
fn wait_unlimited_with_batch_waits_past_six_hours() {
    let sandbox = Sandbox::new(None);
    let resolved = |launch: LaunchOptions| {
        launch
            .with_class(QueueClass::Batch)
            .resolve()
            .unwrap()
            .apply(crate::framework::ExecCtx::new(sandbox.path().join("job")))
            .admission_wait
    };
    let past_six_hours = Duration::from_secs(6 * 3600 + 1);

    let default = resolved(LaunchOptions::default());
    assert_eq!(default, Some(Duration::from_secs(6 * 3600)));
    assert!(expired(default, past_six_hours));

    let unlimited = resolved(LaunchOptions::default().with_unlimited_wait_by_default());
    assert_eq!(unlimited, Some(UNLIMITED_WAIT));
    for waited in [past_six_hours, Duration::from_secs(365 * 24 * 3600)] {
        assert!(!expired(unlimited, waited), "{waited:?}");
    }

    // An explicit wait is never replaced.
    let flags = crate::cli::launch_options::LaunchFlags {
        wait: Some("90s".into()),
        ..Default::default()
    };
    let given = LaunchOptions::from_flags(&flags)
        .unwrap()
        .with_unlimited_wait_by_default();
    assert_eq!(resolved(given), Some(Duration::from_secs(90)));
}

#[test]
fn launch_json_records_unlimited_and_is_unchanged_without_it() {
    let sandbox = Sandbox::new(None);
    let record = |launch: &LaunchOptions, name: &str| {
        let dir = sandbox.path().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        launch.persist(&dir).unwrap();
        let text = std::fs::read_to_string(dir.join("launch.json")).unwrap();
        (
            dir,
            serde_json::from_str::<serde_json::Value>(&text).unwrap(),
        )
    };
    let flags = |wait: &str| crate::cli::launch_options::LaunchFlags {
        wait: Some(wait.into()),
        class: Some("batch".into()),
        ..Default::default()
    };

    let (_, plain) = record(&LaunchOptions::from_flags(&flags("2h")).unwrap(), "plain");
    assert_eq!(plain["wait_secs"], serde_json::json!(7200.0));
    assert!(plain.get("wait_unlimited").is_none(), "{plain}");

    let unlimited = LaunchOptions::from_flags(&flags("unlimited")).unwrap();
    let (dir, json) = record(&unlimited, "unlimited");
    assert_eq!(json["wait_unlimited"], serde_json::json!(true), "{json}");
    assert!(json.get("wait_secs").is_none(), "{json}");
    let back = LaunchOptions::from_persisted(&dir).unwrap().unwrap();
    let ctx = back.apply(crate::framework::ExecCtx::new(dir));
    assert_eq!(
        ctx.admission_wait,
        Some(UNLIMITED_WAIT),
        "plan resume keeps it"
    );
}

// ── tickets ─────────────────────────────────────────────────────────

/// A host with one GPU in the ledger, no box-wide lock.
const ONE_GPU: &str = r#"
[queue]
legacy_gpu_lock = false

[queue.capacity]
cpu = 4
ram = "8G"
gpu = 1
"#;

fn parent() -> crate::broker::nested::ParentLease {
    crate::broker::nested::ParentLease::for_test(
        LeaseParentRef::new("lease-parent", "20261212-000000-000000009", 0),
        QueueClass::Ci,
        Some("parent.slice".into()),
    )
}

/// Metadata a caller might pass that a trial or a preflight must drop.
fn asked_meta() -> TicketMeta {
    TicketMeta::new()
        .with_project("proj-x")
        .with_priority(3)
        .unwrap()
        .with_freezable(true)
        .with_after(vec!["20261212-000000-000000008".into()])
        .with_supersede(SupersedeTag::new("key", 1))
}

fn gpu_needs() -> ResourceNeeds {
    "cpu=1,ram=1G,gpu=1".parse().unwrap()
}

/// Run `launch` on its own runtime with the parent lease injected on this
/// thread, where the launch resolves its options.
fn nested<T>(launch: impl std::future::Future<Output = T>) -> T {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    crate::broker::nested::with_test_parent(parent(), || rt.block_on(launch))
}

/// The one lease the probe saw.
fn the_lease() -> serde_json::Value {
    let leases = SEEN_LEASES.lock().unwrap().clone();
    assert_eq!(leases.len(), 1, "{leases:?}");
    leases.into_iter().next().unwrap()
}

#[test]
fn a_trial_under_a_parent_lease_files_a_top_level_batch_ticket() {
    let mut sandbox = Sandbox::new(Some(ONE_GPU));
    sandbox.set("BLUT_PARENT_LEASE", Some("lease-parent".into()));
    sandbox.set("BLUT_PARENT_JOB", Some("20261212-000000-000000009".into()));
    let mut launch = LaunchOptions::default().with_ticket_meta(asked_meta());
    launch.default_needs = Some(gpu_needs());
    nested(trial(plan_of(Probe, 40), launch)).unwrap();

    let lease = the_lease();
    assert_eq!(lease["class"], "batch", "{lease}");
    assert_eq!(
        serde_json::from_value::<ResourceNeeds>(lease["needs"].clone()).unwrap(),
        gpu_needs(),
        "the trial's full needs, not only its pools: {lease}"
    );
    assert_eq!(lease["meta"]["project"], "proj-x", "{lease}");
    assert_eq!(lease["meta"]["priority"], 3, "{lease}");
    for absent in ["freezable", "after", "supersede"] {
        assert!(lease["meta"].get(absent).is_none(), "{absent}: {lease}");
    }
    assert!(lease.get("parent").is_none(), "top-level: {lease}");
    assert!(
        !lease["gpu_devices"].as_array().unwrap().is_empty(),
        "{lease}"
    );
}

#[test]
fn a_preflight_under_a_parent_lease_files_a_top_level_interactive_ticket() {
    let mut sandbox = Sandbox::new(Some(ONE_GPU));
    sandbox.set("BLUT_PARENT_LEASE", Some("lease-parent".into()));
    // The class a terminal gives (resolve reads stdin; a test cannot be one).
    let mut launch = LaunchOptions::default()
        .with_ticket_meta(asked_meta())
        .with_class(QueueClass::Interactive);
    launch.default_needs = Some(gpu_needs());
    let job = nested(launch_preflight_plan(
        &Registry::new(),
        "ex-launch-preflight",
        plan_of(Probe, 50),
        crate::tenant::Tenant::default(),
        launch,
    ));
    assert!(job.is_ok(), "{:?}", job.err());

    let lease = the_lease();
    assert_eq!(lease["class"], "interactive", "{lease}");
    assert_eq!(
        serde_json::from_value::<ResourceNeeds>(lease["needs"].clone()).unwrap(),
        gpu_needs()
    );
    assert!(
        !lease["gpu_devices"].as_array().unwrap().is_empty(),
        "its own GPU lease: {lease}"
    );
    assert_eq!(lease["meta"]["project"], "proj-x", "{lease}");
    assert!(lease["meta"].get("freezable").is_none(), "{lease}");
    assert!(lease.get("parent").is_none(), "top-level: {lease}");
    assert_eq!(env_of("BLUT_SMOKE").as_deref(), Some("1"));
}

#[tokio::test]
async fn a_held_scheduler_lock_is_not_admitted_rather_than_failed() {
    let _sandbox = Sandbox::new(None);
    let held = crate::scheduler_lock::acquire_exclusive(
        "ex-launch-holder",
        crate::scheduler_lock::LockKind::Training,
    )
    .unwrap();

    let preflight = launch_preflight_plan(
        &Registry::new(),
        "ex-launch-preflight",
        plan_of(Probe, 60),
        crate::tenant::Tenant::default(),
        LaunchOptions::default(),
    )
    .await;
    match preflight {
        Err(PreflightLaunchError::Busy { why }) => {
            assert!(why.contains("ex-launch-holder"), "{why}")
        }
        other => panic!("expected Busy, got {other:?}"),
    }

    let err = trial(plan_of(Probe, 61), LaunchOptions::default())
        .await
        .unwrap_err();
    drop(held);
    let not_admitted = err.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<PlanError>(),
            Some(PlanError::NotAdmitted { .. })
        )
    });
    assert!(not_admitted, "{err:#}");
    assert!(err.to_string().starts_with("acquire_exclusive: "), "{err}");
    assert!(format!("{err:#}").contains("ex-launch-holder"), "{err:#}");
    assert_eq!(
        crate::cli::exit_code_of(&err),
        1,
        "the exit code is unchanged"
    );
}

// ── checkpoint resume across jobs ──────────────────────────────────

#[cfg(unix)]
#[tokio::test]
async fn a_checkpointed_command_resumes_in_a_job_launched_with_a_preset_id() {
    let sandbox = Sandbox::new(None);
    let work = sandbox.path().join("work");
    std::fs::create_dir_all(&work).unwrap();
    // First attempt: write a marker at step 5 and fail. A resumed attempt
    // records the step it was offered and succeeds.
    std::fs::write(
        work.join("train.sh"),
        r#"if [ "$BLUT_RESUME" = 1 ]; then
  printf '%s' "$BLUT_RUN_ID" > resumed.txt
  sed -n 's/.*"step": *\([0-9]*\).*/\1/p' "$BLUT_CHECKPOINT_DIR/state.json" >> resumed.txt
  exit 0
fi
printf '{"status":"running","run_id":"%s","pid":%s,"host":"%s","heartbeat_unix":%s,"step":5}' \
  "$BLUT_RUN_ID" "$$" "$(uname -n)" "$(date +%s)" > "$BLUT_CHECKPOINT_DIR/state.json"
exit 3
"#,
    )
    .unwrap();
    let dag = "version = 1\n\n[[node]]\nid = \"train\"\ncheckpoint = true\n\
               run = [\"sh\", \"train.sh\"]\n";
    let spec = crate::commands::dag_file::lower_toml(dag, &work).unwrap();
    let mut reg = Registry::new();
    crate::commands::register(&mut reg);

    let first = trial(spec.compile(&reg).unwrap(), LaunchOptions::default()).await;
    assert!(first.is_err(), "the first attempt fails at step 5");
    assert!(!work.join("resumed.txt").exists());

    let id = "20261212-101010-000000002";
    let job = trial(
        spec.compile(&reg).unwrap(),
        LaunchOptions::default().with_preset_job_id(id),
    )
    .await
    .unwrap();
    assert_eq!(job, id);
    let resumed = std::fs::read_to_string(work.join("resumed.txt")).unwrap();
    assert_eq!(resumed, format!("{id}5"), "resumed from step 5 in job {id}");
}
