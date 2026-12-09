// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Pause end to end (#142, P142-pause): a two-node `plan run` driven through
//! `blut::cli::run_from`, paused and unpaused from the CLI while it runs, with
//! the `systemctl` shim (tests/fixtures/pause/systemctl-shim.sh) standing in
//! for the user manager. Each node records a unit for itself, the way the
//! systemd launcher does, so `blut pause` has a unit to freeze.
//!
//! - Pausing the running node freezes its unit, shows the job as paused and
//!   reports `stage_paused`; unpausing thaws it and reports `stage_resumed`.
//! - Pausing the second node before it starts holds it at its gate
//!   (`stage_held`, rule `paused`) until it is unpaused.
#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use blut::framework::artifact::{Artifact, ContentHash};
use blut::framework::cookbook::{Cookbook, Registry};
use blut::framework::error::StageError;
use blut::framework::plan_spec::{PLAN_SPEC_VERSION, PlanSpec, SpecNode};
use blut::framework::resource::Resource;
use blut::framework::stage::{ErasedStageCtor, Stage, StageContext};
use blut::jobs::JobState;
use blut::recipes::recipe::RecipeDef;
use blut_types::envelope::ResourceEnvelope;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Tag(u32);

impl Artifact for Tag {
    const KIND: &'static str = "pause-exec.tag";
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
struct HoldArgs {
    /// The node runs until this file exists.
    release: String,
}

fn shim_dir() -> PathBuf {
    PathBuf::from(std::env::var_os("BLUT_SHIM_DIR").expect("BLUT_SHIM_DIR"))
}

fn unit_of(node: u32) -> String {
    format!("blut-pause-e2e-{node}")
}

/// Record a unit for this node, tell the shim the job, say it started, and
/// run until released.
async fn hold(ctx: &StageContext, args: &HoldArgs) -> Result<Tag, StageError> {
    let fail = |e: blut::error::TrainError| StageError::BadInput(e.to_string());
    let job = blut::jobs::current_job_id().expect("a node runs in its job's scope");
    let unit = unit_of(ctx.node_idx);
    blut::jobs::record_systemd_unit(&ctx.job_dir, &unit).map_err(fail)?;
    blut::jobs::record_systemd_unit_for_node(&ctx.job_dir, ctx.node_idx, &unit).map_err(fail)?;
    std::fs::write(shim_dir().join("job"), &job).unwrap();
    std::fs::write(shim_dir().join(format!("started-{}", ctx.node_idx)), "").unwrap();
    while !Path::new(&args.release).exists() {
        tokio::select! {
            _ = ctx.cancel.cancelled() => return Err(StageError::Cancelled),
            _ = tokio::time::sleep(Duration::from_millis(20)) => {}
        }
    }
    Ok(Tag(ctx.node_idx))
}

/// 64 MiB: below the 2 GiB compatibility floor, so a busy host's free RAM
/// does not refuse the plan.
fn small_envelope() -> ResourceEnvelope {
    ResourceEnvelope {
        ram_bytes: 64 << 20,
        ..Default::default()
    }
}

struct HoldSource;
#[async_trait]
impl Stage for HoldSource {
    const NAME: &'static str = "pe_hold_source";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = ();
    type Output = Tag;
    type Args = HoldArgs;
    fn resource_envelope(&self, _: &HoldArgs) -> ResourceEnvelope {
        small_envelope()
    }
    async fn run(&self, ctx: &StageContext, _: (), args: &HoldArgs) -> Result<Tag, StageError> {
        hold(ctx, args).await
    }
}

struct HoldSink;
#[async_trait]
impl Stage for HoldSink {
    const NAME: &'static str = "pe_hold_sink";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [Resource] = &[];
    const DETERMINISTIC: bool = false;
    type Input = Tag;
    type Output = Tag;
    type Args = HoldArgs;
    fn resource_envelope(&self, _: &HoldArgs) -> ResourceEnvelope {
        small_envelope()
    }
    async fn run(&self, ctx: &StageContext, _: Tag, args: &HoldArgs) -> Result<Tag, StageError> {
        hold(ctx, args).await
    }
}

struct PauseCookbook;

impl Cookbook for PauseCookbook {
    fn name(&self) -> &'static str {
        "pause-exec"
    }

    fn recipes(&self) -> &'static [&'static RecipeDef] {
        &[]
    }

    fn stages_erased(&self) -> &'static [(&'static str, ErasedStageCtor)] {
        static STAGES: &[(&str, ErasedStageCtor)] = &[
            ("pe_hold_source", || Arc::new(HoldSource)),
            ("pe_hold_sink", || Arc::new(HoldSink)),
        ];
        STAGES
    }
}

fn registry() -> Registry {
    let mut registry = Registry::new();
    registry.register(Box::new(PauseCookbook));
    registry
}

/// Run `blut <args>` on a runtime of its own.
fn blut(args: &[&str]) -> anyhow::Result<()> {
    let mut argv = vec!["blut".to_string()];
    argv.extend(args.iter().map(|a| a.to_string()));
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
        .block_on(blut::cli::run_from(registry(), argv))
}

fn wait_for(what: &str, within: Duration, mut cond: impl FnMut() -> bool) {
    let deadline = Instant::now() + within;
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The status lines of the job, parsed.
fn status_lines(job_dir: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(job_dir.join("status.jsonl"))
        .unwrap_or_default()
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .collect()
}

fn count(job_dir: &Path, kind: &str, node: u64) -> usize {
    status_lines(job_dir)
        .iter()
        .filter(|l| l["kind"] == kind && l["node_idx"] == node)
        .count()
}

fn held_paused(job_dir: &Path, node: u64) -> bool {
    status_lines(job_dir).iter().any(|l| {
        l["kind"] == "stage_held"
            && l["node_idx"] == node
            && l["hold"][0]["rule"] == "paused"
            && l["hold"][0]["reason"] == "second"
    })
}

/// Every job's status lines, for a failure message.
fn job_status(jobs: &Path) -> String {
    let mut out = String::new();
    for entry in std::fs::read_dir(jobs).into_iter().flatten().flatten() {
        let status = std::fs::read_to_string(entry.path().join("status.jsonl")).unwrap_or_default();
        out.push_str(&format!("{}:\n{status}\n", entry.path().display()));
    }
    out
}

fn job_state(job: &str) -> JobState {
    blut::jobs::list_jobs()
        .unwrap()
        .into_iter()
        .find(|j| j.id == job)
        .expect("job listed")
        .state
}

#[test]
fn pause_and_unpause_a_running_plan() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let shim = root.join("systemctl-shim.sh");
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pause/systemctl-shim.sh"),
        &shim,
    )
    .unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&shim, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::create_dir_all(root.join("shim")).unwrap();
    // The only test in this binary: nothing else reads the environment.
    let vars: Vec<(&str, std::ffi::OsString)> = vec![
        ("BLUT_ADMISSION_DIR", root.join("admission").into()),
        ("BLUT_BROKER_CONFIG", root.join("absent-broker.toml").into()),
        ("BLUT_SYSTEMCTL", shim.into()),
        ("BLUT_SHIM_DIR", root.join("shim").into()),
        ("BLUT_BOOT_ID", "pause-exec-boot".into()),
        ("BLUT_NO_CONTAIN", "1".into()),
        ("LAMU_TRAIN_JOBS_DIR", root.join("jobs").into()),
        ("LAMU_TRAIN_DATA_DIR", root.join("data").into()),
        ("HOME", root.join("home").into()),
        ("XDG_DATA_HOME", root.join("xdg-data").into()),
        ("XDG_CACHE_HOME", root.join("xdg-cache").into()),
        ("XDG_CONFIG_HOME", root.join("xdg-config").into()),
        ("XDG_STATE_HOME", root.join("xdg-state").into()),
        ("CUDA_VISIBLE_DEVICES", "".into()),
    ];
    for (key, value) in vars {
        // SAFETY: set before any thread of this test starts.
        unsafe { std::env::set_var(key, value) };
    }

    let release = |node: u32| root.join(format!("release-{node}"));
    let spec = PlanSpec {
        name: "pause-e2e".into(),
        nodes: vec![
            SpecNode::new(
                "pe_hold_source",
                serde_json::json!({ "release": release(0) }),
            ),
            SpecNode::new("pe_hold_sink", serde_json::json!({ "release": release(1) })),
        ],
        edges: vec![(0, 1)],
        expansions: Vec::new(),
        condition_gates: Vec::new(),
        version: PLAN_SPEC_VERSION,
    };
    let spec_path = root.join("pause-e2e.json");
    std::fs::write(&spec_path, serde_json::to_vec(&spec).unwrap()).unwrap();
    let run = {
        let spec_path = spec_path.clone();
        std::thread::spawn(move || blut(&["plan", "run", spec_path.to_str().unwrap()]))
    };
    // Whatever happens below, let both nodes finish so the run ends.
    struct ReleaseAll(PathBuf);
    impl Drop for ReleaseAll {
        fn drop(&mut self) {
            for node in 0..2 {
                let _ = std::fs::write(self.0.join(format!("release-{node}")), "");
            }
        }
    }
    let release_all = ReleaseAll(root.to_path_buf());

    let shim_dir = root.join("shim");
    let deadline = Instant::now() + Duration::from_secs(120);
    while !shim_dir.join("started-0").exists() {
        if run.is_finished() {
            panic!(
                "the plan ended before node 0 started: {:?}\n{}",
                run.join().expect("plan run thread"),
                job_status(&root.join("jobs"))
            );
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for node 0 to start\n{}",
            job_status(&root.join("jobs"))
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    let job = std::fs::read_to_string(shim_dir.join("job")).unwrap();
    let job_dir = root.join("jobs").join(&job);

    // ── Pause the running node 0 ─────────────────────────────────────
    blut(&["pause", &job, "--reason", "first"]).expect("pause the job");
    assert!(
        shim_dir
            .join(format!("frozen/{}.service", unit_of(0)))
            .exists(),
        "node 0's unit is frozen"
    );
    assert_eq!(job_state(&job), JobState::Paused);
    wait_for("stage_paused", Duration::from_secs(10), || {
        count(&job_dir, "stage_paused", 0) == 1
    });
    blut(&["unpause", &job]).expect("unpause the job");
    assert!(
        !shim_dir
            .join(format!("frozen/{}.service", unit_of(0)))
            .exists(),
        "node 0's unit is thawed"
    );
    wait_for("stage_resumed", Duration::from_secs(10), || {
        count(&job_dir, "stage_resumed", 0) == 1
    });
    assert_eq!(job_state(&job), JobState::Running);

    // ── Pause node 1 before it starts ────────────────────────────────
    blut(&["pause", &job, "--node", "1", "--reason", "second"]).expect("pause node 1");
    std::fs::write(release(0), "").unwrap();
    wait_for(
        "node 1 held at its pause gate",
        Duration::from_secs(30),
        || held_paused(&job_dir, 1),
    );
    std::thread::sleep(Duration::from_millis(1500));
    assert!(
        !shim_dir.join("started-1").exists(),
        "a paused node does not start"
    );
    blut(&["unpause", &job, "--node", "1"]).expect("unpause node 1");
    wait_for("node 1 to start", Duration::from_secs(10), || {
        shim_dir.join("started-1").exists()
    });
    std::fs::write(release(1), "").unwrap();
    drop(release_all);

    run.join()
        .expect("plan run thread")
        .expect("the plan completes after its pauses");
    assert_eq!(count(&job_dir, "stage_paused", 0), 1);
    assert_eq!(count(&job_dir, "stage_resumed", 0), 1);
    assert_eq!(count(&job_dir, "stage_end", 0), 1);
    assert_eq!(count(&job_dir, "stage_end", 1), 1);
    assert!(blut::pause::list_all().unwrap().is_empty());

    let calls = std::fs::read_to_string(shim_dir.join("argv.log")).unwrap();
    let at = |needle: &str| {
        calls
            .find(needle)
            .unwrap_or_else(|| panic!("no {needle:?} in {calls}"))
    };
    let unit0 = format!("{}.service", unit_of(0));
    assert!(at(&format!("freeze -- {unit0}")) < at(&format!("thaw -- {unit0}")));
}
