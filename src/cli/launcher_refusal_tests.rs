// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! `--launcher p2p` and `--launcher cloud` used to run every stage on the
//! submitting machine: `launcher_for` mapped both to the local launcher and no
//! command installed an execution adapter. Each test drives a real command
//! handler with a recipe whose only stage writes a marker file, and checks
//! that the command refuses, names what does dispatch there, writes no job,
//! and that the stage never ran.
//!
//! `recipe run`, `recipe declare --run` and `plan resume` now place cloud
//! work (a build with the `cloud` feature and `BLUT_CLOUD_QUEUE` set); here,
//! with no queue configured, they refuse and say what is missing. The other
//! commands still refuse cloud outright.

use super::{Cli, Command, Parser};
use serde_json::json;

/// Lives entirely in its struct; the stage's observable effect is the marker
/// file it writes as a side effect, outside the stage directory.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
struct ProbeArtifact {
    marker: String,
}

impl crate::framework::Artifact for ProbeArtifact {
    const KIND: &'static str = "test.launcher_probe";
    const SCHEMA: u32 = 1;
    const INLINE: bool = true;

    fn content_hash(&self) -> crate::framework::ContentHash {
        crate::framework::ContentHash::of_bytes(self.marker.as_bytes())
    }

    fn primary_path(&self) -> &std::path::Path {
        std::path::Path::new(".")
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct ProbeArgs {
    /// File the stage writes when it runs, on whatever machine runs it.
    marker: String,
    /// An HPO / study search dimension.
    #[serde(default)]
    x: Option<f64>,
    /// A partition axis.
    #[serde(default)]
    tag: Option<String>,
}

struct ProbeStage;

#[async_trait::async_trait]
impl crate::framework::Stage for ProbeStage {
    const NAME: &'static str = "launcher_probe_stage";
    const SCHEMA: u32 = 1;
    const RESOURCES: &'static [crate::framework::Resource] = &[crate::framework::Resource::Cpu];
    type Input = ();
    type Output = ProbeArtifact;
    type Args = ProbeArgs;

    async fn run(
        &self,
        _ctx: &crate::framework::StageContext,
        _input: (),
        args: &Self::Args,
    ) -> std::result::Result<Self::Output, crate::framework::StageError> {
        let path = std::path::PathBuf::from(&args.marker);
        std::fs::write(&path, b"ran on this machine").map_err(|source| {
            crate::framework::StageError::Io {
                path: path.clone(),
                source,
            }
        })?;
        Ok(ProbeArtifact {
            marker: args.marker.clone(),
        })
    }
}

impl crate::framework::Compatible<crate::backends::LamuTrainerBackend> for ProbeStage {}

pub(super) fn compile_probe(
    raw: serde_json::Value,
) -> std::result::Result<crate::framework::plan::CompiledPlan, crate::framework::RecipeError> {
    let args: ProbeArgs =
        serde_json::from_value(raw).map_err(|e| crate::framework::RecipeError::InvalidArgs {
            field: None,
            message: e.to_string(),
        })?;
    Ok(
        crate::framework::Plan::<(), crate::backends::LamuTrainerBackend>::new(
            "launcher_probe",
            json!({}),
        )
        .start(ProbeStage, args)
        .finish()
        .into_compiled(),
    )
}

static PROBE_DEF: crate::recipes::recipe::RecipeDef = crate::recipes::recipe::RecipeDef {
    name: "launcher_probe",
    description: "launcher refusal fixture: writes a marker file where it runs",
    backend_id: "lamu_trainer",
    category: crate::recipes::recipe::RecipeCategory::User,
    input_kinds: &[],
    output_kind: "test.launcher_probe",
    schedule: None,
    args_schema_fn: || crate::recipes::recipe::schema_of::<ProbeArgs>(),
    compile_fn: compile_probe,
};

struct ProbeCookbook;

impl crate::framework::Cookbook for ProbeCookbook {
    fn name(&self) -> &'static str {
        "launcher_probe"
    }

    fn recipes(&self) -> &'static [&'static crate::recipes::recipe::RecipeDef] {
        static RECIPES: &[&crate::recipes::recipe::RecipeDef] = &[&PROBE_DEF];
        RECIPES
    }

    fn stages_erased(&self) -> &'static [(&'static str, crate::framework::stage::ErasedStageCtor)] {
        static ERASED: &[(&str, crate::framework::stage::ErasedStageCtor)] =
            &[("launcher_probe_stage", || std::sync::Arc::new(ProbeStage))];
        ERASED
    }
}

pub(super) fn registry() -> crate::framework::Catalog {
    let mut registry = crate::framework::Catalog::new();
    registry.register(Box::new(ProbeCookbook));
    registry
}

/// Points every job, data, cache and partition directory into a temp dir for
/// the test's lifetime, and restores the environment on drop. Hold
/// `TEST_ENV_LOCK` for the guard's whole life.
pub(super) struct Sandbox {
    pub(super) dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl Sandbox {
    pub(super) fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let vars: [(&'static str, std::ffi::OsString); 12] = [
            // No cloud queue configured: the cloud cases below are refusals.
            ("BLUT_CLOUD_QUEUE", "".into()),
            ("LAMU_TRAIN_JOBS_DIR", dir.path().join("jobs").into()),
            ("LAMU_TRAIN_DATA_DIR", dir.path().join("data").into()),
            ("XDG_DATA_HOME", dir.path().join("xdg-data").into()),
            ("XDG_CACHE_HOME", dir.path().join("xdg-cache").into()),
            ("XDG_CONFIG_HOME", dir.path().join("xdg-config").into()),
            ("BLUT_PARTITIONS_DIR", dir.path().join("partitions").into()),
            ("BLUT_SCHED_DEVICES", "0".into()),
            ("CUDA_VISIBLE_DEVICES", "".into()),
            ("BLUT_NO_CONTAIN", "1".into()),
            // No host broker.toml or admission ledger leaks into the test.
            (
                "BLUT_BROKER_CONFIG",
                dir.path().join("absent-broker.toml").into(),
            ),
            ("BLUT_ADMISSION_DIR", dir.path().join("admission").into()),
        ];
        let saved = vars
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect();
        for (key, value) in vars {
            // SAFETY: the caller holds TEST_ENV_LOCK for this guard's lifetime.
            unsafe { std::env::set_var(key, value) };
        }
        Self { dir, saved }
    }

    pub(super) fn marker(&self) -> std::path::PathBuf {
        self.dir.path().join("stage-ran")
    }

    /// Set `key` to `value` until the sandbox drops.
    fn set(&mut self, key: &'static str, value: impl AsRef<std::ffi::OsStr>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: the caller holds TEST_ENV_LOCK for this guard's lifetime.
        unsafe { std::env::set_var(key, value) };
    }

    /// A file the sandbox's dataset registry records as clinical: a launch
    /// whose arguments name its path reads clinical data.
    fn clinical_record(&self) -> std::path::PathBuf {
        let path = self.dir.path().join("ward7").join("rec.edf");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"eeg").unwrap();
        let registry = crate::datasets_db::registry_location().unwrap();
        std::fs::create_dir_all(registry.parent().unwrap()).unwrap();
        let conn = crate::datasets_db::open_at(&registry).unwrap();
        crate::datasets_db::add(
            &conn,
            &crate::datasets_db::DatasetRecord {
                id: "id-ward".into(),
                name: "ward".into(),
                kind: "edf".into(),
                source_path: path.clone(),
                sha256: "5".repeat(64),
                n_examples: 1,
                n_tokens: None,
                created_at: 1,
                metadata: Some(r#"{"clinical":true}"#.into()),
            },
        )
        .unwrap();
        path
    }

    /// The effective custody of `job` (its record and log), `None` when it
    /// has no record (a legacy job, withheld).
    fn custody(&self, job: &str) -> Option<blut_types::trust::VerdictWord> {
        let dir = crate::paths::jobs_dir().unwrap().join(job);
        crate::custody::record::read_record(&dir)
            .unwrap()
            .map(|_| crate::custody::record::effective_in(&dir).unwrap())
    }

    /// Judge this thread's launches by a rule that holds every leaf under
    /// the sandbox's clinical folder ([`Self::clinical_record`]) Restricted,
    /// as the registry would, until the guard drops.
    pub(super) fn judge(&self) -> crate::custody::gate::TestJudgeGuard {
        let judge = crate::custody::gate::testing::RuleJudge::new();
        judge.restrict(self.dir.path().join("ward7").display().to_string());
        crate::custody::gate::judge_launches_by(judge)
    }

    pub(super) fn args(&self) -> String {
        json!({ "marker": self.marker() }).to_string()
    }

    fn assert_nothing_ran(&self, what: &str) {
        assert!(
            !self.marker().exists(),
            "{what}: the stage ran on this machine"
        );
        let jobs = crate::jobs::list_jobs().unwrap();
        assert!(jobs.is_empty(), "{what}: a refused command wrote {jobs:?}");
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..) {
            // SAFETY: TEST_ENV_LOCK is still held by the caller.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

pub(super) fn lock() -> std::sync::MutexGuard<'static, ()> {
    crate::TEST_ENV_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Launchers no command here can place, each with what its refusal names.
/// `recipe run`, `recipe declare --run` and `plan resume` can place cloud
/// work, so for them [`CLOUD_LAUNCH`] says what is missing instead.
const REMOTE: [(&str, &str); 2] = [
    ("p2p", "--launcher p2p --p2p-seed"),
    ("cloud", "only `recipe run`"),
];

/// What a cloud-capable command names when it cannot launch: the queue
/// variable in a build that has the feature, the feature in one that has not.
const CLOUD_LAUNCH: &str = if cfg!(feature = "cloud") {
    "BLUT_CLOUD_QUEUE"
} else {
    "`cloud` feature"
};

/// [`REMOTE`] as a command that can place cloud work refuses it.
fn launch_refusals() -> [(&'static str, &'static str); 2] {
    [REMOTE[0], ("cloud", CLOUD_LAUNCH)]
}

fn recipe_cmd(argv: &[&str]) -> super::RecipeCommand {
    match Cli::try_parse_from(argv).expect("parse").command {
        Some(Command::Recipe { cmd }) => cmd,
        other => panic!("expected a recipe command, got {other:?}"),
    }
}

// The env lock must span the awaited command: the handlers read these vars.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn recipe_run_refuses_p2p_and_cloud_before_anything_runs() {
    let _lock = lock();
    let reg = registry();
    for (launcher, names) in launch_refusals() {
        let sandbox = Sandbox::new();
        let args = sandbox.args();
        let config_dir = sandbox.dir.path().join("conf").display().to_string();
        let runs: [Vec<&str>; 3] = [
            vec!["--args", args.as_str()],
            vec!["--args", args.as_str(), "--dry-run"],
            vec![
                "--config-dir",
                config_dir.as_str(),
                "--config-name",
                "c",
                "--sweep",
                "x=1,2",
            ],
        ];
        for extra in runs {
            let mut argv = vec!["blut", "recipe", "run", "launcher_probe"];
            argv.extend(extra.iter().copied());
            argv.extend(["--launcher", launcher]);
            let err = super::run_recipe(&reg, recipe_cmd(&argv))
                .await
                .expect_err("a placement no command can make must be refused")
                .to_string();
            if placed_on_a_mesh(launcher) {
                // A p2p build places it, on a mesh this machine has not
                // joined: no identity yet, so nothing runs.
                assert!(
                    err.contains("--launcher p2p needs this machine's mesh identity"),
                    "{argv:?}: {err}"
                );
                assert!(err.contains("Nothing ran"), "{argv:?}: {err}");
            } else {
                assert!(
                    err.contains(&format!("--launcher {launcher} cannot place `recipe run`")),
                    "{argv:?}: {err}"
                );
                assert!(err.contains(names), "{argv:?}: {err}");
            }
            sandbox.assert_nothing_ran(&format!("{argv:?}"));
        }
    }
}

#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn recipe_declare_run_refuses_p2p_and_cloud_without_pointing_at_recipe_run() {
    let _lock = lock();
    let reg = registry();
    for (launcher, names) in launch_refusals() {
        let sandbox = Sandbox::new();
        let file = sandbox.dir.path().join("r.toml").display().to_string();
        let argv = [
            "blut",
            "recipe",
            "declare",
            file.as_str(),
            "--run",
            "--launcher",
            launcher,
        ];
        let err = super::run_recipe(&reg, recipe_cmd(&argv))
            .await
            .expect_err("refused")
            .to_string();
        if placed_on_a_mesh(launcher) {
            assert!(
                err.contains("--launcher p2p needs this machine's mesh identity"),
                "{err}"
            );
        } else {
            assert!(
                err.contains(&format!(
                    "--launcher {launcher} cannot place `recipe declare --run`"
                )),
                "{err}"
            );
            assert!(err.contains(names), "{err}");
        }
        sandbox.assert_nothing_ran(launcher);
    }
}

/// `recipe run` and `recipe declare --run` place `--launcher p2p` on the mesh
/// in a build with the `p2p` feature; every other command refuses it.
fn placed_on_a_mesh(launcher: &str) -> bool {
    cfg!(feature = "p2p") && launcher == "p2p"
}

/// `--p2p-*` flags with another launcher would be ignored; they are refused.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn mesh_flags_with_another_launcher_are_refused() {
    let _lock = lock();
    let reg = registry();
    let sandbox = Sandbox::new();
    let args = sandbox.args();
    let argv = [
        "blut",
        "recipe",
        "run",
        "launcher_probe",
        "--args",
        args.as_str(),
        "--p2p-seed",
        "127.0.0.1:9@00",
    ];
    let err = super::run_recipe(&reg, recipe_cmd(&argv))
        .await
        .expect_err("refused")
        .to_string();
    assert!(
        err.contains("--p2p-seed only apply to --launcher p2p"),
        "{err}"
    );
    sandbox.assert_nothing_ran("stray --p2p-seed");
}

/// With an identity but a seed that does not answer, `--launcher p2p` stops
/// before a job exists: there is no mesh to place anything on.
#[cfg(feature = "p2p")]
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn recipe_run_on_an_unreachable_mesh_runs_nothing() {
    let _lock = lock();
    let reg = registry();
    let sandbox = Sandbox::new();
    let key = sandbox.dir.path().join("identity.key");
    std::fs::write(&key, crate::p2p::crypto::KeyPair::generate().to_bytes()).unwrap();
    let peer = crate::p2p::crypto::KeyPair::generate();
    // A port nothing listens on.
    let port = std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let seed = format!(
        "127.0.0.1:{port}@{}",
        faster_hex::hex_string(peer.verifying.as_bytes())
    );
    let args = sandbox.args();
    let key_arg = key.display().to_string();
    let argv = [
        "blut",
        "recipe",
        "run",
        "launcher_probe",
        "--args",
        args.as_str(),
        "--launcher",
        "p2p",
        "--p2p-key",
        key_arg.as_str(),
        "--p2p-seed",
        seed.as_str(),
    ];
    let err = super::run_recipe(&reg, recipe_cmd(&argv))
        .await
        .expect_err("refused")
        .to_string();
    assert!(err.contains("could not reach any seed"), "{err}");
    assert!(err.contains("Nothing ran"), "{err}");
    sandbox.assert_nothing_ran("unreachable mesh");
}

#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn hpo_run_refuses_p2p_and_cloud_before_any_trial() {
    let _lock = lock();
    let reg = registry();
    for (launcher, names) in REMOTE {
        let sandbox = Sandbox::new();
        let args = sandbox.args();
        let argv = [
            "blut",
            "hpo",
            "run",
            "launcher_probe",
            "--args",
            args.as_str(),
            "--param",
            "x=uniform(0,1)",
            "--algo",
            "random",
            "--max-trials",
            "1",
            "--launcher",
            launcher,
        ];
        let cmd = match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Hpo { cmd }) => cmd,
            other => panic!("expected hpo, got {other:?}"),
        };
        let err = super::run_hpo(&reg, cmd)
            .await
            .expect_err("refused")
            .to_string();
        assert!(
            err.contains(&format!(
                "--launcher {launcher} cannot place `hpo` and `study` trials"
            )),
            "{err}"
        );
        assert!(err.contains(names), "{err}");
        sandbox.assert_nothing_ran(launcher);
    }
}

#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn study_run_refuses_p2p_and_cloud_before_any_trial() {
    let _lock = lock();
    let reg = registry();
    for (launcher, names) in REMOTE {
        let sandbox = Sandbox::new();
        let spec = sandbox.dir.path().join("study.toml");
        std::fs::write(
            &spec,
            "recipe = \"launcher_probe\"\nsampler = \"random\"\n\
             [[objectives]]\nname = \"a\"\nmetric = \"m.a\"\ndirection = \"minimize\"\n\
             [[objectives]]\nname = \"b\"\nmetric = \"m.b\"\ndirection = \"maximize\"\n\
             [space.dims.x]\ndist = \"uniform\"\nlow = 0.0\nhigh = 1.0\n",
        )
        .unwrap();
        let err = super::study::run_study(
            &reg,
            super::study::StudyCommand::Run {
                spec: spec.display().to_string(),
                args: sandbox.args(),
                max_trials: 1,
                tenant: "default".into(),
                launcher: launcher.into(),
                json: false,
            },
        )
        .await
        .expect_err("refused")
        .to_string();
        assert!(
            err.contains(&format!(
                "--launcher {launcher} cannot place `hpo` and `study` trials"
            )),
            "{err}"
        );
        assert!(err.contains(names), "{err}");
        sandbox.assert_nothing_ran(launcher);
    }
}

#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn partition_backfill_and_status_refuse_p2p_and_cloud() {
    use crate::config::partition::{PartitionDim, PartitionSet};
    let _lock = lock();
    let reg = registry();
    for (launcher, names) in REMOTE {
        let sandbox = Sandbox::new();
        let set = PartitionSet {
            name: "tags".into(),
            recipe: "launcher_probe".into(),
            dims: vec![PartitionDim {
                axis: "tag".into(),
                values: vec!["a".into()],
            }],
        };
        set.save().unwrap();
        let commands = [
            super::PartitionCommand::Backfill {
                recipe: set.recipe.clone(),
                name: set.name.clone(),
                force: false,
                missing: false,
                stale: false,
                partitions: None,
                args: sandbox.args(),
                launcher: launcher.into(),
                tenant: "default".into(),
                sync_io: false,
                json: false,
            },
            super::PartitionCommand::Status {
                recipe: set.recipe.clone(),
                name: set.name.clone(),
                args: sandbox.args(),
                launcher: launcher.into(),
                tenant: "default".into(),
                json: false,
            },
        ];
        for cmd in commands {
            let shown = format!("{cmd:?}");
            let err = super::run_partition(&reg, cmd)
                .await
                .expect_err("refused")
                .to_string();
            assert!(
                err.contains(&format!(
                    "--launcher {launcher} cannot place `partition` runs"
                )),
                "{shown}: {err}"
            );
            assert!(err.contains(names), "{err}");
            sandbox.assert_nothing_ran(&shown);
        }
    }
}

/// A job recorded with `--launcher p2p` before the refusal ran here; resuming
/// it "as it was run" would repeat the false placement. A cloud job resumes
/// on the cloud queue, so without one it is refused for that reason.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn plan_resume_refuses_a_job_recorded_with_p2p_or_cloud() {
    let _lock = lock();
    let reg = registry();
    for (launcher, names) in launch_refusals() {
        let sandbox = Sandbox::new();
        let job_id = crate::jobs::new_job_id();
        let job_dir = crate::paths::job_dir(&job_id).unwrap();
        let args = json!({ "marker": sandbox.marker() });
        super::RecipeMarker {
            name: "launcher_probe".into(),
            args: args.clone(),
            source_args: Some(args),
            resolved_handles: Default::default(),
            launcher: Some(launcher.into()),
        }
        .write_to(&job_dir)
        .unwrap();
        crate::jobs::write_state(&job_id, crate::jobs::JobState::Failed).unwrap();

        let err = super::run_plan_cmd(
            &reg,
            super::PlanCommand::Resume {
                id: job_id.clone(),
                shared_cache: false,
                sync_io: false,
                json: false,
            },
        )
        .await
        .expect_err("refused")
        .to_string();
        assert!(
            err.contains(&format!(
                "--launcher {launcher} cannot place `plan resume` of {job_id}"
            )),
            "{err}"
        );
        if launcher == "p2p" {
            assert!(err.contains("recipe run launcher_probe"), "{err}");
        }
        assert!(err.contains(names), "{err}");
        assert!(!sandbox.marker().exists(), "the resumed stage ran here");
        assert_eq!(
            crate::jobs::read_state(&job_id).unwrap(),
            crate::jobs::JobState::Failed,
            "a refused resume must leave the job as it was"
        );
    }
}

/// The local launch path itself refuses, before a job directory exists, when
/// a caller reaches it with a placement it cannot make: p2p always, cloud
/// without a queue (or without the `cloud` feature).
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn the_local_launch_path_refuses_p2p_and_cloud_before_writing_a_job() {
    use crate::config::launcher::LaunchTarget;
    let _lock = lock();
    // SAFETY: serialized by TEST_ENV_LOCK (`lock`).
    unsafe { std::env::remove_var(crate::config::launcher::CLOUD_QUEUE_ENV) };
    for target in [LaunchTarget::P2P, LaunchTarget::Cloud] {
        let sandbox = Sandbox::new();
        let plan = compile_probe(json!({ "marker": sandbox.marker() })).unwrap();
        let err = super::launch_compiled_plan(
            &crate::framework::Catalog::new(),
            "launcher_probe",
            plan,
            None,
            None,
            false,
            target,
            None,
            false,
            false,
            crate::tenant::Tenant::default(),
            None,
            crate::cli::launch_options::LaunchOptions::default(),
        )
        .await
        .expect_err("refused")
        .to_string();
        assert!(
            err.contains(&format!(
                "--launcher {} cannot place 'launcher_probe' on this path",
                target.as_str()
            )),
            "{err}"
        );
        sandbox.assert_nothing_ran(target.as_str());
    }
}

/// The fixture is not vacuous: run locally, the same recipe writes its marker.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn the_probe_recipe_runs_and_writes_its_marker_locally() {
    let _lock = lock();
    let reg = registry();
    let sandbox = Sandbox::new();
    let args = sandbox.args();
    let argv = [
        "blut",
        "recipe",
        "run",
        "launcher_probe",
        "--args",
        args.as_str(),
        "--launcher",
        "local",
    ];
    super::run_recipe(&reg, recipe_cmd(&argv))
        .await
        .expect("a local run of the probe succeeds");
    assert!(sandbox.marker().exists(), "the local run wrote its marker");
}

// ── launch custody ─────────────────────────────────────────────────────

/// `--launcher k8s` submits the whole plan to a cluster. A launch whose
/// arguments read a record marked clinical must be refused before kubectl
/// is asked anything, whether it names a recipe (judged on its compile
/// here) or a recipe file; an open one goes on to the cluster (here, a
/// kubectl that does not exist).
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn k8s_refuses_a_launch_whose_custody_is_restricted_before_kubectl() {
    let _lock = lock();
    let reg = registry();
    let mut sandbox = Sandbox::new();
    let _judged = sandbox.judge();
    sandbox.set("BLUT_K8S_IMAGE", "img:1");
    sandbox.set("BLUT_KUBECTL", sandbox.dir.path().join("no-kubectl"));
    let clinical = sandbox.clinical_record();
    let file = |name: &str, tag: &std::path::Path| {
        let path = sandbox.dir.path().join(name);
        let spec = json!({
            "name": "probe_file",
            "version": 1,
            "edges": [],
            "nodes": [{
                "stage": "launcher_probe_stage",
                "args": { "marker": sandbox.marker(), "tag": tag },
            }],
        });
        std::fs::write(&path, spec.to_string()).unwrap();
        path.display().to_string()
    };
    let open_tag = sandbox.dir.path().join("open-tag");
    for (restricted, tag) in [(true, clinical.as_path()), (false, open_tag.as_path())] {
        let args = json!({ "marker": sandbox.marker(), "tag": tag }).to_string();
        let spec = file(if restricted { "c.json" } else { "o.json" }, tag);
        let runs: [Vec<&str>; 2] = [
            vec![
                "blut",
                "recipe",
                "run",
                "launcher_probe",
                "--args",
                args.as_str(),
            ],
            vec!["blut", "recipe", "declare", spec.as_str(), "--run"],
        ];
        for mut argv in runs {
            argv.extend(["--launcher", "k8s"]);
            let err = super::run_recipe(&reg, recipe_cmd(&argv))
                .await
                .expect_err("no cluster here")
                .to_string();
            if restricted {
                assert!(
                    err.contains("--launcher k8s cannot place")
                        && err.contains("launch custody is restricted")
                        && err.contains("Nothing ran"),
                    "{argv:?}: {err}"
                );
            } else {
                assert!(!err.contains("launch custody"), "{argv:?}: {err}");
            }
            sandbox.assert_nothing_ran(&format!("{argv:?}"));
        }
    }
}

/// `--launcher slurm` and `--launcher ray` hand the plan's stages to a
/// cluster, and were gated by the tenant and argument markers only: a launch
/// that read a record marked clinical by path was submitted. It is refused
/// before a job exists; an open launch runs.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn ray_refuses_a_launch_whose_custody_is_restricted() {
    let _lock = lock();
    let reg = registry();
    let sandbox = Sandbox::new();
    let _judged = sandbox.judge();
    let clinical = sandbox.clinical_record();
    let args = json!({ "marker": sandbox.marker(), "tag": clinical }).to_string();
    let argv = [
        "blut",
        "recipe",
        "run",
        "launcher_probe",
        "--args",
        args.as_str(),
        "--launcher",
        "ray",
    ];
    let err = super::run_recipe(&reg, recipe_cmd(&argv))
        .await
        .expect_err("refused")
        .to_string();
    assert!(
        err.contains("--launcher ray cannot place 'launcher_probe'")
            && err.contains("launch custody is restricted")
            && err.contains("Nothing ran"),
        "{err}"
    );
    sandbox.assert_nothing_ran("a restricted ray launch");
    let open = json!({ "marker": sandbox.marker(), "tag": "a" }).to_string();
    let argv = [
        "blut",
        "recipe",
        "run",
        "launcher_probe",
        "--args",
        open.as_str(),
        "--launcher",
        "ray",
    ];
    super::run_recipe(&reg, recipe_cmd(&argv)).await.unwrap();
    assert!(sandbox.marker().exists(), "an open ray launch ran");
}

/// An hpo study records its custody (`custody.json`), judged over its
/// search space as well as its arguments: a choice that names a record
/// marked clinical makes the study Restricted, even when the trials drawn
/// so far did not take it.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn an_hpo_study_records_the_custody_of_its_search_space() {
    let _lock = lock();
    let reg = registry();
    for restricted in [true, false] {
        let sandbox = Sandbox::new();
        let _judged = sandbox.judge();
        let clinical = sandbox.clinical_record();
        let args = sandbox.args();
        let param = if restricted {
            format!("tag=choice(a,{})", clinical.display())
        } else {
            "tag=choice(a,b)".to_string()
        };
        let argv = [
            "blut",
            "hpo",
            "run",
            "launcher_probe",
            "--args",
            args.as_str(),
            "--param",
            param.as_str(),
            "--algo",
            "random",
            "--max-trials",
            "1",
            "--metric",
            "m.loss",
            "--mode",
            "min",
        ];
        let cmd = match Cli::try_parse_from(argv).expect("parse").command {
            Some(Command::Hpo { cmd }) => cmd,
            other => panic!("expected hpo, got {other:?}"),
        };
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(120),
            super::run_hpo(&reg, cmd),
        )
        .await
        .expect("the study ends");
        let jobs = crate::jobs::list_jobs().unwrap();
        assert_eq!(jobs.len(), 1, "{jobs:?}");
        let want = if restricted {
            blut_types::trust::VerdictWord::Restricted
        } else {
            blut_types::trust::VerdictWord::Open
        };
        assert_eq!(sandbox.custody(&jobs[0].id), Some(want), "{param}");
    }
}

/// `plan resume` judged a job stricter than its launch did (its arguments
/// now read a record marked clinical) and kept its nodes here, but never
/// recorded it, and a job launched with no custody was read as Internal.
/// A resume is judged into `resume-N` and logged: the job's custody is the
/// stricter of its record and the resume, and a job with no v2 record is
/// withheld (Restricted here) and gets none.
#[allow(clippy::await_holding_lock)]
#[tokio::test]
async fn resume_is_the_stricter_verdict_and_a_legacy_job_stays_withheld() {
    use blut_types::trust::VerdictWord;
    let _lock = lock();
    let reg = registry();
    let sandbox = Sandbox::new();
    let _judged = sandbox.judge();
    let clinical = sandbox.clinical_record();
    let resume = |job: String| {
        let reg = &reg;
        async move {
            super::run_plan_cmd(
                reg,
                super::PlanCommand::Resume {
                    id: job,
                    shared_cache: false,
                    sync_io: false,
                    json: false,
                },
            )
            .await
        }
    };
    let launch = |job: &str, args: serde_json::Value| {
        let dir = crate::paths::job_dir(job).unwrap();
        super::RecipeMarker {
            name: "launcher_probe".into(),
            args: args.clone(),
            source_args: Some(args),
            resolved_handles: Default::default(),
            launcher: None,
        }
        .write_to(&dir)
        .unwrap();
        crate::jobs::write_state(job, crate::jobs::JobState::Failed).unwrap();
    };
    let record_open = |job: &str| {
        crate::custody::gate::JudgedLaunch::judge(
            job,
            &crate::paths::jobs_dir().unwrap().join(job),
            &crate::tenant::Tenant::default(),
            crate::custody::LaunchInputs::default(),
            None,
            &[],
        )
        .record_in(&crate::lineage_db::LineageDb::empty().unwrap())
        .unwrap()
    };
    // Launched open; its arguments now read a clinical record.
    let job = crate::jobs::new_job_id();
    launch(&job, json!({ "marker": sandbox.marker(), "tag": clinical }));
    record_open(&job);
    assert_eq!(sandbox.custody(&job), Some(VerdictWord::Open));
    crate::custody::gate::printed_verdicts();
    resume(job.clone()).await.unwrap();
    assert_eq!(sandbox.custody(&job), Some(VerdictWord::Restricted));
    let printed = crate::custody::gate::printed_verdicts();
    assert!(
        printed
            .iter()
            .any(|line| line.starts_with("custody: restricted (") && line.contains(&job)),
        "the resume prints its verdict: {printed:?}"
    );
    let dir = crate::paths::jobs_dir().unwrap().join(&job);
    assert!(
        crate::custody::record::read_log(&dir)
            .unwrap()
            .iter()
            .any(|entry| matches!(entry, crate::custody::LogEntry::Resumed { .. })),
        "the resume is logged"
    );
    assert_eq!(
        crate::custody::record::read_runtime_inputs(&dir)
            .unwrap()
            .len(),
        1,
        "and judged into resume-1"
    );
    // Launched open, resumed open: it stays open.
    let open = crate::jobs::new_job_id();
    launch(
        &open,
        json!({ "marker": sandbox.dir.path().join("open-ran") }),
    );
    record_open(&open);
    resume(open.clone()).await.unwrap();
    assert_eq!(sandbox.custody(&open), Some(VerdictWord::Open));
    // A job with no custody record: withheld, and Restricted while it runs.
    let legacy = "20261201-000000-000000001";
    launch(
        legacy,
        json!({ "marker": sandbox.dir.path().join("legacy-ran") }),
    );
    resume(legacy.to_string()).await.unwrap();
    assert_eq!(sandbox.custody(legacy), None, "no record is made up for it");
    let printed = crate::custody::gate::printed_verdicts();
    assert!(
        printed
            .iter()
            .any(|line| line.starts_with("custody: restricted (unjudgeable")),
        "{printed:?}"
    );
    // Nothing of a v2 record is made up for it, so every reader of one
    // (the sidecars, the export) withholds it (§12).
    let legacy_dir = crate::paths::jobs_dir().unwrap().join(legacy);
    for file in [
        blut_types::trust::CUSTODY_RECORD,
        blut_types::trust::CUSTODY_INPUTS,
        blut_types::trust::CUSTODY_INPUTS_DIR,
        blut_types::trust::CUSTODY_LOG,
    ] {
        assert!(!legacy_dir.join(file).exists(), "{file}");
    }
    assert_eq!(
        crate::custody::record::effective_in(&legacy_dir).unwrap(),
        VerdictWord::Restricted,
        "a legacy job stays withheld"
    );
}
