// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Brian Lam
//! Package EX-arms (BLUT 0.4): `blut exp arm …`, the parent of an arm, the
//! checks every arm passes and the engine's own arms (docs/EXPERIMENTS.md §9
//! "EX-arms"). Only the public API and `run_from` are used.
//!
//! Script arms resolve through SA-script's `target::resolve`, which is tested
//! there; the preflight call of `arm new --script` is a unit test in
//! src/cli/exp/arm.rs, which passes its own preflight.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blut::commands::spec::CommandSpec;
use blut::commands::stage::{CommandGpuStage, CommandStage};
use blut::exp::arms::{self, ArmContext, NewRequest, ResolveOptions};
use blut::exp::champion::Sources;
use blut::exp::ledger::ExpLedger;
use blut::exp::spec::{self, SpecSearch};
use blut::framework::stage::StageDyn;
use blut::framework::{CompiledPlan, Cookbook, RecipeError, Registry};
use blut::model_registry::{self as mr, ChampionEvidence, ChampionExpectation, ModelOrigin};
use blut::recipes::recipe::{Course, RecipeDef, schema_of};
use blut_types::experiment::*;
use serde::Deserialize;
use serde_json::{Value, json};

const MODEL: &str = "digits";
const EXP: &str = "digits";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn fixtures() -> PathBuf {
    root().join("tests/fixtures/exp_arms")
}

fn tenant() -> String {
    spec::tenant_key("default")
}

// ── a toy cookbook ──────────────────────────────────────────────────

#[derive(Deserialize, schemars::JsonSchema)]
#[allow(dead_code)]
struct TrainArgs {
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    run: Option<String>,
    #[serde(default = "default_lr")]
    lr: f64,
    #[serde(default = "default_width")]
    width: u32,
    #[serde(default)]
    data: String,
}

fn default_lr() -> f64 {
    0.001
}

fn default_width() -> u32 {
    4
}

/// A command node that every platform accepts: an argv, not a shell string
/// (Windows has no POSIX shell), in a folder that is absolute there too.
fn command(id: &str) -> Value {
    let cwd = if cfg!(windows) { r"C:\w" } else { "/w" };
    serde_json::to_value(CommandSpec::from_argv(id, vec!["true".into()], cwd)).unwrap()
}

/// Prepares, then trains. A width above 100 does not compile.
fn compile_train(args: Value) -> Result<CompiledPlan, RecipeError> {
    let parsed: TrainArgs =
        serde_json::from_value(args.clone()).map_err(|e| RecipeError::InvalidArgs {
            field: None,
            message: format!("toy_train: {e}"),
        })?;
    if parsed.width > 100 {
        return Err(RecipeError::CompileFailed(format!(
            "width {} does not fit the toy GPU",
            parsed.width
        )));
    }
    let stages: Vec<Arc<dyn StageDyn>> = vec![Arc::new(CommandStage), Arc::new(CommandGpuStage)];
    let nodes = stages
        .into_iter()
        .enumerate()
        .map(|(i, stage)| (stage, command(&format!("n{i}"))))
        .collect();
    CompiledPlan::from_erased_graph("toy_train", args, nodes, Vec::new())
        .map_err(|e| RecipeError::CompileFailed(e.to_string()))
}

fn train_schema() -> Value {
    schema_of::<TrainArgs>()
}

static TOY_TRAIN: RecipeDef = RecipeDef {
    name: "toy_train",
    description: "a toy recipe of tests/exp_arms.rs",
    backend_id: "toy",
    category: Course::Train,
    input_kinds: &[],
    output_kind: "toy",
    schedule: None,
    args_schema_fn: train_schema,
    compile_fn: compile_train,
};

struct Toy;

impl Cookbook for Toy {
    fn name(&self) -> &'static str {
        "toy"
    }
    fn recipes(&self) -> &'static [&'static RecipeDef] {
        static RECIPES: &[&RecipeDef] = &[&TOY_TRAIN];
        RECIPES
    }
}

fn registry() -> Registry {
    let mut reg = Registry::new();
    reg.register(Box::new(Toy));
    reg
}

// ── a hermetic environment ──────────────────────────────────────────

/// One test that reads or changes the process environment at a time.
static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Holds the lock and points every BLUT state directory into a temp dir for
/// the test's life, restoring the environment on drop. The experiment
/// `digits` is in `$BLUT_EXP_DIR`.
struct Sandbox {
    dir: tempfile::TempDir,
    saved: Vec<(&'static str, Option<OsString>)>,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl Sandbox {
    fn new() -> Self {
        let lock = ENV_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let mut sandbox = Self {
            dir: tempfile::tempdir().unwrap(),
            saved: Vec::new(),
            _lock: lock,
        };
        let root = sandbox.path().to_path_buf();
        for name in ["home", "jobs", "data", "experiments/digits"] {
            std::fs::create_dir_all(root.join(name)).unwrap();
        }
        std::fs::copy(
            fixtures().join("digits/experiment.toml"),
            root.join("experiments/digits/experiment.toml"),
        )
        .unwrap();
        for (key, rel) in [
            ("HOME", "home"),
            ("XDG_DATA_HOME", "xdg-data"),
            ("XDG_CONFIG_HOME", "xdg-config"),
            ("XDG_CACHE_HOME", "xdg-cache"),
            ("XDG_STATE_HOME", "xdg-state"),
            ("LAMU_TRAIN_DATA_DIR", "data"),
            ("LAMU_TRAIN_JOBS_DIR", "jobs"),
            ("LAMU_TRAIN_CACHE_DIR", "global-cache"),
            ("LAMU_MEMORY_DB", "data/datasets.db"),
            ("BLUT_REGISTRY_DB", "registry.db"),
            ("BLUT_EXP_STATE_DIR", "exp"),
            ("BLUT_EXP_DIR", "experiments"),
            ("BLUT_CODE_DIR", "code"),
            ("BLUT_COOKBOOKS_FILE", "cookbooks.json"),
            ("BLUT_ADMISSION_DIR", "admission"),
            ("BLUT_BROKER_CONFIG", "absent-broker.toml"),
            ("BLUT_SYSTEMD_RUN", "no-systemd-run"),
            ("BLUT_SYSTEMCTL", "no-systemctl"),
        ] {
            sandbox.set(key, Some(root.join(rel).as_os_str()));
        }
        sandbox.set("BLUT_ACTOR", Some(OsStr::new("tester")));
        sandbox.set("BLUT_AGENT_ID", None);
        sandbox.set("BLUT_REMOTE_CACHE", None);
        sandbox
    }

    /// Set (or, with `None`, remove) `key` for the test's life.
    fn set(&mut self, key: &'static str, value: Option<&OsStr>) {
        self.saved.push((key, std::env::var_os(key)));
        // SAFETY: ENV_LOCK serializes every env mutation in this binary.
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

    fn spec_dir(&self) -> PathBuf {
        self.path().join("experiments/digits")
    }

    fn ledger(&self) -> ExpLedger {
        ExpLedger::at(self.path().join("data/exp-ledger.jsonl"))
    }

    fn registry_conn(&self) -> rusqlite::Connection {
        mr::open_at(&self.path().join("registry.db")).unwrap()
    }

    /// The experiment, its files and records as they are now.
    fn ctx(&self) -> ArmContext {
        let search = SpecSearch::from_env(None).unwrap();
        ArmContext::load(Sources::from_env().unwrap(), EXP, "default", &search).unwrap()
    }

    /// Write `text` as arm `arm`'s file.
    fn arm_file(&self, arm: &str, text: &str) {
        let dir = self.spec_dir().join("arms");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{arm}.toml")), text).unwrap();
    }

    /// Job `job` ran `toy_train` with `args`.
    fn job(&self, job: &str, args: Value) -> PathBuf {
        let dir = self.path().join("jobs").join(job);
        std::fs::create_dir_all(&dir).unwrap();
        let marker = json!({"name": "toy_train", "args": args});
        std::fs::write(dir.join("recipe.json"), marker.to_string()).unwrap();
        dir
    }

    /// Make `hash` the first champion, trained by `job` when one is named.
    fn champion(&self, hash: &str, job: Option<&str>) {
        let mut conn = self.registry_conn();
        let t = tenant();
        mr::claim_name(&conn, &t, MODEL, EXP, 1).unwrap();
        mr::register(&conn, hash, MODEL, &t, job, 2).unwrap();
        if let Some(job) = job {
            mr::record_origin(&conn, &ModelOrigin::new(hash, &t, MODEL, job), 2).unwrap();
        }
        let decider = Decider::Bootstrap {
            actor: "tester".into(),
            reason: "the first one".into(),
        };
        let ev = ChampionEvidence::new(EXP, ChampionPins::new("suite-1", ""), decider);
        mr::promote_champion(
            &mut conn,
            hash,
            &t,
            MODEL,
            &ev,
            PromotionPolicy::Approve,
            &ChampionExpectation::default(),
            &[],
            None,
            3,
        )
        .unwrap();
    }

    /// The champion is the checkpoint of job `job-champ`, which ran with
    /// `lr = 0.01`.
    fn champion_by_job(&self) -> String {
        self.job(
            "job-champ",
            json!({"lr": 0.01, "width": 4, "data": "/d", "seed": 3, "run": "r"}),
        );
        let hash = h('a');
        self.champion(&hash, Some("job-champ"));
        hash
    }

    fn append(&self, record: impl Into<ExpRecord>) {
        self.ledger().append(&record.into()).unwrap();
    }

    fn kinds(&self) -> Vec<&'static str> {
        self.ledger()
            .read()
            .unwrap()
            .records
            .iter()
            .map(ExpRecord::kind_name)
            .collect()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        for (key, value) in self.saved.drain(..).rev() {
            // SAFETY: ENV_LOCK is still held.
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

/// A hash made of one repeated hex digit.
fn h(c: char) -> String {
    std::iter::repeat_n(c, 64).collect()
}

/// `blut exp <args>` in this process; the exit code and the error.
async fn exp(args: &[&str]) -> (i32, String) {
    let argv: Vec<OsString> = ["blut", "exp"]
        .into_iter()
        .chain(args.iter().copied())
        .map(OsString::from)
        .collect();
    match blut::cli::run_from(registry(), argv).await {
        Ok(()) => (0, String::new()),
        Err(error) => (blut::cli::exit_code_of(&error), format!("{error:#}")),
    }
}

fn arm(name: &str, parent: &str, set: &str) -> String {
    format!(
        "schema = \"blut.arm/v1\"\nname = \"{name}\"\nhypothesis = \"it helps\"\n\
         author = {{ kind = \"user\", id = \"tester\" }}\n\n[parent]\nreference = \"{parent}\"\n\n\
         [set]\n{set}\n"
    )
}

fn resolve(sandbox: &Sandbox, name: &str, opts: &ResolveOptions) -> Result<ResolvedArm, String> {
    arms::resolve_named(&registry(), &sandbox.ctx(), name, opts)
        .map(|(_, resolved)| resolved)
        .map_err(|e| format!("{e}"))
}

/// Register arm `name` from its file, as `exp submit` does.
fn register(sandbox: &Sandbox, name: &str) -> ArmCreated {
    let ctx = sandbox.ctx();
    let (spec, resolved) =
        arms::resolve_named(&registry(), &ctx, name, &ResolveOptions::new()).unwrap();
    let text = std::fs::read(spec::arm_path(&ctx.dir, name).unwrap()).unwrap();
    let created = arms::created_record(&ctx, &spec, &resolved, &arms::sha256_hex(&text), 10)
        .unwrap()
        .expect("a first revision");
    sandbox.append(created.clone());
    created
}

// ── the parent ──────────────────────────────────────────────────────

/// `@champion` resolves through the champion's origin job; without a
/// champion, without an origin, or with a champion moved outside `blut exp`,
/// resolution fails closed with the command that fixes it.
#[tokio::test]
async fn the_champion_parent_fails_closed() {
    let sandbox = Sandbox::new();
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "wide",
        "--hypothesis",
        "w",
        "--set",
        "width=8",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("has no champion yet"), "{error}");
    assert!(
        error.contains("blut exp champion set digits job:<id>"),
        "{error}"
    );

    // A champion set by bare hash: its config is unknown.
    sandbox.champion(&h('b'), None);
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "wide",
        "--hypothesis",
        "w",
        "--set",
        "width=8",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(
        error.contains("set the champion by job:<id> so its config is known"),
        "{error}"
    );
    assert!(!sandbox.spec_dir().join("arms/wide.toml").exists());

    // A champion moved by a plain `model promote` of an older binary.
    let c = h('c');
    let conn = sandbox.registry_conn();
    mr::register(&conn, &c, MODEL, &tenant(), None, 5).unwrap();
    conn.execute_batch(&format!(
        "UPDATE model_pointers SET model_hash = '{c}', updated_at = 6 \
           WHERE name = '{MODEL}' AND alias = 'champion'; \
         INSERT INTO model_pointer_history (tenant, name, alias, model_hash, moved_at, kind) \
           VALUES ('{t}', '{MODEL}', 'champion', '{c}', 6, 'promote');",
        t = tenant()
    ))
    .unwrap();
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "wide",
        "--hypothesis",
        "w",
        "--set",
        "width=8",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(
        error.contains("blut exp champion rescore digits"),
        "{error}"
    );
    assert!(error.contains("blut exp rollback digits"), "{error}");
}

#[tokio::test]
async fn the_champion_parent_gives_its_jobs_arguments() {
    let sandbox = Sandbox::new();
    let hash = sandbox.champion_by_job();
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "wide",
        "--hypothesis",
        "w",
        "--set",
        "width=8",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    let resolved = resolve(&sandbox, "wide", &ResolveOptions::new()).unwrap();
    assert_eq!(resolved.parent.model.as_deref(), Some(hash.as_str()));
    assert_eq!(resolved.parent.job.as_deref(), Some("job-champ"));
    assert!(resolved.parent.champion_seq.is_some());
    // The job's trial keys are not the arm's; its other arguments are.
    assert_eq!(
        resolved.args,
        json!({"lr": 0.01, "width": 8, "data": "/d"}),
        "seed and run are stripped"
    );
    let deltas: Vec<(&str, DeltaOrigin)> = resolved
        .deltas
        .iter()
        .map(|d| (d.path.as_str(), d.origin))
        .collect();
    assert_eq!(deltas, [("width", DeltaOrigin::Set)]);
    // The file records the parent it was written against.
    let text = std::fs::read_to_string(sandbox.spec_dir().join("arms/wide.toml")).unwrap();
    assert!(text.contains("job = \"job-champ\""), "{text}");
    assert!(text.contains("champion_seq = "), "{text}");
}

/// An HPO job needs `:<trial>`, and the trial's overlay is laid over the base
/// arguments; a plain job refuses one.
#[tokio::test]
async fn an_hpo_parent_needs_its_trial() {
    let sandbox = Sandbox::new();
    let hpo = sandbox.job("job-hpo", json!({"lr": 0.5, "width": 4, "data": "/d"}));
    std::fs::write(
        hpo.join("hpo.json"),
        json!({
            "recipe": "toy_train", "algo": "random", "metric": "accuracy", "mode": "max",
            "budget_key": "epochs", "trial_of_topo": [],
            "trials": [
                {"trial_id": 0, "overlay": [["lr", 0.1]], "n_nodes": 2},
                {"trial_id": 1, "overlay": [["lr", 0.2], ["width", 16]], "n_nodes": 2}
            ]
        })
        .to_string(),
    )
    .unwrap();
    sandbox.job("job-plain", json!({"lr": 0.5}));
    sandbox.arm_file("a", &arm("a", "job:job-hpo", "width = 8"));
    let error = resolve(&sandbox, "a", &ResolveOptions::new()).unwrap_err();
    assert!(error.contains("job:job-hpo:<trial>"), "{error}");

    sandbox.arm_file("b", &arm("b", "job:job-hpo:1", "width = 8"));
    let resolved = resolve(&sandbox, "b", &ResolveOptions::new()).unwrap();
    assert_eq!(resolved.args["lr"], json!(0.2));
    assert_eq!(resolved.args["width"], json!(8));

    sandbox.arm_file("c", &arm("c", "job:job-hpo:7", "width = 8"));
    let error = resolve(&sandbox, "c", &ResolveOptions::new()).unwrap_err();
    assert!(error.contains("has no trial 7"), "{error}");

    sandbox.arm_file("d", &arm("d", "job:job-plain:1", "width = 8"));
    let error = resolve(&sandbox, "d", &ResolveOptions::new()).unwrap_err();
    assert!(error.contains("not an HPO job"), "{error}");
}

/// `arm:` parents resolve from the ledger or from their files, and a loop is
/// named.
#[tokio::test]
async fn arm_parents_chain_and_cycles_are_refused() {
    let sandbox = Sandbox::new();
    sandbox.arm_file("base", &arm("base", "defaults", "width = 8"));
    sandbox.arm_file("next", &arm("next", "arm:base", "lr = 0.5"));
    let next = resolve(&sandbox, "next", &ResolveOptions::new()).unwrap();
    assert_eq!(next.args["width"], json!(8));
    assert_eq!(next.args["lr"], json!(0.5));
    assert!(
        next.warnings
            .iter()
            .any(|w| w.contains("not registered yet")),
        "{:?}",
        next.warnings
    );

    sandbox.arm_file("x", &arm("x", "arm:y", "width = 9"));
    sandbox.arm_file("y", &arm("y", "arm:x", "width = 10"));
    let error = resolve(&sandbox, "x", &ResolveOptions::new()).unwrap_err();
    assert!(error.contains("cycle: x -> y -> x"), "{error}");
}

/// A champion that moved since the arm was written is a warning, never an
/// error.
#[tokio::test]
async fn a_stale_parent_warns() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    sandbox.arm_file(
        "wide",
        &arm("wide", "@champion", "width = 8").replace(
            "reference = \"@champion\"",
            "reference = \"@champion\"\nchampion_seq = 999\nfingerprint = \"0123456789abcdef\"",
        ),
    );
    let resolved = resolve(&sandbox, "wide", &ResolveOptions::new()).unwrap();
    let warnings = resolved.warnings.join("\n");
    assert!(warnings.contains("the champion has moved"), "{warnings}");
    assert!(warnings.contains("no longer the config"), "{warnings}");
}

// ── identity ────────────────────────────────────────────────────────

/// An arm equal to its parent needs --control; an arm equal to another open
/// arm is refused by name.
#[tokio::test]
async fn equal_configs_are_refused_unless_a_control() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    let (code, error) = exp(&["arm", "new", EXP, "same", "--hypothesis", "noise"]).await;
    assert_eq!(code, 2, "{error}");
    assert!(
        error.contains("same config as its parent @champion"),
        "{error}"
    );
    assert!(error.contains("--control"), "{error}");
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "same",
        "--hypothesis",
        "noise",
        "--control",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    // `lr=0.01` is the champion's own value, so that arm is the champion too.
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "same2",
        "--hypothesis",
        "x",
        "--set",
        "lr=0.01",
    ])
    .await;
    assert_eq!(code, 2, "{error}");

    sandbox.arm_file("a", &arm("a", "@champion", "width = 8"));
    register(&sandbox, "a");
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "b",
        "--hypothesis",
        "w",
        "--set",
        "width=8",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("same config as arm `a`"), "{error}");
}

/// A config killed by hand, or rejected by a config-level verdict, needs
/// --revive; a checkpoint-level reject only warns.
#[tokio::test]
async fn closed_configs_need_revive_unless_judged_on_one_checkpoint() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    sandbox.arm_file("a", &arm("a", "@champion", "width = 8"));
    // Killing an arm that only has a file registers it first.
    let (code, error) = exp(&["arm", "kill", EXP, "a", "--reason", "diverges"]).await;
    assert_eq!(code, 0, "{error}");
    assert_eq!(sandbox.kinds(), ["arm_created", "arm_disposition"]);
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "b",
        "--hypothesis",
        "w",
        "--set",
        "width=8",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(
        error.contains("arm `a` with this config was killed"),
        "{error}"
    );
    assert!(error.contains("--revive"), "{error}");
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "b",
        "--hypothesis",
        "w",
        "--set",
        "width=8",
        "--revive",
        "the data was fixed",
    ])
    .await;
    assert_eq!(code, 0, "{error}");

    // A reject on one checkpoint judged that checkpoint, not the config.
    sandbox.arm_file("c", &arm("c", "@champion", "width = 16"));
    let c = register(&sandbox, "c");
    let reject = |level, id: &str| {
        let v = ExpVerdict::new(
            EXP,
            tenant(),
            "c",
            &c.config_fingerprint,
            level,
            h('a'),
            Decision::Reject { reasons: vec![] },
        );
        VerdictRecorded::new(11, id, v, VerdictAction::AwaitingApproval, "test")
    };
    sandbox.append(reject(StatsLevel::Checkpoint, "verdict-c1"));
    sandbox.append(
        ArmDisposition::new(
            tenant(),
            EXP,
            12,
            "c",
            ArmState::Rejected,
            "worse",
            "tester",
        )
        .with_reference("verdict-c1".to_string()),
    );
    sandbox.arm_file("d", &arm("d", "@champion", "width = 16"));
    let resolved = resolve(&sandbox, "d", &ResolveOptions::new()).unwrap();
    assert!(
        resolved
            .warnings
            .iter()
            .any(|w| w.contains("one checkpoint")),
        "{:?}",
        resolved.warnings
    );
    // The same reject at config level refuses.
    sandbox.append(ArmDisposition::new(
        tenant(),
        EXP,
        13,
        "c",
        ArmState::Revived,
        "again",
        "tester",
    ));
    sandbox.append(reject(StatsLevel::Config, "verdict-c2"));
    sandbox.append(
        ArmDisposition::new(
            tenant(),
            EXP,
            14,
            "c",
            ArmState::Rejected,
            "worse",
            "tester",
        )
        .with_reference("verdict-c2".to_string()),
    );
    let error = resolve(&sandbox, "d", &ResolveOptions::new()).unwrap_err();
    assert!(error.contains("was rejected"), "{error}");
    let revived = ResolveOptions::new().with_revive(Some("new data".to_string()));
    resolve(&sandbox, "d", &revived).unwrap();
}

// ── the engine's arms ───────────────────────────────────────────────

/// The replicate arm has the champion's config and is named after it; the
/// identity checks do not apply to it; a champion without origin cannot be
/// replicated; no person can name an arm `champion-…`.
#[tokio::test]
async fn the_replicate_arm_is_the_champions_config() {
    let sandbox = Sandbox::new();
    sandbox.champion(&h('b'), None);
    let error = arms::resolve_replicate(&registry(), &sandbox.ctx()).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("set the champion by job:<id> so its config is known"),
        "{error}"
    );

    let sandbox = {
        drop(sandbox);
        Sandbox::new()
    };
    sandbox.champion_by_job();
    let first = arms::resolve_replicate(&registry(), &sandbox.ctx()).unwrap();
    let fp = first.resolved.fingerprint.clone();
    assert_eq!(
        first.resolved.parent.fingerprint.as_deref(),
        Some(fp.as_str())
    );
    assert_eq!(first.resolved.arm, replicate_arm_name(&fp));
    assert!(first.spec.control);
    // Registered, it is still not a duplicate of itself; resolving again
    // gives the same arm.
    let created = arms::created_record(&sandbox.ctx(), &first.spec, &first.resolved, "", 9)
        .unwrap()
        .unwrap();
    sandbox.append(created);
    let again = arms::resolve_replicate(&registry(), &sandbox.ctx()).unwrap();
    assert_eq!(again.resolved.arm, first.resolved.arm);
    assert_eq!(again.resolved.fingerprint, fp);
    // A person's arm with that config duplicates nothing reserved, but it is
    // the parent's config.
    let name = first.resolved.arm.clone();
    let (code, error) = exp(&["arm", "new", EXP, &name, "--hypothesis", "mine"]).await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("reserved"), "{error}");
    let (code, error) = exp(&["arm", "new", EXP, "champion-r-x", "--hypothesis", "mine"]).await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("reserved"), "{error}");
}

#[tokio::test]
async fn the_bootstrap_arm_is_the_engines() {
    let sandbox = Sandbox::new();
    let boot = arms::resolve_bootstrap(&registry(), &sandbox.ctx()).unwrap();
    assert_eq!(boot.resolved.arm, BOOTSTRAP_ARM);
    assert_eq!(boot.spec.name, BOOTSTRAP_ARM);
    assert!(boot.spec.control);
    assert_eq!(boot.resolved.parent.reference, "defaults");
    assert_eq!(boot.resolved.args["width"], json!(4));
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "champion-0",
        "--hypothesis",
        "mine",
        "--from",
        "defaults",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("reserved"), "{error}");
}

// ── checks ──────────────────────────────────────────────────────────

/// An argument the recipe does not compile with refuses the arm; so does a
/// recipe this binary does not have, by name.
#[tokio::test]
async fn compile_failures_and_missing_recipes_are_refused() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "huge",
        "--hypothesis",
        "w",
        "--set",
        "width=1000",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("does not compile"), "{error}");
    assert!(error.contains("toy GPU"), "{error}");
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "typo",
        "--hypothesis",
        "w",
        "--set",
        "widht=8",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("width"), "a did-you-mean: {error}");
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "lock",
        "--hypothesis",
        "w",
        "--set",
        "data=/x",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("data"), "{error}");

    let mut ctx = sandbox.ctx();
    ctx.spec.recipe = "toy_missing".to_string();
    let error = arms::draft(
        &registry(),
        &ctx,
        &NewRequest::new("w", "w").with_set(vec!["width=8".into()]),
        0,
        true,
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("recipe `toy_missing` is not in this binary"),
        "{error}"
    );
}

/// `arm check` exits 0 for an arm that passes and 2 for one that does not.
/// (Exit 1, a failed preflight, is a unit test with its own preflight.)
#[tokio::test]
async fn check_exit_codes() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    sandbox.arm_file("good", &arm("good", "@champion", "width = 8"));
    sandbox.arm_file("bad", &arm("bad", "@champion", "widht = 8"));
    assert_eq!(exp(&["arm", "check", EXP, "good"]).await.0, 0);
    assert_eq!(
        exp(&["arm", "check", EXP, "good", "--no-preflight"])
            .await
            .0,
        0
    );
    let (code, error) = exp(&["arm", "check", EXP, "bad"]).await;
    assert_eq!(code, 2, "{error}");
    let (code, _) = exp(&["arm", "check", EXP, "absent"]).await;
    assert_eq!(code, 2);
    for verb in [["arm", "list", EXP], ["arm", "show", EXP]] {
        let mut args = verb.to_vec();
        if verb[1] == "show" {
            args.push("good");
        }
        assert_eq!(exp(&args).await.0, 0, "{args:?}");
    }
    assert_eq!(exp(&["arm", "diff", EXP, "good", "--json"]).await.0, 0);
    let (code, _) = exp(&["arm", "list", EXP]).await;
    assert_eq!(code, 0);
}

// ── lifecycle ───────────────────────────────────────────────────────

/// Two `arm new` of one name at once give one file.
#[tokio::test]
async fn concurrent_new_arms_of_one_name_give_one_file() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    let ctx = sandbox.ctx();
    let req = NewRequest::new("wide", "w").with_set(vec!["width=8".into()]);
    let drafts: Vec<_> = (0..2)
        .map(|_| arms::draft(&registry(), &ctx, &req, 0, true).unwrap())
        .collect();
    let barrier = std::sync::Barrier::new(2);
    let wins = std::thread::scope(|scope| {
        let handles: Vec<_> = drafts
            .iter()
            .map(|draft| {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    arms::write(draft).is_ok()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .filter(|won| *won)
            .count()
    });
    assert_eq!(wins, 1);
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "wide",
        "--hypothesis",
        "w",
        "--set",
        "width=9",
    ])
    .await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("has a file already"), "{error}");
}

/// A changed arm file is refused while a trial is live or once one is
/// scored, and becomes revision 2 when every trial of it failed.
#[tokio::test]
async fn a_changed_arm_is_a_new_revision_until_a_trial_counts() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    sandbox.arm_file("a", &arm("a", "@champion", "width = 8"));
    let first = register(&sandbox, "a");
    let t = tenant();
    let queued = TrialQueued::new(&t, EXP, 20, "a", 0, 0, TrialPurpose::Challenger)
        .with_config_fingerprint(first.config_fingerprint.clone());
    sandbox.append(queued.clone());

    // Unchanged: nothing to register.
    let ctx = sandbox.ctx();
    let (spec_a, resolved) =
        arms::resolve_named(&registry(), &ctx, "a", &ResolveOptions::new()).unwrap();
    assert_eq!(
        arms::created_record(&ctx, &spec_a, &resolved, &first.spec_sha256, 21).unwrap(),
        None
    );
    // Changed while a trial is queued: refused, naming rebase.
    sandbox.arm_file("a", &arm("a", "@champion", "width = 9"));
    let changed = |sandbox: &Sandbox| {
        let ctx = sandbox.ctx();
        let (spec, resolved) =
            arms::resolve_named(&registry(), &ctx, "a", &ResolveOptions::new()).unwrap();
        let text = std::fs::read(sandbox.spec_dir().join("arms/a.toml")).unwrap();
        arms::created_record(&ctx, &spec, &resolved, &arms::sha256_hex(&text), 22)
    };
    let error = changed(&sandbox).unwrap_err();
    assert!(error.contains("blut exp arm rebase digits a"), "{error}");
    assert!(error.contains("a-r2"), "{error}");

    // Its one trial failed: the file may change, as revision 2.
    let trial = trial_id(EXP, "a", 0);
    let started = TrialStarted::new(&t, EXP, 23, &trial, TrialRole::Train, 1, "job-a0");
    sandbox.append(started.clone());
    sandbox.append(TrialEnded::new(&started, 24, TrialOutcome::Failed));
    let second = changed(&sandbox).unwrap().expect("a new revision");
    assert_eq!(second.revision, 2);
    assert_ne!(second.config_fingerprint, first.config_fingerprint);
    sandbox.append(second);

    // A scorecard closes it for good.
    let subject = ScoredSubject::Trial {
        arm: "a".into(),
        trial_id: trial.clone(),
        seed: 0,
        seed_index: 0,
        run_uid: "job-a0".into(),
        model_id: h('d'),
        config_fingerprint: "fp".into(),
    };
    let card = Scorecard::new(
        EXP,
        &t,
        subject,
        "suite-1",
        Default::default(),
        ScoreProvenance::new("eval-job", vec![]),
    );
    sandbox.append(ScorecardRecorded::new(25, "card-1", card));
    sandbox.arm_file("a", &arm("a", "@champion", "width = 10"));
    let error = changed(&sandbox).unwrap_err();
    assert!(error.contains("has a scorecard"), "{error}");
}

/// `rebase` writes `<arm>-r2` against the parent as it is now, then -r3.
#[tokio::test]
async fn rebase_writes_the_next_revision_name() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    sandbox.arm_file(
        "a",
        &arm("a", "@champion", "width = 8").replace(
            "reference = \"@champion\"",
            "reference = \"@champion\"\nchampion_seq = 999",
        ),
    );
    let (code, error) = exp(&["arm", "rebase", EXP, "a"]).await;
    assert_eq!(code, 0, "{error}");
    let r2 = resolve(&sandbox, "a-r2", &ResolveOptions::new()).unwrap();
    assert_eq!(r2.args["width"], json!(8));
    assert!(
        r2.warnings.iter().all(|w| !w.contains("moved")),
        "{:?}",
        r2.warnings
    );
    let text = std::fs::read_to_string(sandbox.spec_dir().join("arms/a-r2.toml")).unwrap();
    assert!(!text.contains("champion_seq = 999"), "{text}");
    assert_eq!(exp(&["arm", "rebase", EXP, "a"]).await.0, 0);
    assert!(sandbox.spec_dir().join("arms/a-r3.toml").is_file());
}

/// Park and revive append dispositions; reviving an open arm is refused.
#[tokio::test]
async fn park_and_revive() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    sandbox.arm_file("a", &arm("a", "@champion", "width = 8"));
    let (code, error) = exp(&["arm", "revive", EXP, "a", "--reason", "x"]).await;
    assert_eq!(code, 2, "{error}");
    assert!(error.contains("nothing to revive"), "{error}");
    assert!(sandbox.kinds().is_empty());
    assert_eq!(
        exp(&["arm", "park", EXP, "a", "--reason", "later"]).await.0,
        0
    );
    assert_eq!(
        exp(&["arm", "revive", EXP, "a", "--reason", "now"]).await.0,
        0
    );
    assert_eq!(
        sandbox.kinds(),
        ["arm_created", "arm_disposition", "arm_disposition"]
    );
    assert_eq!(arms::state_name(&sandbox.ctx(), "a"), "open");
}

// ── the dry-run report ──────────────────────────────────────────────

/// What `arm new --dry-run --json` prints, against its golden.
#[tokio::test]
async fn the_dry_run_report_matches_its_golden() {
    let sandbox = Sandbox::new();
    sandbox.champion_by_job();
    let ctx = sandbox.ctx();
    let req = NewRequest::new("wide", "a wider layer learns more")
        .with_set(vec!["width=8".into()])
        .with_tags(vec!["capacity".into()])
        .with_author(Some(Author::new(AuthorKind::User, "ana")));
    let draft = arms::draft(&registry(), &ctx, &req, 1_765_000_000, true).unwrap();
    let report = draft.report(&ctx.dir, false);
    let actual = serde_json::to_string_pretty(&report).unwrap() + "\n";
    let golden = fixtures().join("new_dry_run_v1.json");
    let expected = std::fs::read_to_string(&golden)
        .unwrap_or_default()
        .replace("\r\n", "\n");
    assert_eq!(
        actual,
        expected,
        "{} differs; the actual text is:\n{actual}",
        golden.display()
    );
    // The file it would write reads back as the arm.
    let parsed = spec::parse_arm(&draft.text, "wide").unwrap();
    assert_eq!(parsed, draft.arm);
    assert!(!sandbox.spec_dir().join("arms/wide.toml").exists());
    // The CLI's dry run writes nothing either.
    let (code, error) = exp(&[
        "arm",
        "new",
        EXP,
        "wide",
        "--hypothesis",
        "w",
        "--set",
        "width=8",
        "--dry-run",
        "--json",
    ])
    .await;
    assert_eq!(code, 0, "{error}");
    assert!(!sandbox.spec_dir().join("arms/wide.toml").exists());
}
